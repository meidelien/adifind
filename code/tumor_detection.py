#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tumor Detection Module
======================

Handles tumor segmentation, distance computation, and analysis for AdiFind WSI analysis.
"""

import os
import json
import logging
import numpy as np
import cv2
import time
from scipy.ndimage import distance_transform_edt, label
from PIL import Image

# Detectron2 imports
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor

# Import from other modules
from config import config, paths
from image_processing import CustomBatchPredictor
from model_registry import merge_detectron2_builtin_config, resolve_model_path, TUMOR_PIPELINE_VERSIONS
from tumor_tta import TTA_VIEWS, predict_tumor_tta
from system_utils import memory_manager
from tumor_colors import build_tumor_instance_overlay, get_tumor_instance_alpha
from distance_utils import sample_adipocyte_distances, signed_tumor_edge_distance_map, tumor_instance_labels
from spatial_grid import GridLayout, TUMOR_GRID_FIELDS, grid_ids_by_label

# Try GPU acceleration
try:
    import cupy as cp
    from cupyx.scipy.ndimage import distance_transform_edt as cp_distance_transform_edt
    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False
    logging.warning("CuPy not available, using CPU for distance transforms")


# ================================================================
# TUMOR MODEL CONFIGURATION
# ================================================================

def configure_tumour_model(model_dir=None):
    """
    Configure tumor detection model (from original BIBLE).
    
    Args:
        model_dir: Directory containing tumor model. If None, the model
                   is auto-downloaded from HuggingFace Hub.
        
    Returns:
        Configured tumor predictor
    """
    model_path, model_dir = resolve_model_path(
        "tumor",
        model_dir=model_dir or paths.TUMOR_MODEL_DIR,
        model_checkpoint=paths.TUMOR_MODEL_CHECKPOINT,
    )

    logging.info("Configuring tumor model...")
    
    cfg = get_cfg()
    cfg.OUTPUT_DIR = model_dir
    merge_detectron2_builtin_config(cfg)
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1  # Tumor
    cfg.TEST.DETECTIONS_PER_IMAGE = 1000
    cfg.MODEL.WEIGHTS = model_path
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.1
    cfg.SOLVER.AMP.ENABLED = True
    cfg.MODEL.DEVICE = 'cuda' if config.USE_GPU_INFERENCE else 'cpu'
    
    logging.info("? Tumor model configured")
    return CustomBatchPredictor(cfg)


# ================================================================
# TUMOR SEGMENTATION FUNCTIONS
# ================================================================

def _extract_instance_scores(instances, mask_count):
    """Return Detectron scores when available, otherwise None."""
    if not hasattr(instances, "scores"):
        return None
    try:
        scores = instances.scores.cpu().numpy()
    except Exception:
        return None
    if len(scores) != mask_count:
        return None
    return scores


def _build_labelled_tumor_mask(masks, scores=None):
    """Build a one-based labelled tumour mask from filtered instance masks."""
    if len(masks) == 0:
        return None, [], []

    ordered_records = []
    for index, mask in enumerate(masks):
        mask_bool = mask.astype(bool)
        area = int(np.count_nonzero(mask_bool))
        score = float(scores[index]) if scores is not None else None
        ordered_records.append((index, score, area, mask_bool))

    if scores is not None:
        ordered_records.sort(key=lambda record: (-record[1], record[0]))

    label_mask = np.zeros(masks[0].shape, dtype=np.uint16)
    tumor_areas = []
    tumor_centroids = []
    next_label = 1
    skipped_overlapping = 0

    for _index, _score, _area, mask_bool in ordered_records:
        assign_mask = mask_bool & (label_mask == 0)
        assigned_area = int(np.count_nonzero(assign_mask))
        if assigned_area == 0:
            skipped_overlapping += 1
            continue

        label_mask[assign_mask] = next_label
        mask_np = assign_mask.astype(np.uint8)
        moments = cv2.moments(mask_np)
        if moments["m00"] > 0:
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
        else:
            ys, xs = np.nonzero(assign_mask)
            cx = float(np.mean(xs))
            cy = float(np.mean(ys))

        tumor_areas.append(assigned_area)
        tumor_centroids.append((cx, cy))
        next_label += 1

    if skipped_overlapping:
        logging.info("Skipped %d fully overlapping tumor detections after label assignment", skipped_overlapping)

    return label_mask, tumor_areas, tumor_centroids


def _predict_filtered_binary_tumor_mask(image, tumour_predictor):
    """Run one predictor view and return a filtered binary thumbnail mask."""
    outputs = tumour_predictor([np.ascontiguousarray(image)])
    instances = outputs[0]["instances"]
    masks = instances.pred_masks.cpu().numpy() if len(instances) > 0 else []
    min_tumor_pixels = int(getattr(config, 'MIN_TUMOR_AREA_PIXELS', 100))

    binary = np.zeros(image.shape[:2], dtype=bool)
    for mask in masks:
        mask_bool = np.asarray(mask, dtype=bool)
        if int(np.count_nonzero(mask_bool)) >= min_tumor_pixels:
            binary |= mask_bool
    return binary


def _label_binary_tumor_mask(binary_mask):
    """Convert a binary mask into deterministic, one-based 8-connected labels."""
    labelled, component_count = label(
        np.asarray(binary_mask, dtype=bool),
        structure=np.ones((3, 3), dtype=np.uint8),
    )
    if component_count > np.iinfo(np.uint16).max:
        raise ValueError(f"Tumor mask has too many connected components: {component_count}")
    return labelled.astype(np.uint16, copy=False), int(component_count)


def _summarize_labelled_tumor_mask(label_mask, fallback_mask=None):
    """Return areas and centroids in the coordinate system of ``label_mask``."""
    tumor_areas = []
    tumor_centroids = []
    tumor_ids = np.unique(label_mask)
    if fallback_mask is not None:
        tumor_ids = np.union1d(tumor_ids, np.unique(fallback_mask))
        scale_x = label_mask.shape[1] / fallback_mask.shape[1]
        scale_y = label_mask.shape[0] / fallback_mask.shape[0]
    for tumor_id in tumor_ids:
        if tumor_id <= 0:
            continue
        ys, xs = np.nonzero(label_mask == tumor_id)
        if xs.size:
            tumor_areas.append(xs.size)
            tumor_centroids.append((float(xs.mean()), float(ys.mean())))
        else:
            ys, xs = np.nonzero(fallback_mask == tumor_id)
            tumor_areas.append(xs.size * scale_x * scale_y)
            tumor_centroids.append((float(xs.mean()) * scale_x, float(ys.mean()) * scale_y))
    return tumor_areas, tumor_centroids


def _resize_tumor_labels(label_mask, full_shape, analysis_downsample=160, direct_fullres=False):
    """Create analysis and level-0 label masks using nearest-neighbour scaling."""
    analysis_shape = (
        max(1, int(full_shape[0]) // int(analysis_downsample)),
        max(1, int(full_shape[1]) // int(analysis_downsample)),
    )
    analysis_mask = cv2.resize(
        label_mask.astype(np.uint16, copy=False),
        (analysis_shape[1], analysis_shape[0]),
        interpolation=cv2.INTER_NEAREST,
    ).astype(np.uint16, copy=False)
    from optimizations.label_projection import project_tumor_labels
    fullres_mask = project_tumor_labels(
        label_mask if direct_fullres else analysis_mask, full_shape)
    return analysis_mask, fullres_mask


def optimized_segment_tumour_legacy_tta(
    thumbnail_np, tumour_predictor, full_shape, mask_policy='consensus', *, create_projections=True,
):
    """Run breast v1 on eight orientations, fusing masks in thumbnail coordinates.

    Comparison tools can disable projections to avoid allocating level-0 arrays.
    The historical single-pass function remains available separately.
    """
    if mask_policy not in {'consensus', 'sensitive'}:
        raise ValueError(f'Unsupported legacy tumor mask policy: {mask_policy}')
    start = time.perf_counter()
    min_area = int(getattr(config, 'MIN_TUMOR_AREA_PIXELS', 100))
    result = predict_tumor_tta(
        thumbnail_np,
        lambda view: _predict_filtered_binary_tumor_mask(view, tumour_predictor),
        min_area=min_area,
    )
    selected = result[f'{mask_policy}_mask']
    labels, num_tumors = _label_binary_tumor_mask(selected)
    areas, centroids = _summarize_labelled_tumor_mask(labels)
    analysis_mask = fullres_mask = None
    if create_projections:
        analysis_mask, fullres_mask = _resize_tumor_labels(labels, full_shape, direct_fullres=True)
    result.update({
        'tumor_mask_thumbnail': labels,
        'tumor_mask_analysis': analysis_mask,
        'tumor_mask_fullres': fullres_mask,
        'num_tumors': num_tumors,
        'tumor_areas': areas,
        'tumor_centroids': centroids,
        'algorithm_version': TUMOR_PIPELINE_VERSIONS['legacy'],
        'mask_policy': mask_policy,
        'min_tumor_area_pixels': min_area,
        'thumbnail_shape': list(labels.shape),
        'full_shape': [int(value) for value in full_shape[:2]],
        'runtime_seconds': time.perf_counter() - start,
    })
    try:
        result['score_threshold'] = float(tumour_predictor.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST)
        result['model_checkpoint'] = str(tumour_predictor.cfg.MODEL.WEIGHTS)
    except AttributeError:
        pass
    logging.info('Legacy eight-view tumor segmentation: policy=%s, regions=%d, time=%.2fs',
                 mask_policy, num_tumors, result['runtime_seconds'])
    return result


def optimized_segment_tumour_interim_ensemble(
    thumbnail_np,
    tumour_predictor,
    full_shape,
    mask_policy='consensus',
):
    """Run the unvalidated four-view interim ensemble on a tumor thumbnail.

    The legacy view deliberately preserves the current RGB-as-BGR behavior.
    Corrected views explicitly convert the PIL RGB thumbnail to BGR before
    calling the Detectron2-style predictor.
    """
    if mask_policy not in {'consensus', 'sensitive'}:
        raise ValueError(f"Unsupported interim tumor mask policy: {mask_policy}")

    start_time = time.time()
    rgb = np.ascontiguousarray(thumbnail_np[:, :, :3])
    corrected_bgr = np.ascontiguousarray(rgb[:, :, ::-1])

    legacy = _predict_filtered_binary_tumor_mask(rgb, tumour_predictor)
    corrected = _predict_filtered_binary_tumor_mask(corrected_bgr, tumour_predictor)
    corrected_h = np.fliplr(
        _predict_filtered_binary_tumor_mask(np.fliplr(corrected_bgr), tumour_predictor)
    )
    corrected_v = np.flipud(
        _predict_filtered_binary_tumor_mask(np.flipud(corrected_bgr), tumour_predictor)
    )

    per_view_masks = {
        'legacy_rgb': np.ascontiguousarray(legacy),
        'corrected_bgr': np.ascontiguousarray(corrected),
        'corrected_bgr_horizontal_flip': np.ascontiguousarray(corrected_h),
        'corrected_bgr_vertical_flip': np.ascontiguousarray(corrected_v),
    }
    vote_map = np.sum(
        np.stack(list(per_view_masks.values()), axis=0).astype(np.uint8),
        axis=0,
        dtype=np.uint8,
    )
    consensus = vote_map >= 2
    sensitive = vote_map >= 1
    uncertain = sensitive & ~consensus
    selected_binary = consensus if mask_policy == 'consensus' else sensitive

    selected_labels, num_tumors = _label_binary_tumor_mask(selected_binary)
    tumor_areas, tumor_centroids = _summarize_labelled_tumor_mask(selected_labels)
    tumor_mask_analysis, tumor_mask_fullres = _resize_tumor_labels(
        selected_labels,
        full_shape,
    )

    logging.info(
        "Interim tumor ensemble completed in %.2fs: policy=%s, components=%d, "
        "consensus_pixels=%d, sensitive_pixels=%d, uncertain_pixels=%d",
        time.time() - start_time,
        mask_policy,
        num_tumors,
        int(np.count_nonzero(consensus)),
        int(np.count_nonzero(sensitive)),
        int(np.count_nonzero(uncertain)),
    )
    return {
        'tumor_mask_thumbnail': selected_labels,
        'tumor_mask_analysis': tumor_mask_analysis,
        'tumor_mask_fullres': tumor_mask_fullres,
        'num_tumors': num_tumors,
        'tumor_areas': tumor_areas,
        'tumor_centroids': tumor_centroids,
        'vote_map': vote_map,
        'consensus_mask': consensus,
        'sensitive_mask': sensitive,
        'uncertain_mask': uncertain,
        'per_view_masks': per_view_masks,
    }


def _scale_geojson_ring(ring, target_shape, full_shape):
    """Scale a level-0 GeoJSON ring into a raster target coordinate system."""
    points = np.asarray(ring, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] < 2:
        return None
    target_h, target_w = target_shape
    full_h, full_w = full_shape
    if full_h <= 0 or full_w <= 0:
        raise ValueError("Full slide dimensions must be positive")
    scaled = np.empty((points.shape[0], 2), dtype=np.int32)
    scaled[:, 0] = np.clip(np.rint(points[:, 0] * target_w / full_w), 0, target_w - 1)
    scaled[:, 1] = np.clip(np.rint(points[:, 1] * target_h / full_h), 0, target_h - 1)
    return scaled.reshape((-1, 1, 2))


def _iter_geojson_polygons(geometry):
    geometry_type = geometry.get('type') if isinstance(geometry, dict) else None
    coordinates = geometry.get('coordinates', []) if isinstance(geometry, dict) else []
    if geometry_type == 'Polygon':
        yield coordinates
    elif geometry_type == 'MultiPolygon':
        yield from coordinates


def _rasterize_geojson_feature(polygons, target_shape, full_shape):
    mask = np.zeros(target_shape, dtype=np.uint8)
    for polygon in polygons:
        if not polygon:
            continue
        exterior = _scale_geojson_ring(polygon[0], target_shape, full_shape)
        if exterior is None:
            continue
        cv2.fillPoly(mask, [exterior], 1)
        for hole in polygon[1:]:
            hole_points = _scale_geojson_ring(hole, target_shape, full_shape)
            if hole_points is not None:
                cv2.fillPoly(mask, [hole_points], 0)
    return mask


def _rasterize_geojson_features(features, thumbnail_shape, analysis_shape, full_shape):
    """Assign one ID per tumour feature across both grids, preserving holes."""
    thumbnail_labels = np.zeros(thumbnail_shape, dtype=np.uint16)
    analysis_labels = np.zeros(analysis_shape, dtype=np.uint16)
    next_label = 1
    for feature in features:
        if not isinstance(feature, dict):
            continue
        properties = feature.get('properties', {})
        classification = properties.get('classification', {}) if isinstance(properties, dict) else {}
        classification_name = (
            classification.get('name', '') if isinstance(classification, dict) else ''
        )
        if classification_name:
            normalized_name = str(classification_name).strip().casefold()
            if not normalized_name.startswith(('tumor', 'tumour')):
                # In particular, do not silently promote "Possible tumour" review aids.
                continue
        polygons = tuple(_iter_geojson_polygons(feature.get('geometry', {})))
        if not polygons:
            continue
        thumbnail_mask = _rasterize_geojson_feature(polygons, thumbnail_shape, full_shape)
        analysis_mask = _rasterize_geojson_feature(polygons, analysis_shape, full_shape)
        # Earlier features keep overlapping pixels. A feature only needs to
        # survive on one grid to reserve its ID on both.
        thumbnail_pixels = (thumbnail_mask > 0) & (thumbnail_labels == 0)
        analysis_pixels = (analysis_mask > 0) & (analysis_labels == 0)
        if not (thumbnail_pixels.any() or analysis_pixels.any()):
            continue
        if next_label > np.iinfo(np.uint16).max:
            raise ValueError("Tumor annotation file contains too many polygon features")
        thumbnail_labels[thumbnail_pixels] = next_label
        analysis_labels[analysis_pixels] = next_label
        next_label += 1
    return thumbnail_labels, analysis_labels


def load_reviewed_tumor_annotations(
    annotation_path,
    thumbnail_shape,
    full_shape,
    analysis_downsample=160,
):
    """Load reviewed level-0 QuPath GeoJSON as authoritative tumour labels.

    Explicitly classified non-tumour features (including ``Possible tumour``)
    are ignored; unclassified polygon features remain supported.
    """
    with open(annotation_path, 'r', encoding='utf-8') as annotation_file:
        document = json.load(annotation_file)
    if 'adifind_manual_tumor' in document:
        from manual_tumor import read_annotations, analysis_result
        decision = read_annotations(annotation_path)
        if tuple(full_shape) != (decision['identity']['height'], decision['identity']['width']):
            raise ValueError('Manual tumor annotation slide dimensions do not match.')
        return analysis_result(decision)
    if document.get('type') != 'FeatureCollection':
        raise ValueError("Tumor annotation GeoJSON must be a FeatureCollection")
    features = document.get('features')
    if not isinstance(features, list):
        raise ValueError("Tumor annotation GeoJSON has no features list")

    analysis_shape = (
        max(1, int(full_shape[0]) // int(analysis_downsample)),
        max(1, int(full_shape[1]) // int(analysis_downsample)),
    )
    thumbnail_labels, analysis_labels = _rasterize_geojson_features(
        features, thumbnail_shape, analysis_shape, full_shape)
    from optimizations.label_projection import project_tumor_labels
    fullres_labels = project_tumor_labels(analysis_labels, full_shape)
    tumor_areas, tumor_centroids = _summarize_labelled_tumor_mask(thumbnail_labels, analysis_labels)
    return (
        thumbnail_labels,
        analysis_labels,
        fullres_labels,
        len(tumor_areas),
        tumor_areas,
        tumor_centroids,
    )


def _mask_to_geojson_features(binary_mask, full_shape, classification_name, color_rgb, source):
    """Convert a thumbnail binary mask to level-0 QuPath polygon features."""
    mask_u8 = np.asarray(binary_mask, dtype=np.uint8)
    contours, hierarchy = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []

    scale_x = float(full_shape[1]) / float(mask_u8.shape[1])
    scale_y = float(full_shape[0]) / float(mask_u8.shape[0])
    hierarchy = hierarchy[0]
    features = []

    packed_color = (
        (255 << 24)
        | (int(color_rgb[0]) << 16)
        | (int(color_rgb[1]) << 8)
        | int(color_rgb[2])
    )
    if packed_color >= (1 << 31):
        packed_color -= (1 << 32)

    def _contour_ring(contour):
        points = contour.reshape(-1, 2)
        if len(points) < 3:
            return None
        ring = [[float(x * scale_x), float(y * scale_y)] for x, y in points]
        if ring[0] != ring[-1]:
            ring.append(list(ring[0]))
        return ring

    for contour_index, contour in enumerate(contours):
        if hierarchy[contour_index][3] != -1:
            continue
        exterior = _contour_ring(contour)
        if exterior is None:
            continue
        rings = [exterior]
        child_index = int(hierarchy[contour_index][2])
        while child_index != -1:
            hole = _contour_ring(contours[child_index])
            if hole is not None:
                rings.append(hole)
            child_index = int(hierarchy[child_index][0])

        feature_id = len(features) + 1
        features.append({
            'type': 'Feature',
            'id': feature_id,
            'geometry': {'type': 'Polygon', 'coordinates': rings},
            'properties': {
                'objectType': 'annotation',
                'name': f'T{feature_id}',
                'classification': {
                    'name': classification_name,
                    'colorRGB': packed_color,
                },
                'tumor_mask_source': source,
            },
        })
    return features


def export_tumor_mask_geojson(binary_mask, full_shape, output_path, classification_name, color_rgb, source):
    """Write a thumbnail tumour mask as QuPath-compatible level-0 GeoJSON."""
    document = {
        'type': 'FeatureCollection',
        'features': _mask_to_geojson_features(
            binary_mask,
            full_shape,
            classification_name,
            color_rgb,
            source,
        ),
    }
    with open(output_path, 'w', encoding='utf-8') as output_file:
        json.dump(document, output_file, indent=2)
    return output_path


def save_tumor_qc(output_dir, image_name, qc_data):
    """Save machine-readable tumour-mask provenance and review status."""
    qc_path = os.path.join(output_dir, f"{image_name}_tumor_qc.json")
    with open(qc_path, 'w', encoding='utf-8') as qc_file:
        json.dump(qc_data, qc_file, indent=2)
    logging.info("Tumor QC saved: %s", qc_path)
    return qc_path


def save_interim_tumor_artifacts(output_dir, image_name, thumbnail_np, ensemble_result, full_shape, mask_policy):
    """Save candidate masks, vote map, review overlay, and interim QC metadata."""
    os.makedirs(output_dir, exist_ok=True)
    consensus = np.asarray(ensemble_result['consensus_mask'], dtype=bool)
    sensitive = np.asarray(ensemble_result['sensitive_mask'], dtype=bool)
    uncertain = np.asarray(ensemble_result['uncertain_mask'], dtype=bool)
    vote_map = np.asarray(ensemble_result['vote_map'], dtype=np.uint8)

    export_tumor_mask_geojson(
        consensus,
        full_shape,
        os.path.join(output_dir, f"{image_name}_tumor_consensus.geojson"),
        'Tumour',
        (230, 57, 70),
        'interim_consensus',
    )
    export_tumor_mask_geojson(
        sensitive,
        full_shape,
        os.path.join(output_dir, f"{image_name}_tumor_sensitive.geojson"),
        'Possible tumour',
        (255, 183, 3),
        'interim_sensitive',
    )
    np.savez_compressed(
        os.path.join(output_dir, f"{image_name}_tumor_vote_map.npz"),
        vote_map=vote_map,
        consensus_mask=consensus,
        sensitive_mask=sensitive,
        uncertain_mask=uncertain,
        legacy_rgb=np.asarray(ensemble_result['per_view_masks']['legacy_rgb'], dtype=bool),
        corrected_bgr=np.asarray(ensemble_result['per_view_masks']['corrected_bgr'], dtype=bool),
        corrected_bgr_horizontal_flip=np.asarray(
            ensemble_result['per_view_masks']['corrected_bgr_horizontal_flip'],
            dtype=bool,
        ),
        corrected_bgr_vertical_flip=np.asarray(
            ensemble_result['per_view_masks']['corrected_bgr_vertical_flip'],
            dtype=bool,
        ),
    )

    base = np.asarray(thumbnail_np[:, :, :3], dtype=np.uint8)
    overlay = base.astype(np.float32, copy=True)
    consensus_color = np.array((230, 57, 70), dtype=np.float32)
    uncertain_color = np.array((255, 183, 3), dtype=np.float32)
    alpha = 0.45
    overlay[consensus] = (1.0 - alpha) * overlay[consensus] + alpha * consensus_color
    overlay[uncertain] = (1.0 - alpha) * overlay[uncertain] + alpha * uncertain_color
    overlay_path = os.path.join(output_dir, f"{image_name}_tumor_review_overlay.png")
    cv2.imwrite(overlay_path, cv2.cvtColor(overlay.astype(np.uint8), cv2.COLOR_RGB2BGR))

    legacy = ensemble_result['per_view_masks']['legacy_rgb']
    corrected = ensemble_result['per_view_masks']['corrected_bgr']
    intersection = int(np.count_nonzero(legacy & corrected))
    union = int(np.count_nonzero(legacy | corrected))
    sensitive_pixels = int(np.count_nonzero(sensitive))
    uncertain_pixels = int(np.count_nonzero(uncertain))
    qc_data = {
        'pipeline': 'interim_ensemble',
        'mask_policy': mask_policy,
        'source': f'interim_{mask_policy}',
        'qc_status': 'unvalidated_interim_review_required',
        'review_required': True,
        'view_count': 4,
        'view_positive_pixels': {
            name: int(np.count_nonzero(mask))
            for name, mask in ensemble_result['per_view_masks'].items()
        },
        'vote_rule': {'consensus': 'at_least_2_of_4', 'sensitive': 'at_least_1_of_4'},
        'consensus_pixels': int(np.count_nonzero(consensus)),
        'sensitive_pixels': sensitive_pixels,
        'uncertain_pixels': uncertain_pixels,
        'uncertain_fraction_of_sensitive': (
            float(uncertain_pixels / sensitive_pixels) if sensitive_pixels else 0.0
        ),
        'legacy_corrected_iou': float(intersection / union) if union else 1.0,
    }
    save_tumor_qc(output_dir, image_name, qc_data)
    logging.info("Interim tumor review overlay saved: %s", overlay_path)
    return qc_data

def save_legacy_tumor_artifacts(output_dir, image_name, thumbnail_np, ensemble_result, full_shape,
                                mask_policy=None):
    """Save eight-view masks, review exports and reproducible method metadata."""
    os.makedirs(output_dir, exist_ok=True)
    result = ensemble_result
    if mask_policy is not None and mask_policy != result['mask_policy']:
        raise ValueError('Artifact mask policy must match the selected tumor labels')
    mask_policy = result['mask_policy']
    consensus = result['consensus_mask']
    sensitive = result['sensitive_mask']
    uncertain = result['uncertain_mask']
    for policy, mask, classification, color in (
        ('consensus', consensus, 'Tumour', (230, 57, 70)),
        ('sensitive', sensitive, 'Possible tumour', (255, 183, 3)),
    ):
        export_tumor_mask_geojson(
            mask, full_shape, os.path.join(output_dir, f'{image_name}_tumor_{policy}.geojson'),
            classification, color, f'legacy_tta_{policy}',
        )
    np.savez_compressed(
        os.path.join(output_dir, f'{image_name}_tumor_vote_map.npz'),
        vote_map=result['vote_map'], consensus_mask=consensus, sensitive_mask=sensitive,
        uncertain_mask=uncertain, disagreement_mask=result['disagreement_mask'],
        selected_labels=result['tumor_mask_thumbnail'], **result['per_view_masks'],
    )
    overlay = np.asarray(thumbnail_np[:, :, :3], dtype=np.uint8).copy()
    for mask, color in ((consensus, (230, 57, 70)), (uncertain, (255, 183, 3))):
        overlay[mask] = (0.55 * overlay[mask] + 0.45 * np.asarray(color)).astype(np.uint8)
    cv2.imwrite(os.path.join(output_dir, f'{image_name}_tumor_review_overlay.png'),
                cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    sensitive_pixels = int(np.count_nonzero(sensitive))
    qc = {
        'pipeline': 'legacy',
        'algorithm_version': result['algorithm_version'],
        'source': f'legacy_tta_{mask_policy}',
        'mask_policy': mask_policy,
        'qc_status': 'unvalidated_legacy_tta',
        'review_required': True,
        'view_count': len(TTA_VIEWS),
        'input_color_order': 'BGR',
        'transforms': [
            {'name': name, 'rotation_degrees': turns * 90, 'horizontal_reflection': reflected}
            for name, turns, reflected in TTA_VIEWS
        ],
        'vote_rule': {'consensus': 'at_least_4_of_8_then_minimum_component_area',
                      'sensitive': 'at_least_1_of_8'},
        'agreement_is_probability': False,
        'view_positive_pixels': {name: int(np.count_nonzero(mask))
                                 for name, mask in result['per_view_masks'].items()},
        'vote_histogram': np.bincount(result['vote_map'].ravel(), minlength=9).tolist(),
        'consensus_pixels': int(np.count_nonzero(consensus)),
        'sensitive_pixels': sensitive_pixels,
        'uncertain_pixels': int(np.count_nonzero(uncertain)),
        'disagreement_pixels': int(np.count_nonzero(result['disagreement_mask'])),
        'uncertain_fraction_of_sensitive': float(np.count_nonzero(uncertain) / sensitive_pixels)
        if sensitive_pixels else 0.0,
        'num_tumors': result['num_tumors'],
        **{key: result[key] for key in (
            'min_tumor_area_pixels', 'thumbnail_shape', 'full_shape', 'runtime_seconds',
            'view_seconds', 'filtered_consensus_pixels', 'score_threshold', 'model_checkpoint',
        ) if key in result},
    }
    save_tumor_qc(output_dir, image_name, qc)
    return qc


def optimized_segment_tumour_on_thumbnail(thumbnail_np, tumour_predictor, full_shape):
    """
    OPTIMIZED tumor segmentation on thumbnail (from original BIBLE).
    
    Args:
        thumbnail_np: Thumbnail image for tumor detection
        tumour_predictor: Configured tumor predictor
        full_shape: Full image dimensions
        
    Returns:
        tuple: (tumor_mask_thumbnail, tumor_mask_analysis, tumor_mask_fullres,
                num_tumors, tumor_areas, tumor_centroids)
    """
    start_time = time.time()
    logging.info("Starting OPTIMIZED tumor segmentation...")
    
    # Step 1: Inference on thumbnail
    outputs = tumour_predictor([thumbnail_np])
    output = outputs[0]
    instances = output["instances"]
    masks = instances.pred_masks.cpu().numpy() if len(instances) > 0 else []
    scores = _extract_instance_scores(instances, len(masks)) if len(masks) > 0 else None

    # Step 2: Labelled mask construction with minimum area filter
    if len(masks) > 0:
        # Filter out tiny false-positive detections (e.g. 1-2 pixel artifacts)
        min_tumor_pixels = getattr(config, 'MIN_TUMOR_AREA_PIXELS', 100)
        keep_indices = [
            i for i, mask in enumerate(masks)
            if int(np.count_nonzero(mask.astype(bool))) >= min_tumor_pixels
        ]
        filtered_masks = [masks[i] for i in keep_indices]
        filtered_scores = scores[keep_indices] if scores is not None and len(keep_indices) > 0 else None
        tumour_mask, tumor_areas, tumor_centroids = _build_labelled_tumor_mask(
            filtered_masks,
            filtered_scores,
        )
        if tumour_mask is None:
            tumour_mask = np.zeros(thumbnail_np.shape[:2], dtype=np.uint16)
        num_tumors = len(tumor_areas)
        if len(filtered_masks) < len(masks):
            logging.info(f"Filtered {len(masks) - len(filtered_masks)} small tumor detections below {min_tumor_pixels}px threshold")
    else:
        tumour_mask = np.zeros(thumbnail_np.shape[:2], dtype=np.uint16)
        num_tumors = 0
        tumor_areas = []
        tumor_centroids = []

    logging.info(f"Found {num_tumors} tumor regions")
    
    # Step 3: Smart upscaling to analysis resolution
    analysis_downsample = 160  # Analysis resolution
    analysis_shape = (
        max(1, full_shape[0] // analysis_downsample),
        max(1, full_shape[1] // analysis_downsample)
    )
    
    # Resize to analysis resolution
    tumor_mask_analysis = cv2.resize(
        tumour_mask.astype(np.uint16, copy=False),
        (analysis_shape[1], analysis_shape[0]), 
        interpolation=cv2.INTER_NEAREST
    ).astype(np.uint16)
    
    # Step 4: Full resolution upscaling
    from optimizations.label_projection import project_tumor_labels
    tumor_mask_fullres = project_tumor_labels(tumour_mask, full_shape)
    
    duration = time.time() - start_time
    logging.info(f"? Tumor segmentation completed in {duration:.2f} seconds")
    
    return tumour_mask, tumor_mask_analysis, tumor_mask_fullres, num_tumors, tumor_areas, tumor_centroids


def save_tumor_thumbnail_overlay(thumbnail_np, tumor_mask_thumbnail, output_dir, image_name):
    """
    Save a reviewable tumor segmentation thumbnail with instance-colored overlay.
    
    Args:
        thumbnail_np: RGB thumbnail image used for tumor detection (H, W, 3)
        tumor_mask_thumbnail: Labelled tumor mask at thumbnail resolution (H, W)
        output_dir: Output directory for the image
        image_name: Base image name for output file
    """
    try:
        if thumbnail_np is None or tumor_mask_thumbnail is None:
            logging.warning("No tumor thumbnail or mask available; skipping thumbnail overlay save")
            return

        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)

        # Ensure shapes match (resize mask if needed)
        thumb_h, thumb_w = thumbnail_np.shape[:2]
        mask = tumor_mask_thumbnail
        if mask.shape[0] != thumb_h or mask.shape[1] != thumb_w:
            mask = cv2.resize(mask.astype(np.uint16), (thumb_w, thumb_h), interpolation=cv2.INTER_NEAREST)

        # Prepare overlay
        base = thumbnail_np.astype(np.uint8, copy=False)
        overlay = base.copy()
        mask_bool = mask > 0
        color_overlay = build_tumor_instance_overlay(mask)
        alpha = get_tumor_instance_alpha()

        if mask_bool.any():
            overlay[mask_bool] = (
                (1.0 - alpha) * base[mask_bool] + alpha * color_overlay[mask_bool]
            ).astype(np.uint8)

            font_scale = max(0.45, min(1.2, max(thumb_w, thumb_h) / 1200.0))
            thickness = max(1, int(round(font_scale * 2)))
            for tumor_id in np.unique(mask):
                tumor_id = int(tumor_id)
                if tumor_id <= 0:
                    continue
                ys, xs = np.nonzero(mask == tumor_id)
                if len(xs) == 0:
                    continue
                text = f"T{tumor_id}"
                text_x = int(np.mean(xs))
                text_y = int(np.mean(ys))
                cv2.putText(
                    overlay,
                    text,
                    (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (0, 0, 0),
                    thickness + 2,
                )
                cv2.putText(
                    overlay,
                    text,
                    (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),
                    thickness,
                )

        # Save as PNG (convert RGB -> BGR for OpenCV)
        out_path = os.path.join(output_dir, f"{image_name}_tumor_thumbnail.png")
        cv2.imwrite(out_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        logging.info(f"? Tumor thumbnail overlay saved: {out_path}")
    except Exception as e:
        logging.error(f"? Error saving tumor thumbnail overlay: {e}")


# ================================================================
# DISTANCE COMPUTATION FUNCTIONS
# ================================================================

def _format_safe_rate(count, seconds, units):
    """Return a human-readable rate without raising on zero-duration timings."""
    if seconds <= 0:
        return f"instant ({count} {units.split('/')[0]})" if count else "N/A"
    return f"{count / seconds:.1f} {units}"


def _format_safe_percent(part, total):
    """Return a profiling percentage without raising on zero-duration totals."""
    if total <= 0:
        return "N/A"
    return f"{part / total * 100:5.1f}%"


def optimized_compute_adipocyte_distance_metrics(mask_areas, full_mask, tumor_mask_analysis, mpp,
                                                full_shape, analysis_downsample=160, properties=None,
                                                return_signed_edge_distances=False,
                                                authoritative_mask=False, mpp_xy=None):
    """Return mask distances and tumor IDs, plus signed edge distances if requested.

    Signed measurements are negative inside, positive outside, zero at touching
    or crossing boundaries, and None when unavailable. The unsigned dictionary
    retains its existing zero-for-overlap and -1-for-unavailable convention.
    """
    start_time = time.time()
    logging.info("Computing adipocyte distances to tumor...")

    tumor_labels = None if tumor_mask_analysis is None else np.asarray(tumor_mask_analysis)
    tumor_pixels = None if tumor_labels is None else (tumor_labels > 0)
    tumor_pixel_count = 0 if tumor_pixels is None else int(np.count_nonzero(tumor_pixels))
    min_significant_pixels = (1 if authoritative_mask else
                              getattr(config, 'MIN_TUMOR_PIXELS_FOR_DISTANCE', 50))
    if tumor_pixels is None or tumor_pixel_count < min_significant_pixels:
        logging.info(
            f"No significant tumor found (tumor pixels={tumor_pixel_count}, "
            f"threshold={min_significant_pixels}). Setting all distances to -1."
        )
        result = ({aid: -1 for aid in mask_areas.keys()}, {})
        if return_signed_edge_distances:
            return (*result, {aid: None for aid in mask_areas})
        return result
    
    # Use the actual grid dimensions, including slides not divisible by the
    # requested downsample factor. Sampling the original cell pixels below
    # avoids losing small adipocytes or truncating uint32 cell IDs.
    mpp_x, mpp_y = mpp_xy if mpp_xy is not None else (mpp, mpp)
    spacing = (mpp_y * full_shape[0] / tumor_labels.shape[0],
               mpp_x * full_shape[1] / tumor_labels.shape[1])
    
    # Compute distance transform from tumor boundaries
    distance_start = time.time()
    logging.info("Computing distance transform...")

    tumor_labels = tumor_instance_labels(tumor_labels)
    positive_labels = np.unique(tumor_labels[tumor_pixels])
    has_instance_labels = len(positive_labels) > 1 or (
        len(positive_labels) == 1 and int(positive_labels[0]) != 1
    )
    nearest_tumor_labels = None

    if has_instance_labels:
        distance_map, nearest_indices = distance_transform_edt(
            ~tumor_pixels,
            sampling=spacing,
            return_indices=True,
        )
        nearest_tumor_labels = tumor_labels[tuple(nearest_indices)]
        logging.info("Used CPU distance transform with labelled tumour nearest-ID extraction")
    elif CUPY_AVAILABLE and config.USE_CUPY:
        try:
            # GPU-accelerated distance transform
            gpu_transfer_start = time.time()
            tumor_mask_gpu = cp.asarray(~tumor_pixels)  # Invert for distance from tumor
            gpu_transfer_time = time.time() - gpu_transfer_start
            
            gpu_compute_start = time.time()
            distance_map_gpu = cp_distance_transform_edt(tumor_mask_gpu, sampling=spacing)
            gpu_compute_time = time.time() - gpu_compute_start
            
            gpu_download_start = time.time()
            distance_map = cp.asnumpy(distance_map_gpu)
            gpu_download_time = time.time() - gpu_download_start
            
            total_distance_time = time.time() - distance_start
            logging.info("? Used GPU-accelerated distance transform")
            logging.info(f"   GPU data transfer: {gpu_transfer_time:.3f}s")
            logging.info(f"   ? GPU computation: {gpu_compute_time:.3f}s") 
            logging.info(f"   GPU download: {gpu_download_time:.3f}s")
            logging.info(f"   Total GPU distance transform: {total_distance_time:.3f}s")
        except Exception as e:
            logging.warning(f"GPU distance transform failed, using CPU: {e}")
            cpu_fallback_start = time.time()
            distance_map = distance_transform_edt(~tumor_pixels, sampling=spacing)
            cpu_fallback_time = time.time() - cpu_fallback_start
            logging.info(f"   CPU fallback completed: {cpu_fallback_time:.3f}s")
    else:
        # CPU distance transform
        cpu_start = time.time()
        distance_map = distance_transform_edt(~tumor_pixels, sampling=spacing)
        cpu_time = time.time() - cpu_start
        if not CUPY_AVAILABLE:
            logging.info("Used CPU distance transform (CuPy not available)")
        else:
            logging.info("Used CPU distance transform (CuPy acceleration disabled)")
        logging.info(f"   CPU distance transform: {cpu_time:.3f}s")
    
    # Calculate distances for each adipocyte with profiling
    adipocyte_extraction_start = time.time()
    logging.info(f"Extracting distances for {len(mask_areas)} adipocytes...")
    
    signed_map = (signed_tumor_edge_distance_map(tumor_labels, spacing, distance_map)
                  if return_signed_edge_distances else None)
    adipocyte_distances, adipocyte_closest_tumor_ids, signed_distances = sample_adipocyte_distances(
        mask_areas, full_mask, distance_map, nearest_tumor_labels, properties, signed_map)
    if nearest_tumor_labels is None:
        adipocyte_closest_tumor_ids = {
            aid: int(positive_labels[0]) for aid, distance in adipocyte_distances.items()
            if distance >= 0
        }
    
    adipocyte_extraction_time = time.time() - adipocyte_extraction_start
    logging.info(f"Adipocyte distance extraction completed: {adipocyte_extraction_time:.3f}s")
    logging.info(
        "   Extraction rate: %s",
        _format_safe_rate(len(mask_areas), adipocyte_extraction_time, "adipocytes/second")
    )
    
    duration = time.time() - start_time
    distance_transform_time = time.time() - distance_start
    
    # Comprehensive profiling summary
    logging.info("TUMOR DISTANCE COMPUTATION PROFILING:")
    logging.info("=" * 50)
    logging.info(
        "Distance Transform:     %8.3fs (%s)",
        distance_transform_time,
        _format_safe_percent(distance_transform_time, duration),
    )
    logging.info(
        "Adipocyte Extraction:   %8.3fs (%s)",
        adipocyte_extraction_time,
        _format_safe_percent(adipocyte_extraction_time, duration),
    )
    logging.info("=" * 50)
    logging.info(f"TOTAL DISTANCE TIME:    {duration:8.3f}s")
    logging.info(f"CuPy Distance Ops:     {'ENABLED' if CUPY_AVAILABLE and config.USE_CUPY else 'DISABLED'}")
    logging.info(
        "Processing Efficiency:  %s",
        _format_safe_rate(len(mask_areas), duration, "adipocytes/second")
    )
    
    if return_signed_edge_distances:
        return adipocyte_distances, adipocyte_closest_tumor_ids, signed_distances
    return adipocyte_distances, adipocyte_closest_tumor_ids


def optimized_compute_adipocyte_distances(mask_areas, full_mask, tumor_mask_analysis, mpp,
                                        full_shape, analysis_downsample=160):
    """
    OPTIMIZED adipocyte distance computation (from original BIBLE).

    Args:
        mask_areas: Dictionary of adipocyte areas
        full_mask: Full resolution adipocyte mask
        tumor_mask_analysis: Tumor mask at analysis resolution
        mpp: Microns per pixel
        full_shape: Full image shape
        analysis_downsample: Downsample factor for analysis

    Returns:
        dict: Adipocyte distances to tumor in microns
    """
    adipocyte_distances, _closest_tumor_ids = optimized_compute_adipocyte_distance_metrics(
        mask_areas=mask_areas,
        full_mask=full_mask,
        tumor_mask_analysis=tumor_mask_analysis,
        mpp=mpp,
        full_shape=full_shape,
        analysis_downsample=analysis_downsample,
    )
    return adipocyte_distances


# ================================================================
# TUMOR ANALYSIS FUNCTIONS
# ================================================================

def save_tumor_csv(output_dir, image_name, num_tumors, tumor_areas, tumor_centroids, mpp,
                   tumor_mask=None, full_shape=None, grid_size_microns=None, area_mpp_xy=None,
                   *, fallback_mask=None):
    """
    Save tumor detection results to CSV.
    
    Args:
        output_dir: Output directory
        image_name: Name of the image
        num_tumors: Number of detected tumors
        tumor_areas: List of tumor areas
        tumor_centroids: List of tumor centroids
        mpp: Microns per pixel
        tumor_mask: Labelled mask in the coordinate system of the tumor measurements
        full_shape: Level-0 image shape, required with tumor_mask for grid overlap
        grid_size_microns: Run's configured grid size; defaults to the current config
        fallback_mask: Analysis labels for reviewed regions missing from tumor_mask
    """
    import csv
    
    if num_tumors == 0:
        logging.info("No tumors detected, skipping tumor CSV")
        return

    grid = None
    tumor_ids = list(range(1, len(tumor_areas) + 1))
    tumor_grids = {}
    if tumor_mask is not None:
        if full_shape is None:
            raise ValueError('Level-0 image dimensions are required for tumor grid overlap')
        grid = GridLayout(full_shape, mpp, config.GRID_CELL_SIZE_MICRONS
                          if grid_size_microns is None else grid_size_microns)
        tumor_grids = grid_ids_by_label(tumor_mask, grid)
        tumor_ids = [int(tid) for tid in np.unique(tumor_mask) if tid > 0]
        if fallback_mask is not None:
            missing_ids = np.setdiff1d(np.unique(fallback_mask), [0, *tumor_ids])
            if missing_ids.size:
                fallback_grids = grid_ids_by_label(fallback_mask, grid)
                tumor_grids.update({int(tid): fallback_grids.get(tid, []) for tid in missing_ids})
                tumor_ids = sorted([*tumor_ids, *map(int, missing_ids)])
    
    csv_path = os.path.join(output_dir, f"{image_name}_tumor_results.csv")
    
    try:
        with open(csv_path, 'w', newline='') as csvfile:
            fieldnames = ['tumor_id', 'area_pixels', 'area_um2', 'centroid_x', 'centroid_y']
            if grid is not None:
                fieldnames.extend(TUMOR_GRID_FIELDS)
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            
            for tumor_id, area, centroid in zip(tumor_ids, tumor_areas, tumor_centroids):
                row = {
                    'tumor_id': tumor_id,
                    'area_pixels': area,
                    'area_um2': area * (mpp ** 2 if area_mpp_xy is None else area_mpp_xy[0]*area_mpp_xy[1]),
                    'centroid_x': centroid[0],
                    'centroid_y': centroid[1]
                }
                if grid is not None:
                    row.update(grid.tumor_fields(tumor_grids.get(tumor_id, [])))
                writer.writerow(row)
        
        logging.info(f"? Tumor CSV saved: {csv_path}")
        
    except Exception as e:
        logging.error(f"? Error saving tumor CSV: {e}")


def save_distance_colored_image(image_handler, mask_areas, adipocyte_distances, output_dir, image_name, 
                               full_mask=None, adipocyte_props=None, tumor_mask_fullres=None):
    """
    Save image with adipocytes colored by distance to tumor (from original BIBLE).
    
    Args:
        image_handler: Image handler object
        mask_areas: Dictionary of adipocyte areas
        adipocyte_distances: Dictionary of adipocyte distances  
        output_dir: Output directory
        image_name: Name of the image
        full_mask: Full resolution mask with adipocyte labels
        adipocyte_props: Adipocyte properties
        tumor_mask_fullres: Tumor mask for overlay
    """
    logging.info("Creating distance-colored image...")
    
    try:
        import matplotlib.pyplot as plt
        import tifffile
        from system_utils import get_mpp
        
        # Extract adipocyte IDs and distances
        adipocyte_ids = list(adipocyte_distances.keys())
        min_dists = [adipocyte_distances[aid] for aid in adipocyte_ids]
        
        # If no distances available, return
        if min_dists is None or all(d is None or d < 0 for d in min_dists):
            logging.warning("No distance data available for distance coloring.")
            return
        
        # Get image dimensions and scaling
        width = image_handler.width
        height = image_handler.height
        
        # Use reasonable scaling for memory management
        max_dimension = 4000
        scaling_factor = min(1.0, max_dimension / max(width, height))
        desired_level = 0
        
        mpp = get_mpp(image_handler)
        
        # Create distance-colored image using BIBLE method
        distance_colored_image = create_optimized_distance_colored_annotated_image_with_distances(
            image_handler, full_mask, adipocyte_props, adipocyte_ids, min_dists, 
            width, height, scaling_factor, mpp, tumor_mask_fullres, desired_level
        )
        
        if distance_colored_image is not None:
            output_path = os.path.join(output_dir, f"{image_name}_distance_colored.tiff")
            tifffile.imwrite(output_path, distance_colored_image, bigtiff=True)
            logging.info(f"Distance-colored image saved at {output_path}")
        else:
            logging.warning("Distance-colored image creation failed")
        
    except Exception as e:
        logging.error(f"? Error creating distance-colored image: {e}")


def create_optimized_distance_colored_annotated_image_with_distances(image_handler, full_mask, adipocyte_props, 
                                                                   adipocyte_ids, min_dists, width, height, 
                                                                   scaling_factor, mpp, tumour_mask_fullres, desired_level):
    """Create annotated image with adipocytes colored by pre-computed distances to tumor boundaries (from BIBLE)."""
    
    # If no distances available, return None
    if min_dists is None or all(d is None for d in min_dists):
        logging.warning("No distance data available for distance coloring.")
        return None
    
    # === OPTIMIZED IMAGE READING ===  
    from core_processing import MemoryManager
    full_image = MemoryManager.read_optimal_image(
        image_handler, width, height, scaling_factor, desired_level
    )
    
    target_width = int(width * scaling_factor)
    target_height = int(height * scaling_factor)
    
    # === CREATE DISTANCE-COLORED MASK OVERLAY USING PRE-COMPUTED DISTANCES ===
    mask_overlay = create_distance_colored_mask_overlay_with_distances(
        full_mask, adipocyte_ids, min_dists, target_width, target_height, scaling_factor
    )
    
    # Blend images efficiently
    alpha = 0.2
    annotated_image = cv2.addWeighted(full_image, 1 - alpha, mask_overlay, alpha, 0)
    
    # === ADD TUMOR OVERLAY ===
    if tumour_mask_fullres is not None:
        from visualization import add_optimized_tumor_overlay
        annotated_image = add_optimized_tumor_overlay(annotated_image, tumour_mask_fullres, scaling_factor, mpp)
    
    return annotated_image


def create_distance_colored_mask_overlay_with_distances(full_mask, adipocyte_ids, min_dists, target_width, target_height, scaling_factor):
    """Create mask overlay with adipocytes colored by pre-computed distances using reverse jet colormap (from BIBLE)."""
    import matplotlib.pyplot as plt
    
    # Resize mask efficiently
    if scaling_factor != 1.0:
        full_mask_resized = cv2.resize(
            full_mask.astype(np.int32), 
            (target_width, target_height), 
            interpolation=cv2.INTER_NEAREST
        )
    else:
        full_mask_resized = full_mask
    
    # Convert distances to array and handle None values
    valid_ids = np.array(adipocyte_ids)
    distances = np.array([d if d is not None else 0 for d in min_dists])
    
    # Log distance statistics for debugging
    valid_distances = distances[distances > 0]
    if len(valid_distances) > 0:
        logging.info(f"Distance range: {valid_distances.min():.1f} - {valid_distances.max():.1f} µm")
        logging.info(f"Mean distance: {valid_distances.mean():.1f} µm")
        logging.info(f"Median distance: {np.median(valid_distances):.1f} µm")
        logging.info(f"Adipocytes with valid distances: {len(valid_distances)}/{len(distances)}")
        
        # Show distribution of distances
        unique_distances = len(np.unique(valid_distances))
        logging.info(f"Unique distance values: {unique_distances}")
    else:
        logging.warning("No valid distances found for distance coloring")
        # Return a basic colored overlay if no distances available
        return create_fallback_colored_overlay(full_mask_resized, valid_ids)
    
    # Normalize distances for colormap
    # Use adaptive max distance based on actual data, but cap at reasonable values
    if len(valid_distances) > 0:
        # Use 95th percentile as max to avoid outliers skewing the colormap
        max_distance = min(np.percentile(valid_distances, 95), 2000.0)
        max_distance = max(max_distance, 100.0)  # Ensure minimum range
        
        # If all distances are very similar, expand the range slightly
        distance_range = valid_distances.max() - valid_distances.min()
        if distance_range < 10.0:  # If range is less than 10 microns
            max_distance = valid_distances.max() + 50.0  # Add some range
    else:
        max_distance = 1000.0  # Default fallback
    
    # Normalize distances (0 = close, 1 = far)
    distances_norm = np.clip(distances / max_distance, 0, 1)
    
    # Use reverse jet colormap as requested (red = close, blue = far)
    colormap = plt.get_cmap('jet_r')  # reverse jet: red=close(0), blue=far(1)
    colors = (colormap(distances_norm)[:, :3] * 255).astype(np.uint8)
    
    # Log colormap statistics
    unique_colors = len(np.unique(colors.view(np.void), axis=0))
    logging.info(f"Generated {unique_colors} unique colors from {len(distances)} adipocytes")
    logging.info(f"Using max distance: {max_distance:.1f} µm for normalization")
    
    # Show some example distance->color mappings for debugging
    if len(valid_distances) > 0:
        sample_indices = np.linspace(0, len(distances)-1, min(5, len(distances)), dtype=int)
        for i in sample_indices:
            logging.info(f"Adipocyte {valid_ids[i]}: {distances[i]:.1f}µm -> color({colors[i][0]}, {colors[i][1]}, {colors[i][2]})")
    
    # Create mapping array for vectorized lookup
    max_label = full_mask_resized.max()
    color_mapping = np.zeros((max_label + 1, 3), dtype=np.uint8)
    
    # Map adipocyte IDs to distance-based colors
    for i, aid in enumerate(valid_ids):
        if aid <= max_label:
            color_mapping[aid] = colors[i]
    
    # Vectorized color assignment
    mask_overlay = color_mapping[full_mask_resized]
    
    return mask_overlay


def create_fallback_colored_overlay(full_mask_resized, valid_ids):
    """Create a basic colored overlay when no valid distances are available."""
    import matplotlib.pyplot as plt
    
    # Use a simple colormap for basic visualization
    colormap = plt.get_cmap('tab10')
    max_label = full_mask_resized.max()
    color_mapping = np.zeros((max_label + 1, 3), dtype=np.uint8)
    
    # Assign random colors to adipocytes
    for i, aid in enumerate(valid_ids):
        if aid <= max_label:
            color = (colormap(i % 10)[:3] * 255).astype(np.uint8)
            color_mapping[aid] = color
    
    mask_overlay = color_mapping[full_mask_resized]
    return mask_overlay


# ================================================================
# EXPORTS
# ================================================================

__all__ = [
    'configure_tumour_model',
    'optimized_segment_tumour_on_thumbnail',
    'optimized_segment_tumour_interim_ensemble',
    'optimized_segment_tumour_legacy_tta',
    'save_legacy_tumor_artifacts',
    'load_reviewed_tumor_annotations',
    'export_tumor_mask_geojson',
    'save_interim_tumor_artifacts',
    'save_tumor_qc',
    'optimized_compute_adipocyte_distance_metrics',
    'optimized_compute_adipocyte_distances',
    'save_tumor_csv',
    'save_tumor_thumbnail_overlay',
    'save_distance_colored_image'
]
