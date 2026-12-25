#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Regression tests for post-detection robustness paths."""

import logging

import numpy as np


class _ArrayTensor:
    def __init__(self, array):
        self._array = np.asarray(array)

    def cpu(self):
        return self

    def numpy(self):
        return self._array


class _TumorInstances:
    def __init__(self, masks, scores=None):
        self.pred_masks = _ArrayTensor(masks)
        if scores is not None:
            self.scores = _ArrayTensor(scores)

    def __len__(self):
        return len(self.pred_masks.numpy())


class _TumorPredictor:
    def __init__(self, masks, scores=None):
        self._instances = _TumorInstances(masks, scores)

    def __call__(self, _images):
        return [{"instances": self._instances}]


class _SequenceTumorPredictor:
    def __init__(self, masks_by_call):
        self._masks_by_call = list(masks_by_call)
        self.images = []

    def __call__(self, images):
        self.images.append(np.array(images[0], copy=True))
        masks = np.asarray(self._masks_by_call[len(self.images) - 1], dtype=bool)
        return [{"instances": _TumorInstances(masks)}]


def test_tumor_segmentation_preserves_instance_labels(monkeypatch):
    import tumor_detection

    monkeypatch.setattr(tumor_detection.config, "MIN_TUMOR_AREA_PIXELS", 1)

    low_score_mask = np.zeros((6, 6), dtype=bool)
    low_score_mask[1:3, 1:3] = True
    high_score_mask = np.zeros((6, 6), dtype=bool)
    high_score_mask[3:5, 3:5] = True

    tumor_mask, _analysis_mask, _fullres_mask, num_tumors, tumor_areas, tumor_centroids = (
        tumor_detection.optimized_segment_tumour_on_thumbnail(
            np.zeros((6, 6, 3), dtype=np.uint8),
            _TumorPredictor(
                np.stack([low_score_mask, high_score_mask]),
                scores=np.array([0.2, 0.9], dtype=np.float32),
            ),
            full_shape=(12, 12),
        )
    )

    assert num_tumors == 2
    assert tumor_mask.dtype == np.uint16
    assert set(np.unique(tumor_mask)) == {0, 1, 2}
    assert np.all(tumor_mask[3:5, 3:5] == 1)
    assert np.all(tumor_mask[1:3, 1:3] == 2)
    assert tumor_areas == [4, 4]
    assert tumor_centroids == [(3.5, 3.5), (1.5, 1.5)]


def test_interim_ensemble_converts_channels_inverts_flips_and_votes(monkeypatch):
    import tumor_detection

    monkeypatch.setattr(tumor_detection.config, "MIN_TUMOR_AREA_PIXELS", 1)
    rgb = np.zeros((6, 7, 3), dtype=np.uint8)
    rgb[:, :, 0] = np.arange(7, dtype=np.uint8)
    rgb[:, :, 1] = 50
    rgb[:, :, 2] = np.arange(6, dtype=np.uint8)[:, None] + 100

    legacy = np.zeros((6, 7), dtype=bool)
    corrected = np.zeros_like(legacy)
    horizontal_slide = np.zeros_like(legacy)
    vertical_slide = np.zeros_like(legacy)
    legacy[1, 1] = True
    corrected[1, 1] = True
    corrected[4, 5] = True
    horizontal_slide[4, 5] = True
    horizontal_slide[2, 3] = True
    vertical_slide[3, 2] = True

    predictor = _SequenceTumorPredictor([
        legacy[None, ...],
        corrected[None, ...],
        np.fliplr(horizontal_slide)[None, ...],
        np.flipud(vertical_slide)[None, ...],
    ])
    result = tumor_detection.optimized_segment_tumour_interim_ensemble(
        rgb,
        predictor,
        full_shape=(960, 1120),
        mask_policy="consensus",
    )

    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    assert np.array_equal(predictor.images[0], rgb)
    assert np.array_equal(predictor.images[1], bgr)
    assert np.array_equal(predictor.images[2], np.fliplr(bgr))
    assert np.array_equal(predictor.images[3], np.flipud(bgr))
    assert result["vote_map"][1, 1] == 2
    assert result["vote_map"][4, 5] == 2
    assert result["vote_map"][2, 3] == 1
    assert result["vote_map"][3, 2] == 1
    assert result["consensus_mask"].sum() == 2
    assert result["sensitive_mask"].sum() == 4
    assert result["uncertain_mask"].sum() == 2
    assert result["num_tumors"] == 2
    assert set(np.unique(result["tumor_mask_thumbnail"])) == {0, 1, 2}

    sensitive_result = tumor_detection.optimized_segment_tumour_interim_ensemble(
        rgb,
        _SequenceTumorPredictor([
            legacy[None, ...],
            corrected[None, ...],
            np.fliplr(horizontal_slide)[None, ...],
            np.flipud(vertical_slide)[None, ...],
        ]),
        full_shape=(960, 1120),
        mask_policy="sensitive",
    )
    assert np.count_nonzero(sensitive_result["tumor_mask_thumbnail"]) == 4


def test_interim_ensemble_empty_masks_are_safe(monkeypatch):
    import tumor_detection

    monkeypatch.setattr(tumor_detection.config, "MIN_TUMOR_AREA_PIXELS", 1)
    empty = np.empty((0, 5, 6), dtype=bool)
    result = tumor_detection.optimized_segment_tumour_interim_ensemble(
        np.zeros((5, 6, 3), dtype=np.uint8),
        _SequenceTumorPredictor([empty, empty, empty, empty]),
        full_shape=(800, 960),
    )

    assert result["num_tumors"] == 0
    assert not result["sensitive_mask"].any()
    assert not result["tumor_mask_analysis"].any()


def test_interim_artifacts_are_named_and_marked_for_review(tmp_path):
    import json
    import tumor_detection

    consensus = np.zeros((8, 9), dtype=bool)
    consensus[2:6, 2:6] = True
    sensitive = consensus.copy()
    sensitive[1, 1] = True
    ensemble = {
        "consensus_mask": consensus,
        "sensitive_mask": sensitive,
        "uncertain_mask": sensitive & ~consensus,
        "vote_map": consensus.astype(np.uint8) * 2 + (sensitive & ~consensus).astype(np.uint8),
        "per_view_masks": {
            "legacy_rgb": consensus,
            "corrected_bgr": sensitive,
            "corrected_bgr_horizontal_flip": consensus,
            "corrected_bgr_vertical_flip": consensus,
        },
    }
    qc = tumor_detection.save_interim_tumor_artifacts(
        str(tmp_path),
        "slide",
        np.zeros((8, 9, 3), dtype=np.uint8),
        ensemble,
        (800, 900),
        "consensus",
    )

    expected = {
        "slide_tumor_consensus.geojson",
        "slide_tumor_sensitive.geojson",
        "slide_tumor_review_overlay.png",
        "slide_tumor_vote_map.npz",
        "slide_tumor_qc.json",
    }
    assert expected.issubset({path.name for path in tmp_path.iterdir()})
    assert qc["source"] == "interim_consensus"
    assert qc["qc_status"] == "unvalidated_interim_review_required"
    saved_qc = json.loads((tmp_path / "slide_tumor_qc.json").read_text(encoding="utf-8"))
    consensus_geojson = json.loads(
        (tmp_path / "slide_tumor_consensus.geojson").read_text(encoding="utf-8")
    )
    with np.load(tmp_path / "slide_tumor_vote_map.npz") as vote_archive:
        assert set(vote_archive.files) == {
            "vote_map",
            "consensus_mask",
            "sensitive_mask",
            "uncertain_mask",
            "legacy_rgb",
            "corrected_bgr",
            "corrected_bgr_horizontal_flip",
            "corrected_bgr_vertical_flip",
        }
    assert saved_qc["review_required"] is True
    assert consensus_geojson["features"][0]["properties"]["classification"]["name"] == "Tumour"
    assert "colorRGB" in consensus_geojson["features"][0]["properties"]["classification"]


def test_tumor_geojson_round_trip_preserves_boundary_and_hole(tmp_path):
    from scipy.ndimage import binary_erosion, distance_transform_edt
    import tumor_detection

    mask = np.zeros((14, 16), dtype=bool)
    mask[2:12, 3:14] = True
    mask[5:9, 7:10] = False
    geojson_path = tmp_path / "candidate.geojson"
    tumor_detection.export_tumor_mask_geojson(
        mask,
        full_shape=mask.shape,
        output_path=str(geojson_path),
        classification_name="Tumour",
        color_rgb=(230, 57, 70),
        source="interim_consensus",
    )
    reconstructed = tumor_detection.load_reviewed_tumor_annotations(
        str(geojson_path),
        thumbnail_shape=mask.shape,
        full_shape=mask.shape,
        analysis_downsample=1,
    )[1] > 0

    expected_boundary = mask ^ binary_erosion(mask)
    reconstructed_boundary = reconstructed ^ binary_erosion(reconstructed)
    assert reconstructed[3, 4]
    assert not reconstructed[6, 8]
    assert distance_transform_edt(~reconstructed_boundary)[expected_boundary].max() <= 1.5
    assert distance_transform_edt(~expected_boundary)[reconstructed_boundary].max() <= 1.5


def test_external_geojson_supports_multipolygons_holes_and_changes_distance(tmp_path, monkeypatch):
    import json
    import tumor_detection

    document = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "geometry": {
                "type": "MultiPolygon",
                "coordinates": [
                    [[[1, 1], [9, 1], [9, 9], [1, 9], [1, 1]],
                     [[4, 4], [6, 4], [6, 6], [4, 6], [4, 4]]],
                    [[[14, 14], [18, 14], [18, 18], [14, 18], [14, 14]]],
                ],
            },
            "properties": {"classification": {"name": "Tumour"}},
        }, {
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[11, 1], [13, 1], [13, 3], [11, 3], [11, 1]]],
            },
            "properties": {"classification": {"name": "Possible tumour"}},
        }],
    }
    annotation_path = tmp_path / "reviewed.geojson"
    annotation_path.write_text(json.dumps(document), encoding="utf-8")
    labels = tumor_detection.load_reviewed_tumor_annotations(
        str(annotation_path),
        thumbnail_shape=(20, 20),
        full_shape=(20, 20),
        analysis_downsample=1,
    )[1]

    assert labels[2, 2] > 0
    assert labels[5, 5] == 0
    assert labels[16, 16] > 0
    assert labels[2, 12] == 0

    monkeypatch.setattr(tumor_detection.config, "USE_CUPY", False)
    monkeypatch.setattr(tumor_detection.config, "MIN_TUMOR_PIXELS_FOR_DISTANCE", 1)
    adipocytes = np.zeros((20, 20), dtype=np.uint16)
    adipocytes[10, 10] = 1
    with_external, _ = tumor_detection.optimized_compute_adipocyte_distance_metrics(
        {1: 1}, adipocytes, labels, 1.0, (20, 20), analysis_downsample=1
    )
    with_empty, _ = tumor_detection.optimized_compute_adipocyte_distance_metrics(
        {1: 1}, adipocytes, np.zeros_like(labels), 1.0, (20, 20), analysis_downsample=1
    )
    assert with_external[1] >= 0
    assert with_empty[1] == -1


def test_labelled_tumor_distance_metrics_return_closest_ids(monkeypatch):
    import tumor_detection

    monkeypatch.setattr(tumor_detection.config, "USE_CUPY", False)
    monkeypatch.setattr(tumor_detection.config, "MIN_TUMOR_PIXELS_FOR_DISTANCE", 1)

    full_mask = np.zeros((320, 320), dtype=np.uint32)
    full_mask[:160, :160] = 1
    full_mask[160:, 160:] = 2

    tumor_mask_analysis = np.array(
        [
            [1, 0],
            [0, 2],
        ],
        dtype=np.uint16,
    )

    distances, closest_ids = tumor_detection.optimized_compute_adipocyte_distance_metrics(
        mask_areas={1: 100, 2: 100},
        full_mask=full_mask,
        tumor_mask_analysis=tumor_mask_analysis,
        mpp=0.5,
        full_shape=(320, 320),
        analysis_downsample=160,
    )

    assert distances == {1: 0.0, 2: 0.0}
    assert closest_ids == {1: 1, 2: 2}


def test_tumor_distance_profiling_handles_zero_elapsed_time(monkeypatch, caplog):
    import tumor_detection

    monkeypatch.setattr(tumor_detection.config, "USE_CUPY", False)
    monkeypatch.setattr(tumor_detection.config, "MIN_TUMOR_PIXELS_FOR_DISTANCE", 1)
    monkeypatch.setattr(tumor_detection.time, "time", lambda: 100.0)

    full_mask = np.ones((160, 160), dtype=np.uint32)
    tumor_mask_analysis = np.ones((1, 1), dtype=np.uint8)

    with caplog.at_level(logging.INFO):
        distances = tumor_detection.optimized_compute_adipocyte_distances(
            mask_areas={1: 25600},
            full_mask=full_mask,
            tumor_mask_analysis=tumor_mask_analysis,
            mpp=0.5,
            full_shape=(160, 160),
            analysis_downsample=160,
        )

    assert distances == {1: 0.0}
    assert "Processing Efficiency" in caplog.text


def test_optional_tumor_distance_failure_returns_plain_warning(caplog):
    import main

    def failing_distance_func(**_kwargs):
        raise RuntimeError("synthetic distance failure")

    with caplog.at_level(logging.WARNING):
        distances, warning = main._compute_optional_tumor_distances(
            mask_areas={1: 10},
            full_mask=np.ones((2, 2), dtype=np.uint32),
            tumor_mask_analysis=np.ones((1, 1), dtype=np.uint8),
            mpp=0.5,
            full_shape=(2, 2),
            image_name="slide",
            distance_func=failing_distance_func,
            stats_func=lambda _distances: None,
        )

    assert distances == {}
    assert warning == main.TUMOR_DISTANCE_WARNING_MESSAGE
    assert any(record.exc_info for record in caplog.records)


def test_batch_completed_warning_is_kept_in_error_message():
    from batch_processing import BatchProcessor, BatchState, ImageProcessingResult

    image_result = ImageProcessingResult(
        image_name="slide",
        image_path="slide.svs",
        output_dir="out",
    )
    processor = object.__new__(BatchProcessor)
    processor.batch_state = BatchState(
        batch_id="batch",
        start_time="2026-01-01T00:00:00",
        base_output_dir="out",
        summary_dir="summary",
        total_images=1,
        image_results=[image_result],
    )
    processor._get_adipocyte_size_stats = lambda _output_dir, _image_name: (12.0, 15.0)
    processor._save_batch_state = lambda: None
    processor._update_summary_csv = lambda: None
    processor._log_progress = lambda _message: None
    processor._print_progress_update = lambda: None

    processor.mark_image_completed(
        "slide.svs",
        {
            "total_adipocytes": 3,
            "num_tumors": 1,
            "total_time": 2.5,
            "warning_message": "Adipocytes saved; tumour-distance values unavailable.",
        },
    )

    assert image_result.processing_status == "completed"
    assert image_result.total_adipocytes == 3
    assert image_result.error_message == "Adipocytes saved; tumour-distance values unavailable."


def test_finalize_mask_view_with_no_overlaps_preserves_mask_labels(monkeypatch):
    import core_processing

    monkeypatch.setattr(core_processing.config, "MEMORY_EFFICIENT_MODE", True)
    monkeypatch.setattr(core_processing.config, "MAX_FULL_MASK_PIXELS", 0)
    monkeypatch.setattr(core_processing.config, "ENABLE_GPU_LABEL_MAPPING", False)
    monkeypatch.setattr(
        core_processing.memory_manager,
        "acquire_label_mapping_lock",
        lambda timeout=600: "lock",
    )
    monkeypatch.setattr(
        core_processing.memory_manager,
        "release_label_mapping_lock",
        lambda _lock: None,
    )

    base_mask = np.zeros((2, 2), dtype=np.uint32)
    base_mask[0, 0] = 1
    mask_view = base_mask[:, :]

    full_mask, mask_areas, adipocyte_ids, *_rest = core_processing._finalize_processed_mask(
        full_mask=mask_view,
        parent={},
        adipocyte_properties={
            1: {
                "area": 1,
                "centroid_x": 0.0,
                "centroid_y": 0.0,
                "bbox": (0, 0, 1, 1),
            }
        },
        min_area_threshold_pixels=1,
        max_area_threshold_pixels=10,
        height=2,
        width=2,
        image_handler=None,
        async_enabled=False,
        gpu_profiler=None,
        mask_cleanup=lambda: None,
        postprocessed_windows=[],
        processed_window_coords=[],
        diagnostics={},
    )

    assert full_mask.shape == (2, 2)
    assert int(np.count_nonzero(full_mask == 1)) == 1
    assert mask_areas == {1: 1}
    assert adipocyte_ids == [1]
