"""Real raster geometry and CSV parity for combined QuPath annotations."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import cv2
import pytest
from scipy.ndimage import distance_transform_edt
from skimage.measure import regionprops

CODE = Path(__file__).resolve().parents[1] / 'code'
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import visualization
from distance_utils import tumor_instance_labels, sample_adipocyte_distances


@pytest.fixture(autouse=True)
def export_config(monkeypatch):
    monkeypatch.setattr(visualization.config, 'ENABLE_QUPATH_EXPORT', True)
    monkeypatch.setattr(visualization.config, 'SAVE_QUPATH_GEOJSON', True)
    monkeypatch.setattr(visualization.config, 'INCLUDE_MEASUREMENTS_IN_QUPATH', True)
    monkeypatch.setattr(visualization.config, 'QUPATH_ANNOTATION_CLASS', 'Adipocyte')


def test_explicit_tumor_ids_multipart_regions_holes_and_level0_scaling():
    mask = np.zeros((16, 24), np.uint16)
    mask[2:11, 3:12] = 7
    mask[4:7, 5:8] = 0
    mask[12:15, 19:22] = 7  # One instance can contain disconnected polygons.
    mask[1:4, 18:22] = 42
    features = list(visualization.iter_qupath_tumor_features(
        mask, (160, 480), tumor_mask_source='manual_drawn', tumor_mask_qc_status='user_defined'))
    by_id = {f['properties']['tumor_id']: f for f in features}
    assert set(by_id) == {7, 42}
    assert by_id[7]['geometry']['type'] == 'MultiPolygon'
    polygons = by_id[7]['geometry']['coordinates']
    assert len(polygons) == 2
    assert sorted(len(polygon) for polygon in polygons) == [1, 2]
    outer = next(polygon[0] for polygon in polygons if len(polygon) == 2)
    assert min(x for x, y in outer) == 60
    assert max(x for x, y in outer) == 220
    assert min(y for x, y in outer) == 20
    assert max(y for x, y in outer) == 100
    assert all(ring[0] == ring[-1] for polygon in polygons for ring in polygon)
    assert by_id[7]['properties']['metadata']['Tumour_Mask_Source'] == 'manual_drawn'
    assert by_id[42]['properties']['classification']['name'] == 'Tumor'


def test_tumor_annotation_ids_match_nearest_tumor_assignments():
    mask = np.zeros((30, 40), np.uint8)
    for y, x in [(2, 2), (2, 30), (22, 2), (22, 30), (12, 16)]:
        mask[y:y + 4, x:x + 4] = 1
    cells = np.zeros_like(mask, dtype=np.uint32)
    for aid, (y, x) in enumerate([(3, 7), (3, 35), (23, 7), (23, 35), (13, 21)], 1):
        cells[y:y + 2, x:x + 2] = aid
    labels = tumor_instance_labels(mask)
    edt, nearest = distance_transform_edt(labels == 0, return_indices=True)
    _, closest_ids, _ = sample_adipocyte_distances(
        {aid: 4 for aid in range(1, 6)}, cells, edt, labels[tuple(nearest)])
    features = list(visualization.iter_qupath_tumor_features(mask, mask.shape))
    assert set(closest_ids.values()) == {f['properties']['tumor_id'] for f in features} == set(range(1, 6))


@pytest.mark.parametrize('thumbnail_shape,analysis_downsample', [((100, 100), 160), ((10, 10), 16)])
def test_reviewed_tumor_ids_survive_a_region_missing_on_one_grid(
        tmp_path, monkeypatch, thumbnail_shape, analysis_downsample):
    from tumor_detection import (
        config, load_reviewed_tumor_annotations, optimized_compute_adipocyte_distance_metrics,
        save_tumor_csv,
    )

    def square(start, end):
        return [[start, start], [end, start], [end, end], [start, end], [start, start]]

    # The small hole and its exterior collapse onto the same coarse pixel.
    regions = [[square(90, 200), square(110, 170)], [square(350, 1550)]]
    annotation_path = tmp_path / 'reviewed.geojson'
    annotation_path.write_text(json.dumps({
        'type': 'FeatureCollection',
        'features': [
            {'type': 'Feature', 'properties': {'classification': {'name': 'Tumor'}},
             'geometry': {'type': 'Polygon', 'coordinates': rings}}
            for rings in regions
        ],
    }), encoding='utf-8')
    full_shape = (1600, 1600)
    thumbnail, analysis, fullres, count, areas, centroids = load_reviewed_tumor_annotations(
        annotation_path, thumbnail_shape, full_shape, analysis_downsample)
    fine, coarse = (thumbnail, analysis) if thumbnail.shape[0] == 100 else (analysis, thumbnail)
    assert set(np.unique(fine)) == {0, 1, 2}
    assert set(np.unique(coarse)) == {0, 2}
    assert fullres[1350, 1350] == 2
    assert count == 2

    save_tumor_csv(tmp_path, 'reviewed', count, areas, centroids, 1.0,
                   tumor_mask=thumbnail, fallback_mask=analysis, full_shape=full_shape)
    with (tmp_path / 'reviewed_tumor_results.csv').open(newline='', encoding='utf-8') as file:
        tumor_rows = {int(row['tumor_id']): row for row in csv.DictReader(file)}
    assert set(tumor_rows) == {1, 2}
    thumbnail_scale = thumbnail.shape[0] / fine.shape[0]
    assert float(tumor_rows[1]['area_pixels']) == pytest.approx(24 * thumbnail_scale ** 2)
    assert float(tumor_rows[1]['centroid_x']) == pytest.approx(9 * thumbnail_scale)
    assert float(tumor_rows[2]['centroid_x']) > float(tumor_rows[1]['centroid_x'])
    assert int(tumor_rows[1]['grid_count']) > 0

    monkeypatch.setattr(config, 'USE_CUPY', False)
    cells = np.zeros(full_shape, dtype=np.uint32)
    cells[1300:1450, 1300:1450] = 1
    distances, closest_ids = optimized_compute_adipocyte_distance_metrics(
        {1: 22500}, cells, analysis, 1.0, full_shape)
    assert distances == {1: 0}
    assert closest_ids == {1: 2}
    qupath_ids = {f['properties']['tumor_id']
                  for f in visualization.iter_qupath_tumor_features(analysis, full_shape)}
    assert closest_ids[1] in qupath_ids
    assert qupath_ids <= tumor_rows.keys()


def test_binary_masks_use_eight_connectivity_and_explicit_ids_are_preserved():
    mask = np.array([[1, 0], [0, 1]], np.uint8)
    assert tumor_instance_labels(mask).max() == 1  # Legacy binary: 8-connected.
    explicit = mask.astype(np.uint16)
    explicit[1, 1] = 7
    np.testing.assert_array_equal(tumor_instance_labels(explicit), explicit)


@pytest.mark.parametrize('precomputed', [False, True])
def test_combined_export_reuses_real_csv_measurements(
        tmp_path, monkeypatch, precomputed):
    monkeypatch.setattr(visualization.config, 'CALCULATE_EXTENDED_PROPERTIES', True)
    cells = np.zeros((40, 60), np.uint32)
    cells[8:14, 7:13] = 65537
    cells[26:33, 38:44] = 2
    props = {p.label: {'area': int(p.area), 'centroid_x': p.centroid[1],
                       'centroid_y': p.centroid[0], 'bbox': p.bbox} for p in regionprops(cells)}
    areas = {aid: prop['area'] for aid, prop in props.items()}
    tumor_mask = np.zeros((10, 12), bool)
    tumor_mask[1:4, 1:4] = True
    rows = visualization.export_results_csv(
        areas, cells, str(tmp_path), 'slide', precomputed_properties=props if precomputed else None,
        mpp=.25, adipocyte_distances={65537: 0, 2: -1}, adipocyte_closest_tumor_ids={65537: 1},
        tumor_mask_source="expert_geojson", tumor_mask_qc_status="reviewed_external",
        signed_tumor_edge_distances={65537: -1, 2: None})
    features = visualization.iter_qupath_tumor_features(
        tumor_mask, cells.shape, tumor_mask_source="expert_geojson",
        tumor_mask_qc_status="reviewed_external")
    visualization.export_qupath_annotations(
        areas, cells, str(tmp_path), 'slide', props if precomputed else None,
        measurement_rows=rows, tumor_features=features, include_tumor=True)
    document = json.loads((tmp_path / 'slide_qupath_annotations.geojson').read_text())
    by_class = {}
    for feature in document['features']:
        by_class.setdefault(feature['properties']['classification']['name'], []).append(feature)
    assert {name: len(features) for name, features in by_class.items()} == {
        'Adipocyte': 2, 'Tumor': 1}
    by_id = {f['properties']['adipocyte_id']: f['properties'] for f in by_class['Adipocyte']}
    with (tmp_path / 'adipocyte_information_slide.csv').open(newline='', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            properties = by_id[int(row['Adipocyte_ID'])]
            for column, value in row.items():
                if not value:
                    assert column not in properties['measurements']
                elif column in properties['measurements']:
                    assert properties['measurements'][column] == float(value)
                else:
                    assert properties['metadata'][column] == value
    assert by_class['Tumor'][0]['properties']['metadata']['Tumour_Mask_Source'] == 'expert_geojson'


def test_empty_tumor_masks_and_missing_masks_produce_no_features():
    assert list(visualization.iter_qupath_tumor_features(None, (100, 100))) == []
    assert list(visualization.iter_qupath_tumor_features(np.zeros((10, 10), bool), (100, 100))) == []


def test_rejected_hole_is_never_silently_filled(monkeypatch, caplog):
    mask = np.ones((12, 12), np.uint16)
    mask[4:7, 4:7] = 0
    original = visualization._qupath_contour_to_ring
    def reject_hole(contour, row_offset, col_offset):
        if cv2.contourArea(contour) < 25:
            return None, 'invalid hole'
        return original(contour, row_offset, col_offset)
    monkeypatch.setattr(visualization, '_qupath_contour_to_ring', reject_hole)
    assert list(visualization.iter_qupath_tumor_features(mask, (120, 120))) == []
    assert 'skipped a polygon with an invalid hole' in caplog.text


def test_tumor_generator_failure_keeps_previous_complete_export(tmp_path, caplog):
    path = tmp_path / 'slide_qupath_annotations.geojson'
    path.write_text('previous complete export')
    def failing_features():
        yield from visualization.iter_qupath_tumor_features(np.ones((3, 3), bool), (30, 30))
        raise RuntimeError('tumor generation failed')
    visualization.export_qupath_annotations(
        {}, None, str(tmp_path), 'slide', tumor_features=failing_features(), include_tumor=True)
    assert path.read_text() == 'previous complete export'
    assert list(tmp_path.glob('.qupath-*.tmp')) == []
    assert 'tumor generation failed' in caplog.text
