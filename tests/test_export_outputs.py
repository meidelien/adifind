#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Focused tests for CSV and QuPath export behavior."""

import csv
import importlib
import json
import logging
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = REPO_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


@pytest.fixture(autouse=True)
def _cleanup_visualization_module():
    yield
    sys.modules.pop("visualization", None)


def _contour_area(contour):
    points = [(float(point[0][0]), float(point[0][1])) for point in contour]
    if len(points) < 3:
        return 0.0

    area = 0.0
    for p1, p2 in zip(points, points[1:] + points[:1]):
        area += (p1[0] * p2[1]) - (p2[0] * p1[1])
    return abs(area) / 2.0


def _arc_length(contour, closed):
    points = [(float(point[0][0]), float(point[0][1])) for point in contour]
    if len(points) < 2:
        return 0.0

    pairs = list(zip(points, points[1:]))
    if closed:
        pairs.append((points[-1], points[0]))
    return sum(((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2) ** 0.5 for p1, p2 in pairs)


def _ring_area(ring):
    area = 0.0
    for p1, p2 in zip(ring, ring[1:]):
        area += (float(p1[0]) * float(p2[1])) - (float(p2[0]) * float(p1[1]))
    return abs(area) / 2.0


def _import_visualization_with_fake_cv2(monkeypatch, contours=None):
    contours = [] if contours is None else list(contours)
    fake_cv2 = types.SimpleNamespace(
        RETR_EXTERNAL=0,
        CHAIN_APPROX_SIMPLE=0,
        findContours=lambda *_args, **_kwargs: (contours, None),
        contourArea=_contour_area,
        arcLength=_arc_length,
        approxPolyDP=lambda contour, *_args, **_kwargs: contour,
    )
    fake_filters = types.SimpleNamespace(gaussian=lambda image, sigma=0.5: image)
    fake_measure = types.SimpleNamespace(
        regionprops=lambda _mask: [],
        regionprops_table=lambda *_args, **_kwargs: {},
    )
    fake_skimage = types.ModuleType("skimage")
    fake_skimage.filters = fake_filters
    fake_skimage.measure = fake_measure
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setitem(sys.modules, "skimage", fake_skimage)
    monkeypatch.setitem(sys.modules, "skimage.filters", fake_filters)
    monkeypatch.setitem(sys.modules, "skimage.measure", fake_measure)
    sys.modules.pop("visualization", None)
    return importlib.import_module("visualization")


def test_csv_export_keeps_all_rows_when_later_row_has_tumor_distance(tmp_path, monkeypatch):
    visualization = _import_visualization_with_fake_cv2(monkeypatch)
    visualization.config.CALCULATE_EXTENDED_PROPERTIES = False

    full_mask = np.zeros((12, 12), dtype=np.uint32)
    precomputed_properties = {
        1: {"area": 10, "centroid_x": 1.0, "centroid_y": 1.0, "bbox": (0, 0, 2, 2)},
        2: {"area": 20, "centroid_x": 5.0, "centroid_y": 5.0, "bbox": (4, 4, 7, 7)},
    }

    visualization.export_results_csv(
        {1: 10, 2: 20},
        full_mask,
        str(tmp_path),
        "slide",
        adipocyte_distances={2: 150.0},
        precomputed_properties=precomputed_properties,
        mpp=0.5,
    )

    csv_path = tmp_path / "adipocyte_information_slide.csv"
    with csv_path.open(newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        rows = list(reader)

    assert reader.fieldnames == [
        "Adipocyte_ID",
        "Area_Pixels",
        "Area_Microns_Squared",
        "Centroid_X",
        "Centroid_Y",
        "Grid_ID",
        "MPP_Used",
        "Closest_Tumour_ID",
        "Distance_To_Closest_Tumour",
        "Distance_Bin",
    ]
    assert len(rows) == 2
    assert rows[0]["Distance_To_Closest_Tumour"] == ""
    assert rows[0]["Distance_Bin"] == ""
    assert rows[1]["Distance_To_Closest_Tumour"] == "150.0"
    assert rows[1]["Distance_Bin"] == "Medium"


def test_csv_export_without_tumor_distances_uses_base_columns(tmp_path, monkeypatch):
    visualization = _import_visualization_with_fake_cv2(monkeypatch)
    visualization.config.CALCULATE_EXTENDED_PROPERTIES = False

    full_mask = np.zeros((12, 12), dtype=np.uint32)
    precomputed_properties = {
        1: {"area": 10, "centroid_x": 1.0, "centroid_y": 1.0, "bbox": (0, 0, 2, 2)},
        2: {"area": 20, "centroid_x": 5.0, "centroid_y": 5.0, "bbox": (4, 4, 7, 7)},
    }

    visualization.export_results_csv(
        {1: 10, 2: 20},
        full_mask,
        str(tmp_path),
        "slide",
        precomputed_properties=precomputed_properties,
        mpp=0.5,
    )

    csv_path = tmp_path / "adipocyte_information_slide.csv"
    with csv_path.open(newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        rows = list(reader)

    assert reader.fieldnames == visualization.CSV_BASE_FIELDS
    assert len(rows) == 2


def test_grid_overlay_keeps_ids_when_a_partial_column_is_not_visible(monkeypatch):
    visualization = _import_visualization_with_fake_cv2(monkeypatch)
    monkeypatch.setattr(visualization.config, 'GRID_CELL_SIZE_MICRONS', 1)
    monkeypatch.setattr(visualization.config, 'SHOW_GRID_LABELS', True)
    labels = []
    monkeypatch.setattr(visualization.cv2, 'line', lambda *args: None, raising=False)
    monkeypatch.setattr(visualization.cv2, 'putText', lambda image, text, *args: labels.append(text),
                        raising=False)
    monkeypatch.setattr(visualization.cv2, 'FONT_HERSHEY_SIMPLEX', 0, raising=False)
    visualization.add_optimized_grid(np.zeros((10, 10, 3), np.uint8), 101, 100, .1, .02)
    # A clipped third column must still count when numbering the next row.
    assert labels[::2] == ['0', '1', '3', '4']


@pytest.mark.parametrize('ids', [None, {}, {1: 4}])
def test_csv_export_does_not_default_missing_tumor_ids_to_one(tmp_path, monkeypatch, ids):
    visualization = _import_visualization_with_fake_cv2(monkeypatch)
    monkeypatch.setattr(visualization.config, 'CALCULATE_EXTENDED_PROPERTIES', False)
    properties = {aid: {'area': 1, 'centroid_x': aid, 'centroid_y': 1,
                        'bbox': (1, aid, 2, aid + 1)} for aid in (1, 2)}
    visualization.export_results_csv(
        {1: 1, 2: 1}, np.zeros((4, 4), np.uint32), str(tmp_path), 'slide',
        adipocyte_distances={1: 12., 2: 25.}, precomputed_properties=properties,
        adipocyte_closest_tumor_ids=ids, mpp=.5)
    with (tmp_path / 'adipocyte_information_slide.csv').open(newline='', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    assert rows[0]['Closest_Tumour_ID'] == ('4' if ids else '')
    assert rows[1]['Closest_Tumour_ID'] == ''
    assert [float(row['Distance_To_Closest_Tumour']) for row in rows] == [12., 25.]


@pytest.mark.parametrize('missing', [None, float('nan')])
def test_signed_csv_columns_keep_negative_one_and_leave_missing_values_blank(
        tmp_path, monkeypatch, missing):
    visualization = _import_visualization_with_fake_cv2(monkeypatch)
    monkeypatch.setattr(visualization.config, 'CALCULATE_EXTENDED_PROPERTIES', False)
    properties = {aid: {'area': 1, 'centroid_x': aid, 'centroid_y': 1,
                        'bbox': (1, aid, 2, aid + 1)} for aid in (1, 2)}
    visualization.export_results_csv(
        {1: 1, 2: 1}, np.zeros((4, 4), np.uint32), str(tmp_path), 'slide',
        adipocyte_distances={1: 0., 2: -1}, precomputed_properties=properties,
        adipocyte_closest_tumor_ids={1: 4}, mpp=.5,
        signed_tumor_edge_distances={1: -1., 2: missing})
    with (tmp_path / 'adipocyte_information_slide.csv').open(newline='', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    assert float(rows[0]['Signed_Distance_To_Tumour_Edge']) == -1
    assert rows[0]['Closest_Tumour_ID'] == '4'
    assert rows[0]['Distance_Bin'] == 'Close'
    assert rows[1]['Signed_Distance_To_Tumour_Edge'] == ''


def test_csv_export_records_tumor_mask_provenance(tmp_path, monkeypatch):
    visualization = _import_visualization_with_fake_cv2(monkeypatch)
    visualization.config.CALCULATE_EXTENDED_PROPERTIES = False
    properties = {
        1: {"area": 10, "centroid_x": 1.0, "centroid_y": 1.0, "bbox": (0, 0, 2, 2)},
    }

    visualization.export_results_csv(
        {1: 10},
        np.zeros((4, 4), dtype=np.uint32),
        str(tmp_path),
        "slide",
        adipocyte_distances={1: 25.0},
        precomputed_properties=properties,
        mpp=0.5,
        tumor_mask_source="expert_geojson",
        tumor_mask_qc_status="reviewed_external",
    )

    with (tmp_path / "adipocyte_information_slide.csv").open(newline="", encoding="utf-8") as csvfile:
        row = next(csv.DictReader(csvfile))
    summary = json.loads((tmp_path / "slide_summary_stats.json").read_text(encoding="utf-8"))

    assert row["Tumour_Mask_Source"] == "expert_geojson"
    assert row["Tumour_Mask_QC_Status"] == "reviewed_external"
    assert summary["tumor_mask_source"] == "expert_geojson"
    assert summary["tumor_mask_qc_status"] == "reviewed_external"


def test_qupath_export_logs_degenerate_contour_skips(tmp_path, monkeypatch, caplog):
    visualization = _import_visualization_with_fake_cv2(monkeypatch)
    visualization.config.ENABLE_QUPATH_EXPORT = True
    visualization.config.SAVE_QUPATH_GEOJSON = True

    full_mask = np.zeros((4, 4), dtype=np.uint32)
    full_mask[1, 1] = 1
    precomputed_properties = {
        1: {"area": 1, "centroid_x": 1.0, "centroid_y": 1.0, "bbox": (1, 1, 2, 2)}
    }

    with caplog.at_level(logging.WARNING):
        visualization.export_qupath_annotations(
            {1: 1},
            full_mask,
            str(tmp_path),
            "slide",
            precomputed_properties=precomputed_properties,
        )

    qupath_path = tmp_path / "slide_qupath_annotations.geojson"
    geojson_data = json.loads(qupath_path.read_text(encoding="utf-8"))

    assert geojson_data["features"] == []
    assert "QuPath GeoJSON skipped 1/1 adipocytes" in caplog.text
    assert "[1]" in caplog.text


def test_qupath_export_skips_self_intersecting_contour(tmp_path, monkeypatch, caplog):
    bow_tie = np.array(
        [
            [[0, 0]],
            [[4, 4]],
            [[1, 4]],
            [[4, 1]],
        ],
        dtype=np.int32,
    )
    visualization = _import_visualization_with_fake_cv2(monkeypatch, contours=[bow_tie])
    visualization.config.ENABLE_QUPATH_EXPORT = True
    visualization.config.SAVE_QUPATH_GEOJSON = True

    full_mask = np.ones((5, 5), dtype=np.uint32)
    precomputed_properties = {
        1: {"area": 10, "centroid_x": 2.0, "centroid_y": 2.0, "bbox": (0, 0, 5, 5)}
    }

    with caplog.at_level(logging.WARNING):
        visualization.export_qupath_annotations(
            {1: 10},
            full_mask,
            str(tmp_path),
            "slide",
            precomputed_properties=precomputed_properties,
        )

    qupath_path = tmp_path / "slide_qupath_annotations.geojson"
    geojson_data = json.loads(qupath_path.read_text(encoding="utf-8"))

    assert geojson_data["features"] == []
    assert "self-intersecting or self-touching contour" in caplog.text


def test_qupath_export_groups_disconnected_valid_contours(tmp_path, monkeypatch):
    first_square = np.array(
        [
            [[0, 0]],
            [[1, 0]],
            [[1, 1]],
            [[0, 1]],
        ],
        dtype=np.int32,
    )
    second_square = np.array(
        [
            [[2, 2]],
            [[3, 2]],
            [[3, 3]],
            [[2, 3]],
        ],
        dtype=np.int32,
    )
    visualization = _import_visualization_with_fake_cv2(
        monkeypatch,
        contours=[first_square, second_square],
    )
    visualization.config.ENABLE_QUPATH_EXPORT = True
    visualization.config.SAVE_QUPATH_GEOJSON = True

    full_mask = np.ones((4, 4), dtype=np.uint32)
    precomputed_properties = {
        1: {"area": 2, "centroid_x": 1.5, "centroid_y": 1.5, "bbox": (0, 0, 4, 4)}
    }

    visualization.export_qupath_annotations(
        {1: 2},
        full_mask,
        str(tmp_path),
        "slide",
        precomputed_properties=precomputed_properties,
    )

    qupath_path = tmp_path / "slide_qupath_annotations.geojson"
    geojson_data = json.loads(qupath_path.read_text(encoding="utf-8"))
    features = geojson_data["features"]

    assert len(features) == 1
    assert features[0]['properties']['name'] == 'Adipocyte_1'
    assert features[0]['properties']['adipocyte_id'] == 1
    assert features[0]['geometry']['type'] == 'MultiPolygon'
    assert len(features[0]['geometry']['coordinates']) == 2

    for polygon in features[0]['geometry']['coordinates']:
        ring = polygon[0]
        assert ring[0] == ring[-1]
        assert len({tuple(point) for point in ring[:-1]}) >= 3
        assert _ring_area(ring) > 0


@pytest.mark.parametrize('measurements_enabled', [True, False])
def test_qupath_measurements_reuse_csv_rows_without_tumor_outline_flag(
        tmp_path, monkeypatch, measurements_enabled):
    square = np.array([[[0, 0]], [[2, 0]], [[2, 2]], [[0, 2]]], dtype=np.int32)
    visualization = _import_visualization_with_fake_cv2(monkeypatch, [square])
    monkeypatch.setattr(visualization.config, 'ENABLE_QUPATH_EXPORT', True)
    monkeypatch.setattr(visualization.config, 'SAVE_QUPATH_GEOJSON', True)
    monkeypatch.setattr(visualization.config, 'INCLUDE_MEASUREMENTS_IN_QUPATH', measurements_enabled)
    monkeypatch.setattr(visualization.config, 'CALCULATE_EXTENDED_PROPERTIES', True)
    full_mask = np.ones((4, 4), dtype=np.uint32)
    props = {1: dict(area=16, centroid_x=1.5, centroid_y=1.5, bbox=(0, 0, 4, 4),
                     **{name: 2.5 for name in visualization.EXTENDED_PROPERTY_COLUMNS})}
    measurement_rows = visualization.export_results_csv(
        {1: 16}, full_mask, str(tmp_path), 'slide', adipocyte_distances={1: 0.0},
        precomputed_properties=props, mpp=.5, adipocyte_closest_tumor_ids={1: 7},
        tumor_mask_source='legacy_tta_consensus', tumor_mask_qc_status='automatic_unvalidated',
        signed_tumor_edge_distances={1: -1.0})
    visualization.export_qupath_annotations(
        {1: 16}, full_mask, str(tmp_path), 'slide', props, measurement_rows=measurement_rows)
    document = json.loads((tmp_path / 'slide_qupath_annotations.geojson').read_text())
    assert len(document['features']) == 1
    properties = document['features'][0]['properties']
    assert properties['classification']['name'] == 'Adipocyte'
    assert properties['adipocyte_id'] == 1
    if not measurements_enabled:
        assert 'measurements' not in properties and 'metadata' not in properties
        return
    with (tmp_path / 'adipocyte_information_slide.csv').open(newline='', encoding='utf-8') as file:
        csv_row = next(csv.DictReader(file))
    for key, value in csv_row.items():
        if value == '':
            assert key not in properties['measurements']
        elif key in properties['measurements']:
            assert properties['measurements'][key] == float(value)
        else:
            assert properties['metadata'][key] == value
    assert properties['measurements']['Signed_Distance_To_Tumour_Edge'] == -1.0
    assert properties['measurements']['Closest_Tumour_ID'] == 7


def test_qupath_skipped_ids_and_missing_properties_are_recorded(tmp_path, monkeypatch):
    visualization = _import_visualization_with_fake_cv2(monkeypatch)
    monkeypatch.setattr(visualization.config, 'ENABLE_QUPATH_EXPORT', True)
    monkeypatch.setattr(visualization.config, 'SAVE_QUPATH_GEOJSON', True)
    visualization.export_qupath_annotations(
        {1: 1, 2: 1}, np.ones((3, 3), np.uint32), str(tmp_path), 'slide',
        {1: {'bbox': (0, 0, 3, 3), 'centroid_x': 1, 'centroid_y': 1}})
    document = json.loads((tmp_path / 'slide_qupath_annotations.geojson').read_text())
    assert document['adifind_export']['skipped_adipocytes'] == {
        '1': 'no contours', '2': 'missing mask properties'}


@pytest.mark.parametrize('include_tumor,enabled', [(False, True), (True, True), (True, False)])
def test_tumor_features_are_consumed_only_with_explicit_opt_in(tmp_path, monkeypatch, include_tumor, enabled):
    visualization = _import_visualization_with_fake_cv2(monkeypatch)
    monkeypatch.setattr(visualization.config, 'ENABLE_QUPATH_EXPORT', enabled)
    monkeypatch.setattr(visualization.config, 'SAVE_QUPATH_GEOJSON', True)
    consumed = []
    def tumor_features():
        consumed.append(True)
        yield {'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [
            [[0, 0], [1, 0], [1, 1], [0, 0]]]},
            'properties': {'objectType': 'annotation', 'classification': {'name': 'Tumor'}}}
    visualization.export_qupath_annotations(
        {}, None, str(tmp_path), 'slide', {},
        tumor_features=tumor_features(), include_tumor=include_tumor)
    assert bool(consumed) == (include_tumor and enabled)
    path = tmp_path / 'slide_qupath_annotations.geojson'
    assert path.exists() == enabled
    if enabled:
        assert len(json.loads(path.read_text())['features']) == int(include_tumor)


def test_qupath_omits_nonfinite_measurements_and_keeps_negative_clearance(monkeypatch):
    visualization = _import_visualization_with_fake_cv2(monkeypatch)
    properties = {}
    visualization._add_qupath_csv_measurements(properties, {
        'Signed_Distance_To_Tumour_Edge': np.float64(-1), 'Missing': None,
        'NaN': float('nan'), 'Infinite': float('inf'), 'Blank': '', 'Distance_Bin': 'Close'})
    assert properties == {'measurements': {'Signed_Distance_To_Tumour_Edge': -1.0},
                          'metadata': {'Distance_Bin': 'Close'}}
