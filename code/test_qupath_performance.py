"""Output and geometry parity for the bounded-memory QuPath exporter."""

import io
import json
from contextlib import contextmanager

import cv2
import numpy as np
import pytest
from skimage import filters
from skimage.measure import regionprops

import visualization


def _legacy_ring_has_self_touch(coords):
    """Original exhaustive validator, retained as an independent oracle."""
    vertices = [(float(p[0]), float(p[1])) for p in coords[:-1]]
    seen = set()
    for vertex in vertices:
        if vertex in seen:
            return True
        seen.add(vertex)
    segment_count = len(vertices)
    for i in range(segment_count):
        a = vertices[i]
        b = vertices[(i + 1) % segment_count]
        for j in range(i + 1, segment_count):
            if j == i + 1 or (i == 0 and j == segment_count - 1):
                continue
            c = vertices[j]
            d = vertices[(j + 1) % segment_count]
            if visualization._qupath_segments_intersect(a, b, c, d):
                return True
    return False


def _closed(vertices):
    vertices = [list(point) for point in vertices]
    return vertices + vertices[:1]


@pytest.mark.parametrize("vertices", [
    [], [(0, 0)], [(0, 0), (1, 1)], [(0, 0), (1, 0), (0, 1)],
    [(0, 0), (4, 0), (4, 4), (0, 4)],
    [(0, 0), (4, 4), (1, 4), (4, 1)],  # crossing edges
    [(0, 0), (4, 0), (4, 4), (0, 4), (0, 0), (2, 2)],
    [(0, 0), (4, 0), (2, 0), (3, 0), (3, 4), (0, 4)],
    [(0, 0), (4, 0), (4, 4), (2, 0), (0, 4)],  # vertex on edge
    [(0, 0), (0, 4), (4, 4), (4, 0), (2, 0), (2, 6)],  # closing edge
    [(0, 0), (4, 0), (4, 4), (3, 4), (3, 1), (1, 1), (1, 4), (0, 4)],
    [(0, 0), (1, 0), (2, 0), (3, 0)],
])
@pytest.mark.parametrize("scale,offset", [
    (1.0, 0.0), (1.0, 136935.0), (1.0, -1000000.0),
    (1.0, 2 ** 40), (0.25, 0.125), (1e-10, 0.0), (2 ** 28, 0.0),
])
def test_ring_validator_matches_exhaustive_adversarial(vertices, scale, offset):
    ring = _closed([(x * scale + offset, y * scale + offset) for x, y in vertices])
    assert visualization._qupath_ring_has_self_touch(ring) == _legacy_ring_has_self_touch(ring)


@pytest.mark.parametrize("seed", range(12))
def test_ring_validator_matches_exhaustive_randomized(seed):
    rng = np.random.default_rng(seed)
    for count in (4, 8, 19, 38, 76, 150):
        points = rng.integers(-1000, 1000, size=(count, 2))
        # Both randomly crossing rings and approximately simple angular orders.
        ordered = points[np.argsort(np.arctan2(points[:, 1], points[:, 0]))]
        for vertices in (points, ordered, points.astype(float) * 1e-5):
            ring = _closed(vertices)
            assert visualization._qupath_ring_has_self_touch(ring) == _legacy_ring_has_self_touch(ring)


def _legacy_features(mask_areas, full_mask, properties):
    """Original extraction and feature construction, before streaming output."""
    features = []
    for label, prop in properties.items():
        if label not in mask_areas:
            continue
        r0, c0, r1, c1 = prop["bbox"]
        r0, c0 = max(0, r0 - 2), max(0, c0 - 2)
        r1, c1 = min(full_mask.shape[0], r1 + 2), min(full_mask.shape[1], c1 + 2)
        binary = (full_mask[r0:r1, c0:c1] == label).astype(np.uint8)
        if np.sum(binary) == 0:
            continue
        if binary.shape[0] > 5 and binary.shape[1] > 5:
            binary = (filters.gaussian(binary.astype(float), sigma=0.5) > 0.5).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        parts = []
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            epsilon = min(max(0.002 * cv2.arcLength(contour, True), 0.5), 2.0)
            contour = cv2.approxPolyDP(contour, epsilon, True)
            coords = []
            for point in contour:
                col, row = point[0]
                coord = (float(col + c0), float(row + r0))
                if not coords or coords[-1] != coord:
                    coords.append(coord)
            if len(coords) > 1 and coords[0] == coords[-1]:
                coords.pop()
            if len(set(coords)) < 3:
                continue
            ring = _closed(coords)
            if visualization._qupath_ring_area(ring) <= 1e-6 or _legacy_ring_has_self_touch(ring):
                continue
            parts.append(ring)
        for index, ring in enumerate(parts, 1):
            feature_properties = {
                "name": "Adipocyte_{}".format(label), "objectType": "annotation",
                "classification": {"name": "Adipocyte", "colorRGB": -65536},
                "area_pixels": int(mask_areas[label]),
                "centroid_x": float(prop["centroid_x"]), "centroid_y": float(prop["centroid_y"]),
                "adipocyte_id": int(label),
            }
            if len(parts) > 1:
                feature_properties.update(
                    name="Adipocyte_{}_part_{}".format(label, index),
                    part_index=index, part_count=len(parts),
                )
            features.append({
                "type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": feature_properties,
            })
    return {"type": "FeatureCollection", "features": features}


@pytest.fixture
def mask_and_properties(monkeypatch):
    monkeypatch.setattr(visualization.config, "ENABLE_QUPATH_EXPORT", True)
    monkeypatch.setattr(visualization.config, "SAVE_QUPATH_GEOJSON", True)
    mask = np.zeros((150, 170), dtype=np.uint16)
    cv2.ellipse(mask, (42, 50), (26, 31), 15, 0, 360, 1, -1)
    mask[:16, :19] = 2
    mask[80:105, 80:103] = 3
    mask[120:138, 130:151] = 3
    mask[140, 10] = 4  # degenerate contour
    mask[100:104, 10:90] = 5
    mask[104:130, 86:90] = 5
    props = {
        int(prop.label): {"bbox": prop.bbox, "centroid_x": prop.centroid[1],
                          "centroid_y": prop.centroid[0], "area": int(prop.area)}
        for prop in regionprops(mask)
    }
    areas = {label: prop["area"] for label, prop in props.items()}
    return mask, areas, props


@pytest.mark.parametrize("precomputed", [True, False])
def test_streamed_export_preserves_legacy_rings_grouped_by_cell(tmp_path, mask_and_properties, precomputed, caplog):
    mask, areas, props = mask_and_properties
    legacy = _legacy_features(areas, mask, props)
    grouped = {}
    for feature in legacy['features']:
        aid = feature['properties']['adipocyte_id']
        grouped.setdefault(aid, []).append(feature)
    expected = {'type': 'FeatureCollection', 'features': [], 'adifind_export': {
        'skipped_adipocytes': {'4': 'fewer than 3 unique vertices'}}}
    for aid, parts in grouped.items():
        properties = dict(parts[0]['properties'])
        properties['name'] = f'Adipocyte_{aid}'
        properties.pop('part_index', None)
        properties.pop('part_count', None)
        geometry = (parts[0]['geometry'] if len(parts) == 1 else {
            'type': 'MultiPolygon', 'coordinates': [part['geometry']['coordinates'] for part in parts]})
        expected['features'].append({'type': 'Feature', 'geometry': geometry, 'properties': properties})
    visualization.export_qupath_annotations(
        areas, mask, str(tmp_path), "slide", props if precomputed else None,
    )
    path = tmp_path / "slide_qupath_annotations.geojson"
    assert json.loads(path.read_text(encoding="utf-8")) == expected
    assert path.stat().st_size < len(json.dumps(expected, indent=2))
    assert "QuPath GeoJSON skipped 1/5 adipocytes" in caplog.text
    assert list(tmp_path.glob(".qupath-*.tmp")) == []


def test_export_writes_features_before_requesting_next_label(monkeypatch, mask_and_properties):
    mask, areas, props = mask_and_properties
    output = io.StringIO()

    @contextmanager
    def stream(_path):
        yield output

    class IncrementalProperties(dict):
        def items(self):
            yield 1, props[1]
            # No complete collection is retained before output starts.
            assert '"adipocyte_id":1' in output.getvalue()
            yield 2, props[2]

    monkeypatch.setattr(visualization, "_qupath_output_stream", stream)
    visualization.export_qupath_annotations(areas, mask, "unused", "slide", IncrementalProperties(props))
    parsed = json.loads(output.getvalue())
    assert [f["properties"]["adipocyte_id"] for f in parsed["features"]] == [1, 2]


def test_export_failure_preserves_existing_output_and_removes_temp(tmp_path, monkeypatch, mask_and_properties, caplog):
    mask, areas, props = mask_and_properties
    path = tmp_path / "slide_qupath_annotations.geojson"
    path.write_text("previous complete export", encoding="utf-8")

    def fail(_feature, **_kwargs):
        raise RuntimeError("serialization failed")

    monkeypatch.setattr(visualization.json, "dumps", fail)
    visualization.export_qupath_annotations(areas, mask, str(tmp_path), "slide", props)
    assert path.read_text(encoding="utf-8") == "previous complete export"
    assert list(tmp_path.glob(".qupath-*.tmp")) == []
    assert "serialization failed" in caplog.text


def test_empty_export_is_valid_feature_collection(tmp_path, monkeypatch):
    monkeypatch.setattr(visualization.config, "ENABLE_QUPATH_EXPORT", True)
    monkeypatch.setattr(visualization.config, "SAVE_QUPATH_GEOJSON", True)
    visualization.export_qupath_annotations({}, np.zeros((4, 4), dtype=np.uint32), str(tmp_path), "empty", {})
    assert json.loads((tmp_path / "empty_qupath_annotations.geojson").read_text()) == {
        "type": "FeatureCollection", "features": [],
    }
