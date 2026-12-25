"""Nearest-tumor geometry checks that do not require model runtimes or weights."""

import csv
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

CODE_DIR = Path(__file__).resolve().parents[1] / 'code'
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


@pytest.fixture
def tumor(monkeypatch):
    # Only inference dependencies are stubbed; NumPy, SciPy and geometry are real.
    for name, module in {
        'cv2': types.SimpleNamespace(),
        'detectron2.config': types.SimpleNamespace(get_cfg=None),
        'detectron2.engine': types.SimpleNamespace(DefaultPredictor=None),
        'image_processing': types.SimpleNamespace(CustomBatchPredictor=None),
        'system_utils': types.SimpleNamespace(memory_manager=None),
        'cupy': None,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location('_distance_test_tumor', CODE_DIR / 'tumor_detection.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.config, 'MIN_TUMOR_PIXELS_FOR_DISTANCE', 1)
    monkeypatch.setattr(module.config, 'USE_CUPY', False)
    return module


def five_tumor_scene():
    # Four corners and a center tumor. IDs and cell order deliberately differ.
    grid = np.zeros((20, 30), dtype=np.uint16)
    tumors = [(2, 2, 9), (2, 26, 3), (10, 14, 15), (17, 2, 6), (17, 26, 12)]
    cells = np.zeros((205, 307), dtype=np.uint32)
    properties = {}
    expected_ids = {}
    for index, (y, x, tumor_id) in enumerate(tumors):
        grid[y:y + 2, x:x + 2] = tumor_id
        # Tiny cells between nearest-neighbor resize sample points; one ID
        # would wrap to cell 1 if narrowed to uint16.
        aid = [65537, 4, 1, 70000, 8][index]
        cy = ((y + 1) * cells.shape[0] + grid.shape[0] - 1) // grid.shape[0] + 2
        cx = ((x + 3) * cells.shape[1] + grid.shape[1] - 1) // grid.shape[1] + 2
        cells[cy:cy + 2, cx:cx + 2] = aid
        properties[aid] = {'area': 4, 'centroid_y': cy + .5, 'centroid_x': cx + .5,
                           'bbox': (cy, cx, cy + 2, cx + 2)}
        expected_ids[aid] = tumor_id
    return cells, grid, properties, expected_ids


def brute_force_nearest(cells, tumors, aid, mpp):
    # Independent all-pairs oracle on the tumor grid, with physical spacing.
    points = np.column_stack(np.nonzero(cells == aid))
    grid_points = points * np.array(tumors.shape) // np.array(cells.shape)
    target_points = np.column_stack(np.nonzero(tumors))
    spacing = np.array(cells.shape) * mpp / np.array(tumors.shape)
    offsets = (grid_points[:, None, :] - target_points[None, :, :]) * spacing
    squared = np.sum(offsets ** 2, axis=-1)
    _, target = np.unravel_index(np.argmin(squared), squared.shape)
    return np.sqrt(np.min(squared)), int(tumors[tuple(target_points[target])])


@pytest.mark.parametrize('with_properties', [True, False])
def test_five_tumors_preserve_every_cell_and_nearest_id(tumor, with_properties):
    cells, grid, properties, expected_ids = five_tumor_scene()
    distances, ids = tumor.optimized_compute_adipocyte_distance_metrics(
        {aid: prop['area'] for aid, prop in properties.items()}, cells, grid,
        .5, cells.shape, analysis_downsample=10,
        properties=properties if with_properties else None)

    assert ids == expected_ids
    assert set(distances) == set(properties)
    for aid in properties:
        expected_distance, expected_id = brute_force_nearest(cells, grid, aid, .5)
        assert distances[aid] == pytest.approx(expected_distance)
        assert ids[aid] == expected_id


def test_nearest_tumor_uses_cell_edge_instead_of_centroid(tumor):
    cells = np.zeros((10, 25), dtype=np.uint32)
    cells[5, 4:21] = 1
    cells[6:9, 16:21] = 1  # bulk near tumor 2, with a protruding edge near 7
    grid = np.zeros_like(cells, dtype=np.uint16)
    grid[5, 3] = 7
    grid[5, 22] = 2
    distances, ids = tumor.optimized_compute_adipocyte_distance_metrics(
        {1: 32}, cells, grid, .5, cells.shape, analysis_downsample=1)
    assert distances == {1: .5}
    assert ids == {1: 7}


def test_binary_tumors_are_distinguished_but_explicit_instance_id_is_preserved(tumor):
    cells = np.zeros((10, 20), dtype=np.uint32)
    cells[2, 3] = 1
    cells[7, 16] = 2
    grid = np.zeros(cells.shape, dtype=bool)
    grid[2, 2] = True
    grid[7, 17] = True
    distances, ids = tumor.optimized_compute_adipocyte_distance_metrics(
        {1: 1, 2: 1}, cells, grid, 1, cells.shape, analysis_downsample=1)
    assert distances == {1: 1, 2: 1}
    assert ids == {1: 1, 2: 2}

    # Two disconnected polygons can intentionally represent the same instance.
    _, ids = tumor.optimized_compute_adipocyte_distance_metrics(
        {1: 1, 2: 1}, cells, grid.astype(np.uint16), 1, cells.shape,
        analysis_downsample=1)
    assert ids == {1: 1, 2: 1}


def test_missing_tumor_or_cell_does_not_invent_an_association(tumor):
    cells = np.zeros((8, 8), dtype=np.uint32)
    cells[3, 3] = 1
    grid = np.zeros((4, 4), dtype=np.uint16)
    assert tumor.optimized_compute_adipocyte_distance_metrics(
        {1: 1, 2: 1}, cells, grid, .5, cells.shape) == ({1: -1, 2: -1}, {})
    grid[0, 0] = 5
    distances, ids = tumor.optimized_compute_adipocyte_distance_metrics(
        {1: 1, 2: 1}, cells, grid, .5, cells.shape)
    assert distances[1] >= 0
    assert distances[2] == -1
    assert ids == {1: 5}


@pytest.mark.parametrize('with_properties', [True, False])
def test_five_tumors_reach_adipocyte_csv(tumor, monkeypatch, tmp_path, with_properties):
    def load_module(name):
        spec = importlib.util.spec_from_file_location('_csv_test_' + name, CODE_DIR / (name + '.py'))
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        return module

    cells, grid, properties, _ = five_tumor_scene()
    areas = {aid: prop['area'] for aid, prop in properties.items()}
    # Include main's wrapper, which must preserve the returned ID mapping.
    import main
    distances, ids, warning = main._compute_optional_tumor_distances(
        mask_areas=areas, full_mask=cells, tumor_mask_analysis=grid, mpp=.5,
        full_shape=cells.shape, image_name='slide',
        distance_func=tumor.optimized_compute_adipocyte_distance_metrics,
        stats_func=None, return_closest_tumor_ids=True, properties=properties)
    assert warning == ''

    visualization = load_module('visualization')
    monkeypatch.setattr(visualization.config, 'CALCULATE_EXTENDED_PROPERTIES', False)
    visualization.export_results_csv(
        areas, cells, str(tmp_path), 'slide', adipocyte_distances=distances,
        adipocyte_closest_tumor_ids=ids, mpp=.5,
        precomputed_properties=properties if with_properties else None)
    with (tmp_path / 'adipocyte_information_slide.csv').open(newline='', encoding='utf-8') as file:
        rows = {int(row['Adipocyte_ID']): row for row in csv.DictReader(file)}
    assert set(rows) == set(areas)
    assert len({row['Closest_Tumour_ID'] for row in rows.values()}) == 5
    for aid, row in rows.items():
        expected_distance, expected_id = brute_force_nearest(cells, grid, aid, .5)
        assert float(row['Distance_To_Closest_Tumour']) == pytest.approx(expected_distance)
        assert int(row['Closest_Tumour_ID']) == expected_id


@pytest.mark.parametrize('gpu_failure', [False, True])
def test_single_tumor_gpu_interface_and_cpu_fallback(tumor, monkeypatch, gpu_failure):
    from scipy.ndimage import distance_transform_edt

    def gpu_edt(mask, sampling):
        if gpu_failure:
            raise RuntimeError('synthetic GPU failure')
        return distance_transform_edt(mask, sampling=sampling)

    monkeypatch.setattr(tumor, 'CUPY_AVAILABLE', True)
    monkeypatch.setattr(tumor.config, 'USE_CUPY', True)
    monkeypatch.setattr(tumor, 'cp', types.SimpleNamespace(asarray=np.asarray, asnumpy=np.asarray),
                        raising=False)
    monkeypatch.setattr(tumor, 'cp_distance_transform_edt', gpu_edt, raising=False)
    cells = np.zeros((17, 23), dtype=np.uint32)
    cells[12, 16] = 70000
    grid = np.zeros((4, 5), dtype=np.uint16)
    grid[0, 0] = 1
    distances, ids, signed = tumor.optimized_compute_adipocyte_distance_metrics(
        {70000: 1}, cells, grid, .5, cells.shape, return_signed_edge_distances=True)
    expected, _ = brute_force_nearest(cells, grid, 70000, .5)
    assert distances[70000] == pytest.approx(expected)
    assert ids == {70000: 1}
    assert signed[70000] == pytest.approx(expected)


def _load_signed_test_module(name, monkeypatch):
    spec = importlib.util.spec_from_file_location('_signed_test_' + name, CODE_DIR / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _cell_properties(cells):
    properties = {}
    for aid in np.unique(cells):
        if aid == 0:
            continue
        yy, xx = np.nonzero(cells == aid)
        properties[int(aid)] = {
            'area': len(xx), 'centroid_y': float(np.mean(yy)), 'centroid_x': float(np.mean(xx)),
            'bbox': (int(yy.min()), int(xx.min()), int(yy.max()) + 1, int(xx.max()) + 1),
        }
    return properties


@pytest.mark.parametrize('with_properties', [True, False])
def test_signed_edges_reach_csv_for_inside_outside_and_crossing_cells(
        tumor, monkeypatch, tmp_path, with_properties):
    labels = np.zeros((41, 81), dtype=np.uint16)
    labels[4:35, 4:31] = 1
    labels[4:35, 45:72] = 2
    cells = np.zeros_like(labels, dtype=np.uint32)
    cells[12:15, 12:15] = 70000  # closest edge is 8 pixels away, deepest is 10
    cells[12:15, 54:57] = 2
    cells[1, 12] = 3  # outside, 3 pixels above tumor 1
    cells[3:7, 20] = 4  # crosses the upper edge
    cells[4, 24] = 5  # lies exactly on a boundary pixel
    cells[6, 12] = 6  # signed distance -1 micron is a valid measurement
    properties = _cell_properties(cells)
    areas = {aid: prop['area'] for aid, prop in properties.items()}
    supplied_properties = properties if with_properties else None
    import main
    distances, ids, signed, warning = main._compute_optional_tumor_distances(
        areas, cells, labels, .5, cells.shape, 'slide',
        tumor.optimized_compute_adipocyte_distance_metrics, None,
        return_closest_tumor_ids=True, properties=supplied_properties,
        return_signed_edge_distances=True)
    assert warning == ''

    expected = {70000: -4., 2: -4., 3: 1.5, 4: 0., 5: 0., 6: -1.}
    assert signed == expected
    assert ids == {70000: 1, 2: 2, 3: 1, 4: 1, 5: 1, 6: 1}
    assert distances[70000] == 0
    assert distances[2] == 0
    visualization = _load_signed_test_module('visualization', monkeypatch)
    monkeypatch.setattr(visualization.config, 'CALCULATE_EXTENDED_PROPERTIES', False)
    visualization.export_results_csv(
        areas, cells, str(tmp_path), 'signed', adipocyte_distances=distances,
        adipocyte_closest_tumor_ids=ids, precomputed_properties=supplied_properties,
        mpp=.5, signed_tumor_edge_distances=signed)
    with (tmp_path / 'adipocyte_information_signed.csv').open(newline='', encoding='utf-8') as file:
        rows = {int(row['Adipocyte_ID']): row for row in csv.DictReader(file)}
    assert {aid: float(row['Signed_Distance_To_Tumour_Edge']) for aid, row in rows.items()} == expected
    assert all(row['Distance_Bin'] == 'Close' for row in rows.values())
    assert int(rows[2]['Closest_Tumour_ID']) == 2
    summary = json.loads((tmp_path / 'signed_summary_stats.json').read_text(encoding='utf-8'))
    assert summary['signed_tumor_distance_missing'] == 'blank'


def test_five_intratumoral_cells_keep_signed_distances_and_ids(tumor):
    labels = np.zeros((36, 95), dtype=np.uint16)
    cells = np.zeros_like(labels, dtype=np.uint32)
    for tid, (y, x) in enumerate([(4, 4), (4, 34), (4, 64), (21, 19), (21, 49)], 1):
        labels[y:y + 10, x:x + 10] = tid
        cells[y + 3:y + 6, x + 3:x + 6] = tid * 20000
    areas = {tid * 20000: 9 for tid in range(1, 6)}
    distances, ids, signed = tumor.optimized_compute_adipocyte_distance_metrics(
        areas, cells, labels, .5, cells.shape, return_signed_edge_distances=True)
    assert distances == {aid: 0 for aid in areas}
    assert signed == {aid: -1.5 for aid in areas}
    assert ids == {tid * 20000: tid for tid in range(1, 6)}


def test_signed_edges_include_polygon_holes(tumor):
    labels = np.zeros((25, 25), dtype=np.uint16)
    labels[2:23, 2:23] = 1
    labels[10:14, 10:14] = 0
    cells = np.zeros_like(labels, dtype=np.uint32)
    cells[7, 11] = 1  # nearest boundary is beside the hole at y=9
    cells[11, 11] = 2  # outside the tumor, inside the polygon hole
    result = tumor.optimized_compute_adipocyte_distance_metrics(
        {1: 1, 2: 1}, cells, labels, 1, cells.shape, return_signed_edge_distances=True)
    assert result[2] == {1: -2., 2: 2.}


def test_signed_missing_values_do_not_collide_with_negative_distances(tumor):
    cells = np.zeros((20, 20), dtype=np.uint32)
    cells[8, 8] = 1
    labels = np.zeros_like(cells, dtype=np.uint16)

    def measure(mask):
        return tumor.optimized_compute_adipocyte_distance_metrics(
            {1: 1, 2: 1}, cells, mask, 1, cells.shape, return_signed_edge_distances=True)

    assert measure(labels) == ({1: -1, 2: -1}, {}, {1: None, 2: None})
    labels[2:18, 2:18] = 1
    assert measure(labels)[2] == {1: -6., 2: None}


def test_signed_v1_edges_include_touching_instance_interfaces(tumor):
    labels = np.zeros((20, 40), dtype=np.uint16)
    labels[2:18, 2:20] = 4
    labels[2:18, 20:38] = 7
    cells = np.zeros_like(labels, dtype=np.uint32)
    cells[8, 18] = 1
    _, ids, signed = tumor.optimized_compute_adipocyte_distance_metrics(
        {1: 1}, cells, labels, 1, cells.shape, return_signed_edge_distances=True)
    assert signed == {1: -1}
    assert ids == {1: 4}


def test_optional_signed_distance_failure_preserves_warning_contract(tumor):
    import main

    def fail(**_kwargs):
        raise RuntimeError('synthetic signed distance failure')

    result = main._compute_optional_tumor_distances(
        {1: 1}, np.ones((2, 2), dtype=np.uint32), np.ones((2, 2), dtype=np.uint16),
        1, (2, 2), 'slide', fail, None, return_signed_edge_distances=True)
    assert result == ({}, {}, {}, main.TUMOR_DISTANCE_WARNING_MESSAGE)


@pytest.mark.parametrize('size_um', [4, 6])
def test_tumor_csv_grids_match_the_run_size_and_adipocyte_grid_ids(
        tumor, monkeypatch, tmp_path, size_um):
    monkeypatch.setattr(tumor.config, 'GRID_CELL_SIZE_MICRONS', size_um)
    monkeypatch.setattr(tumor.config, 'CALCULATE_EXTENDED_PROPERTIES', False)
    labels = np.zeros((12, 18), dtype=np.uint16)
    labels[1:11, 1:11] = 1
    labels[4:8, 4:8] = 0  # a complete grid-sized hole for the 4-micron run
    labels[2:6, 14:17] = 7  # explicit V1 instance IDs need not be consecutive
    full_shape = (24, 36)
    grid_mpp = .5
    areas, centroids = tumor._summarize_labelled_tumor_mask(labels)
    tumor.save_tumor_csv(
        str(tmp_path), 'grids', 2, areas, centroids, grid_mpp,
        tumor_mask=labels, full_shape=full_shape)
    with (tmp_path / 'grids_tumor_results.csv').open(newline='', encoding='utf-8') as file:
        rows = {int(row['tumor_id']): row for row in csv.DictReader(file)}
    expected = ({1: [0, 1, 2, 5, 7, 10, 11, 12], 7: [3, 4, 8, 9]}
                if size_um == 4 else {1: [0, 1, 3, 4], 7: [2]})
    assert {tid: json.loads(row['grid_ids']) for tid, row in rows.items()} == expected
    for tid, row in rows.items():
        assert int(row['grid_count']) == len(expected[tid])
        assert float(row['grid_size_um']) == size_um
        assert int(row['grid_size_pixels']) == int(size_um / grid_mpp)
        assert float(row['grid_mpp']) == grid_mpp
        assert int(row['grid_rows']) == (3 if size_um == 4 else 2)
        assert int(row['grid_columns']) == (5 if size_um == 4 else 3)

    # Place an adipocyte inside each occupied (tumor, grid) pair and verify
    # that the exported Grid_ID values join directly to the tumor CSV lists.
    full_labels = np.repeat(np.repeat(labels, 2, axis=0), 2, axis=1)
    cells = np.zeros(full_shape, dtype=np.uint32)
    closest_ids = {}
    selected = set()
    step = int(size_um / grid_mpp)
    columns = (full_shape[1] + step - 1) // step
    for y, x in zip(*np.nonzero(full_labels)):
        tid = int(full_labels[y, x])
        gid = int(y // step * columns + x // step)
        if (tid, gid) not in selected:
            selected.add((tid, gid))
            aid = len(selected)
            cells[y, x] = aid
            closest_ids[aid] = tid
    properties = _cell_properties(cells)
    visualization = _load_signed_test_module('visualization', monkeypatch)
    visualization.export_results_csv(
        {aid: 1 for aid in properties}, cells, str(tmp_path), 'grids',
        adipocyte_distances={aid: 0 for aid in properties},
        adipocyte_closest_tumor_ids=closest_ids, precomputed_properties=properties, mpp=grid_mpp)
    with (tmp_path / 'adipocyte_information_grids.csv').open(newline='', encoding='utf-8') as file:
        joined = {tid: set() for tid in expected}
        for row in csv.DictReader(file):
            joined[int(row['Closest_Tumour_ID'])].add(int(row['Grid_ID']))
    assert joined == {tid: set(ids) for tid, ids in expected.items()}
