"""Grid overlap agrees with the numbered level-0 image grid."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

CODE_DIR = Path(__file__).resolve().parents[1] / 'code'
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from spatial_grid import GridLayout, grid_ids_by_label


@pytest.mark.parametrize('size_um', [1.5, 3, 7, 30])
@pytest.mark.parametrize('full_shape', [(13, 17), (2, 3)])
def test_grid_overlap_matches_independent_level_zero_raster(size_um, full_shape):
    labels = np.array([[9, 9, 0, 2], [9, 0, 0, 2], [0, 0, 2, 2]], dtype=np.uint16)
    grid = GridLayout(full_shape, .5, size_um)
    # An independent brute-force oracle can expand this tiny fixture, whereas
    # production overlap works directly on the coarse mask without a WSI copy.
    yy = np.arange(full_shape[0]) * labels.shape[0] // full_shape[0]
    xx = np.arange(full_shape[1]) * labels.shape[1] // full_shape[1]
    full_mask = labels[np.ix_(yy, xx)]
    expected = {}
    for tid in np.unique(full_mask):
        if tid:
            ys, xs = np.nonzero(full_mask == tid)
            expected[int(tid)] = np.unique(
                (ys // grid.cell_size_pixels) * grid.columns + xs // grid.cell_size_pixels).tolist()
    assert grid_ids_by_label(labels, grid) == expected


def test_single_coarse_tumor_pixel_covers_all_overlapped_grids_and_partial_edges():
    grid = GridLayout((5, 9), 1, 4)
    result = grid_ids_by_label(np.array([[3]], dtype=np.uint16), grid)
    assert result == {3: [0, 1, 2, 3, 4, 5]}
    fields = grid.tumor_fields(result[3])
    assert json.loads(fields['grid_ids']) == list(range(6))
    assert fields['grid_count'] == 6
    assert fields['grid_rows'] == 2
    assert fields['grid_columns'] == 3
    assert fields['grid_size_um'] == 4
    assert fields['grid_size_pixels'] == 4
    assert fields['grid_mpp'] == 1


def test_holes_and_boundary_contact_do_not_add_unoccupied_cells():
    grid = GridLayout((12, 12), 1, 4)
    labels = np.ones((12, 12), dtype=np.uint16)
    labels[4:8, 4:8] = 0
    assert grid_ids_by_label(labels, grid) == {1: [0, 1, 2, 3, 5, 6, 7, 8]}
    labels[:] = 0
    labels[:4, :4] = 1
    assert grid_ids_by_label(labels, grid) == {1: [0]}
    assert grid_ids_by_label(np.zeros_like(labels), grid) == {}


def test_grid_uses_runtime_size_pixel_rounding_and_existing_coordinate_numbering():
    grid = GridLayout((8, 10), .3, 1)
    assert grid.cell_size_pixels == 3
    assert (grid.rows, grid.columns) == (3, 4)
    assert grid.id_for_coordinates(0, 0) == 0
    assert grid.id_for_coordinates(3, 3) == 5
    assert grid.id_for_coordinates(9, 7) == 11
    assert grid.id_for_coordinates(-1, -1) == 0
    assert grid.id_for_coordinates(10, 8) == 11
