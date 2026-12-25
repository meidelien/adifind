"""Shared numbering for image grids, adipocyte rows and tumor-grid overlap."""

from dataclasses import dataclass
import json
import math

import numpy as np


TUMOR_GRID_FIELDS = [
    'grid_ids', 'grid_count', 'grid_size_um', 'grid_size_pixels',
    'grid_rows', 'grid_columns', 'grid_mpp',
]


@dataclass(frozen=True)
class GridLayout:
    """The run's zero-based image grid, using the existing pixel rounding."""

    full_shape: tuple
    mpp: float
    cell_size_microns: float

    def __post_init__(self):
        if len(self.full_shape) != 2 or any(int(size) <= 0 for size in self.full_shape):
            raise ValueError('Grid image dimensions must be positive')
        if any(not math.isfinite(value) or value <= 0
               for value in (self.mpp, self.cell_size_microns)):
            raise ValueError('Grid MPP and cell size must be positive and finite')

    @property
    def cell_size_pixels(self):
        return max(1, int(self.cell_size_microns / self.mpp))

    @property
    def rows(self):
        return (self.full_shape[0] + self.cell_size_pixels - 1) // self.cell_size_pixels

    @property
    def columns(self):
        return (self.full_shape[1] + self.cell_size_pixels - 1) // self.cell_size_pixels

    def id_for_coordinates(self, x, y):
        col = min(self.columns - 1, max(0, int(x // self.cell_size_pixels)))
        row = min(self.rows - 1, max(0, int(y // self.cell_size_pixels)))
        return int(row * self.columns + col)

    def tumor_fields(self, grid_ids):
        ids = sorted(set(map(int, grid_ids)))
        return {
            'grid_ids': json.dumps(ids),
            'grid_count': len(ids),
            'grid_size_um': self.cell_size_microns,
            'grid_size_pixels': self.cell_size_pixels,
            'grid_rows': self.rows,
            'grid_columns': self.columns,
            'grid_mpp': self.mpp,
        }


def grid_ids_by_label(label_mask, grid):
    """Find every occupied grid cell per tumor without building a level-0 mask.

    Query exactly the source pixels that nearest-neighbor level-0 resizing
    would place in each grid cell. Boundary-only contact does not add a cell;
    holes and concavities remain excluded. Partial right/bottom cells count.
    """
    labels = np.asarray(label_mask)
    if labels.ndim != 2 or any(size == 0 for size in labels.shape):
        raise ValueError('Tumor label mask must be a nonempty 2-D array')
    mask_h, mask_w = labels.shape
    height, width = grid.full_shape
    step = grid.cell_size_pixels
    result = {}
    for row, y0 in enumerate(range(0, height, step)):
        y1 = min(height, y0 + step)
        sy0, sy1 = y0 * mask_h // height, (y1 - 1) * mask_h // height + 1
        for col, x0 in enumerate(range(0, width, step)):
            x1 = min(width, x0 + step)
            sx0, sx1 = x0 * mask_w // width, (x1 - 1) * mask_w // width + 1
            grid_id = row * grid.columns + col
            if mask_h > height or mask_w > width:
                # Also support source masks finer than the level-0 image:
                # skipped source pixels must not create false associations.
                ys = np.unique(np.arange(y0, y1) * mask_h // height)
                xs = np.unique(np.arange(x0, x1) * mask_w // width)
                occupied = labels[np.ix_(ys, xs)]
            else:
                occupied = labels[sy0:sy1, sx0:sx1]
            for tumor_id in np.unique(occupied):
                if tumor_id > 0:
                    result.setdefault(int(tumor_id), []).append(int(grid_id))
    return result
