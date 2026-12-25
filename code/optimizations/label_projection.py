"""Exact nearest-neighbour level-zero label projections without dense allocation."""

import cv2
import numpy as np


def nearest_indices(shape, width, height):
    """Obtain OpenCV's exact source coordinates, including its rounding."""
    source_height, source_width = shape
    if min(width, height, source_width, source_height) < 1:
        raise ValueError('Label resize dimensions must be positive')
    xs = cv2.resize(np.arange(source_width, dtype=np.int32)[None, :],
                    (width, 1), interpolation=cv2.INTER_NEAREST).ravel()
    ys = cv2.resize(np.arange(source_height, dtype=np.int32)[:, None],
                    (1, height), interpolation=cv2.INTER_NEAREST).ravel()
    return ys, xs


class NearestLabelProjection:
    """Represent exactly resize(source, level_zero), retaining both resize steps."""

    ndim = 2

    def __init__(self, source, shape):
        self.source = np.array(source, dtype=np.uint16, copy=True)
        self.source.flags.writeable = False
        self.shape = tuple(map(int, shape))
        self.dtype = self.source.dtype
        self.size = self.shape[0] * self.shape[1]
        self.nbytes = self.size * self.dtype.itemsize  # Logical, not allocated.
        self.ys, self.xs = nearest_indices(self.source.shape, self.shape[1], self.shape[0])

    def __array__(self, dtype=None, copy=None):
        raise TypeError('Lazy tumour labels require explicit target-size sampling; '
                        'implicit full-slide conversion is disabled')

    def resize(self, width, height):
        # Composing both index maps exactly reproduces the former full-resolution
        # intermediate, unlike resizing the thumbnail directly to the output.
        ys, xs = nearest_indices(self.shape, width, height)
        return self.source[np.ix_(self.ys[ys], self.xs[xs])]


def project_tumor_labels(labels, full_shape):
    from config import config
    shape = tuple(map(int, full_shape[:2]))
    if shape[0] * shape[1] > getattr(config, 'COMPACT_LABEL_THRESHOLD_PIXELS', 500_000_000):
        return NearestLabelProjection(labels, shape)
    return cv2.resize(labels.astype(np.uint16, copy=False), (shape[1], shape[0]),
                      interpolation=cv2.INTER_NEAREST).astype(np.uint16, copy=False)


def resize_tumor_labels(labels, width, height):
    if isinstance(labels, NearestLabelProjection):
        return labels.resize(width, height)
    return cv2.resize(np.asarray(labels).astype(np.uint16, copy=False), (width, height),
                      interpolation=cv2.INTER_NEAREST)
