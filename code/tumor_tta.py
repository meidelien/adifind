"""Interpolation-free eight-view thumbnail inference for the breast v1 model."""

import time

import numpy as np
from scipy.ndimage import label


TTA_VIEWS = tuple(
    (f'bgr_r{turns * 90}' + ('_hflip' if reflected else ''), turns, reflected)
    for turns in range(4)
    for reflected in (False, True)
)


def transform_view(array, turns, reflected):
    """Rotate, then optionally reflect horizontally; return contiguous storage."""
    transformed = np.rot90(array, turns, axes=(0, 1))
    if reflected:
        transformed = np.fliplr(transformed)
    return np.ascontiguousarray(transformed)


def restore_view(array, turns, reflected):
    """Undo reflection before undoing rotation, including rectangular views."""
    if reflected:
        array = np.fliplr(array)
    return np.ascontiguousarray(np.rot90(array, -turns, axes=(0, 1)))


def predict_tumor_tta(thumbnail_rgb, predict_binary, min_area=100):
    """Align eight binary predictions, then form consensus and review masks.

    ``predict_binary`` receives one BGR image and must return a matching 2D
    binary mask after the per-detection area filter. Votes are agreement counts,
    not calibrated tumor probabilities.
    """
    rgb = np.asarray(thumbnail_rgb)
    if rgb.ndim != 3 or rgb.shape[2] < 3 or min(rgb.shape[:2]) == 0:
        raise ValueError('Tumor TTA requires a nonempty RGB thumbnail')
    if min_area < 0:
        raise ValueError('Minimum tumor area must be nonnegative')
    bgr = np.ascontiguousarray(rgb[:, :, :3][:, :, ::-1])
    votes = np.zeros(rgb.shape[:2], dtype=np.uint8)
    per_view_masks = {}
    view_seconds = {}
    start = time.perf_counter()
    for name, turns, reflected in TTA_VIEWS:
        view = transform_view(bgr, turns, reflected)
        view_start = time.perf_counter()
        prediction = np.asarray(predict_binary(view), dtype=bool)
        if prediction.shape != view.shape[:2]:
            raise ValueError(f'Tumor prediction for {name} has shape {prediction.shape}, '
                             f'expected {view.shape[:2]}')
        aligned = restore_view(prediction, turns, reflected)
        per_view_masks[name] = aligned
        votes += aligned
        view_seconds[name] = time.perf_counter() - view_start

    raw_consensus = votes >= 4
    components, _ = label(raw_consensus, structure=np.ones((3, 3), dtype=np.uint8))
    sizes = np.bincount(components.ravel())
    keep = sizes >= min_area
    keep[0] = False
    consensus = keep[components]
    sensitive = votes > 0
    return {
        'vote_map': votes,
        'consensus_mask': consensus,
        'sensitive_mask': sensitive,
        'uncertain_mask': sensitive & ~consensus,
        'disagreement_mask': (votes > 0) & (votes < 8),
        'per_view_masks': per_view_masks,
        'view_seconds': view_seconds,
        'runtime_seconds': time.perf_counter() - start,
        'filtered_consensus_pixels': int(np.count_nonzero(raw_consensus & ~consensus)),
    }
