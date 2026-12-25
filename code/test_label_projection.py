"""Lazy projections must retain both original nearest-neighbour resize steps."""
import cv2
import numpy as np
import pytest

from optimizations.label_projection import NearestLabelProjection, resize_tumor_labels


@pytest.mark.parametrize('source_shape', [(3, 5), (7, 11), (13, 17)])
@pytest.mark.parametrize('full_shape', [(39, 71), (55, 87), (9, 15)])
@pytest.mark.parametrize('target', [(19, 23), (71, 39), (3, 2)])
def test_lazy_projection_matches_both_dense_resize_steps(source_shape, full_shape, target):
    source = np.random.default_rng(5).integers(0, 65536, source_shape, dtype=np.uint16)
    source[::2, ::2] = 0
    full = cv2.resize(source, (full_shape[1], full_shape[0]), interpolation=cv2.INTER_NEAREST)
    expected = cv2.resize(full, target, interpolation=cv2.INTER_NEAREST)
    lazy = NearestLabelProjection(source, full_shape)
    np.testing.assert_array_equal(resize_tumor_labels(lazy, *target), expected)
    # Binary zone masks must also retain the old threshold/resize order exactly.
    binary = cv2.resize((full > 0).astype(np.uint8)*255, target, interpolation=cv2.INTER_NEAREST)
    np.testing.assert_array_equal((resize_tumor_labels(lazy, *target)>0).astype(np.uint8)*255, binary)
    source[:] = 0
    np.testing.assert_array_equal(resize_tumor_labels(lazy, *target), expected)
    with pytest.raises(TypeError, match='implicit full-slide'):
        np.asarray(lazy)


def test_large_projection_keeps_only_coordinate_maps_and_small_labels():
    lazy = NearestLabelProjection(np.array([[0, 1], [2, 3]], dtype=np.uint16), (85556, 136935))
    assert lazy.nbytes == 23431221720
    assert lazy.source.nbytes + lazy.ys.nbytes + lazy.xs.nbytes < 1024**2
    assert resize_tumor_labels(lazy, 17, 13).shape == (13, 17)


@pytest.mark.parametrize('direct', [False, True])
def test_tumor_projection_factory_preserves_analysis_and_overlay(monkeypatch, direct):
    from config import config
    from tumor_detection import _resize_tumor_labels
    source = np.random.default_rng(7).integers(0, 8, (15, 23), dtype=np.uint16)
    full_shape = (143, 217)
    monkeypatch.setattr(config, 'COMPACT_LABEL_THRESHOLD_PIXELS', 10**9)
    expected_analysis, expected_full = _resize_tumor_labels(source, full_shape, 8, direct)
    monkeypatch.setattr(config, 'COMPACT_LABEL_THRESHOLD_PIXELS', 0)
    analysis, projection = _resize_tumor_labels(source, full_shape, 8, direct)
    np.testing.assert_array_equal(analysis, expected_analysis)
    np.testing.assert_array_equal(resize_tumor_labels(projection, 47, 31),
        cv2.resize(expected_full, (47, 31), interpolation=cv2.INTER_NEAREST))
