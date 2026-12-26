"""Exactness and bounded-allocation regressions for CPU label mapping."""

import numpy as np
import pytest

from optimizations import label_mapping
from optimizations.label_mapping import apply_label_mapping


def reference(mask, mapping):
    result = mask.copy()
    for old, new in mapping.items():
        result[mask == old] = new
    return result


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.uint64,
                                  np.int8, np.int16, np.int32, np.int64])
@pytest.mark.parametrize("mapping", [{}, {1: 1}, {0: 9, 1: 2, 2: 3},
                                    {1: 2, 2: 1}, {5: 2, 6: 2, 7: 0}])
def test_simultaneous_mapping_and_unknown_labels(dtype, mapping, inplace):
    mask = (np.arange(17 * 23).reshape(17, 23) % 13).astype(dtype)
    before = mask.copy()
    actual = apply_label_mapping(mask, mapping, inplace=inplace,
                                 max_working_bytes=512)
    np.testing.assert_array_equal(actual, reference(before, mapping))
    assert actual.dtype == mask.dtype
    assert (actual is mask) == inplace
    if not inplace:
        np.testing.assert_array_equal(mask, before)


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("view", [lambda a: a.T, lambda a: a[::-1, ::-1],
                                 lambda a: a[::2, ::3], np.asfortranarray])
def test_strided_and_fortran_arrays(view, inplace):
    mask = view((np.arange(31 * 45).reshape(31, 45) % 20).astype(np.uint32))
    before = mask.copy()
    mapping = {0: 7, 7: 0, 3: 8, 8: 9}
    actual = apply_label_mapping(mask, mapping, inplace=inplace,
                                 max_working_bytes=160)
    np.testing.assert_array_equal(actual, reference(before, mapping))


@pytest.mark.parametrize("inplace", [False, True])
def test_memmap(tmp_path, inplace):
    path = tmp_path / "labels.bin"
    mask = np.memmap(path, mode="w+", dtype=np.uint32, shape=(101, 203))
    mask[:] = np.arange(mask.size, dtype=np.uint32).reshape(mask.shape) % 31
    before = np.array(mask)
    mapping = {0: 31, 1: 2, 2: 1, 30: 2}
    actual = apply_label_mapping(mask, mapping, inplace=inplace,
                                 max_working_bytes=4096)
    np.testing.assert_array_equal(actual, reference(before, mapping))
    mask.flush()
    persisted = np.memmap(path, mode="r", dtype=np.uint32, shape=mask.shape)
    np.testing.assert_array_equal(persisted, actual if inplace else before)


@pytest.mark.parametrize("dtype", [np.uint32, np.uint64, np.int32, np.int64])
@pytest.mark.parametrize("inplace", [False, True])
def test_sparse_huge_labels_and_values(dtype, inplace):
    largest = np.iinfo(dtype).max
    mask = np.array([[0, 1, 2, largest], [largest - 1, 1, 9, 2]], dtype=dtype)
    before = mask.copy()
    mapping = {1: largest - 1, largest: 2, 2: largest}
    actual = apply_label_mapping(mask, mapping, inplace=inplace,
                                 max_working_bytes=256)
    np.testing.assert_array_equal(actual, reference(before, mapping))


def test_dense_table_does_not_allocate_from_output_labels(monkeypatch):
    original = np.arange
    allocations = []

    def arange(*args, **kwargs):
        allocations.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(label_mapping.np, "arange", arange)
    mask = np.array([[0, 1, 2, 3]], dtype=np.uint32)
    actual = apply_label_mapping(mask, {1: 2**32 - 1}, max_working_bytes=128)
    assert allocations == [2]
    np.testing.assert_array_equal(actual, [[0, 2**32 - 1, 2, 3]])


def test_negative_labels():
    mask = np.array([[-10, -1, 0, 1, 2, 10000]], dtype=np.int32)
    mapping = {-10: 1, 1: -10, 0: -1}
    np.testing.assert_array_equal(apply_label_mapping(mask, mapping),
                                  reference(mask, mapping))


def test_compact_ids_keep_fast_lookup_when_few_labels_change(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("compact label IDs should not require per-pixel binary search")

    mask = np.array([[0, 1, 19999, 20000, 20001]], dtype=np.uint32)
    monkeypatch.setattr(label_mapping.np, "searchsorted", unexpected)
    np.testing.assert_array_equal(apply_label_mapping(mask, {20000: 1}),
                                  [[0, 1, 19999, 1, 20001]])


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (4, 0)])
def test_empty_mask(shape):
    mask = np.zeros(shape, dtype=np.uint32)
    assert apply_label_mapping(mask, {1: 2}).shape == shape
    assert apply_label_mapping(mask, {1: 2}, inplace=True) is mask


@pytest.mark.parametrize("mapping,error", [({1: 2, 3: 2**32}, ValueError),
                                          ({1: 2, -1: 3}, ValueError),
                                          ({1: 2, 3: 2.5}, TypeError),
                                          ({1: 2, "3": 4}, TypeError)])
def test_invalid_mapping_does_not_mutate(mapping, error):
    mask = np.array([[1, 2, 3]], dtype=np.uint32)
    before = mask.copy()
    with pytest.raises(error):
        apply_label_mapping(mask, mapping, inplace=True)
    np.testing.assert_array_equal(mask, before)


@pytest.mark.parametrize("budget,error", [(0, ValueError), (-1, ValueError),
                                         (1, ValueError), (1.5, TypeError)])
def test_invalid_budget_does_not_mutate(budget, error):
    mask = np.array([[1, 2, 3]], dtype=np.uint32)
    before = mask.copy()
    with pytest.raises(error):
        apply_label_mapping(mask, {1: 2}, inplace=True, max_working_bytes=budget)
    np.testing.assert_array_equal(mask, before)


def test_readonly_mask_can_be_copied_but_not_modified():
    mask = np.array([[1, 2, 3]], dtype=np.uint32)
    mask.flags.writeable = False
    np.testing.assert_array_equal(apply_label_mapping(mask, {1: 2}), [[2, 2, 3]])
    with pytest.raises(ValueError, match="writable"):
        apply_label_mapping(mask, {1: 2}, inplace=True)


def test_overlapping_view_rejected_before_mutation():
    base = np.array([1, 2, 3], dtype=np.uint32)
    mask = np.lib.stride_tricks.as_strided(base, shape=(2, 2), strides=(4, 4))
    with pytest.raises(ValueError, match="non-overlapping"):
        apply_label_mapping(mask, {1: 2, 2: 3}, inplace=True)
    np.testing.assert_array_equal(base, [1, 2, 3])
    np.testing.assert_array_equal(apply_label_mapping(mask, {1: 2, 2: 3}),
                                  [[2, 3], [3, 3]])


def test_no_unique_scan_and_block_budget_is_enforced(monkeypatch):
    def unique(*args, **kwargs):
        raise AssertionError("a whole-slide unique scan is forbidden")

    monkeypatch.setattr(label_mapping.np, "unique", unique)
    original_blocks = label_mapping._blocks
    block_sizes = []

    def blocks(shape, max_pixels):
        for region in original_blocks(shape, max_pixels):
            block_sizes.append(mask[region].size)
            yield region

    monkeypatch.setattr(label_mapping, "_blocks", blocks)
    mask = (np.arange(100 * 73).reshape(100, 73) % 17).astype(np.uint32)
    before = mask.copy()
    mapping = {1: 2, 2: 1}
    result = apply_label_mapping(mask, mapping, inplace=True, max_working_bytes=256)
    np.testing.assert_array_equal(result, reference(before, mapping))
    assert len(block_sizes) > 1
    assert max(block_sizes) * (2 * np.dtype(np.intp).itemsize + 2 * 4 + 2) + 3 * 4 <= 256


def test_identity_mapping_never_walks_pixels(monkeypatch):
    def blocks(*args, **kwargs):
        raise AssertionError("an identity mapping should skip pixel work")

    monkeypatch.setattr(label_mapping, "_blocks", blocks)
    mask = np.zeros((13, 17), dtype=np.uint32)
    assert apply_label_mapping(mask, {0: 0, 1: 1}, inplace=True) is mask


def test_inplace_never_copies_full_mask():
    class NoCopyArray(np.ndarray):
        def copy(self, *args, **kwargs):
            raise AssertionError("inplace mapping must not copy the slide")

    mask = np.array([[1, 2, 3, 999]], dtype=np.uint32).view(NoCopyArray)
    assert apply_label_mapping(mask, {1: 2, 2: 1}, inplace=True) is mask
    np.testing.assert_array_equal(mask, [[2, 1, 3, 999]])


def test_mapping_strided_view_leaves_unselected_pixels_unchanged():
    base = (np.arange(13 * 17).reshape(13, 17) % 5).astype(np.uint32)
    expected = base.copy()
    expected[::2, ::3] = reference(base[::2, ::3], {1: 2, 2: 1})
    apply_label_mapping(base[::2, ::3], {1: 2, 2: 1}, inplace=True,
                        max_working_bytes=128)
    np.testing.assert_array_equal(base, expected)


@pytest.mark.parametrize("mask", [np.zeros((3, 4), dtype=float),
                                  np.zeros((3, 4), dtype=bool),
                                  np.zeros(5, dtype=np.uint32), [[1, 2]]])
def test_invalid_mask_rejected(mask):
    with pytest.raises(TypeError):
        apply_label_mapping(mask, {1: 2})
