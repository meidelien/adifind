"""Apply simultaneous label substitutions without a slide-sized temporary.

The scratch budget includes the NumPy lookup arrays and conservative allowances
for each block's index/gather buffers. The caller's mapping and mask, and the
requested output when ``inplace=False``, are not counted as scratch storage.
"""

from collections.abc import Mapping
from operator import index

import numpy as np


def _blocks(shape, max_pixels):
    """Yield views, never flattening a strided or memory-mapped whole slide."""
    height, width = shape
    if width <= max_pixels:
        rows = max(1, max_pixels // max(1, width))
        for y in range(0, height, rows):
            yield (slice(y, min(y + rows, height)), slice(None))
    else:
        for y in range(height):
            for x in range(0, width, max_pixels):
                yield (slice(y, y + 1), slice(x, min(x + max_pixels, width)))


def _may_overlap(mask):
    """Conservatively reject views whose pixels can share writable bytes."""
    extent = mask.dtype.itemsize
    for stride, size in sorted((abs(stride), size)
                               for stride, size in zip(mask.strides, mask.shape)
                               if size > 1):
        if stride < extent:
            return True
        extent += stride * (size - 1)
    return False


def apply_label_mapping(mask, mapping_dict, *, inplace=False,
                        max_working_bytes=64 * 1024 * 1024):
    """Map a 2D integer label mask exactly, retaining unknown labels unchanged.

    Mappings are simultaneous: ``{1: 2, 2: 3}`` changes original 1s to 2s,
    never to 3s. Zero is an ordinary label. The source is unchanged unless
    ``inplace=True``; in that case the same array (including a memmap) is
    returned. Common sliced, transposed, and reversed views are supported.

    Compact label IDs use a dense lookup table; sparse or negative IDs use
    sorted keys. Neither path scans all labels with ``unique``, allocates from
    the largest *output* label, nor makes a full-slide temporary in place.
    Lookup arrays and block temporaries fit within ``max_working_bytes``.
    The budget must accommodate the lookup and at least one pixel of scratch.
    Invalid mappings are rejected before any pixels are changed.
    """
    if not isinstance(mask, np.ndarray) or mask.ndim != 2:
        raise TypeError("mask must be a two-dimensional NumPy array")
    if mask.dtype.kind not in "ui":
        raise TypeError("mask must have an integer label dtype")
    if not isinstance(mapping_dict, Mapping):
        raise TypeError("mapping_dict must be a mapping of integer labels")
    try:
        budget = index(max_working_bytes)
    except TypeError as exc:
        raise TypeError("max_working_bytes must be a positive integer") from exc
    if budget <= 0:
        raise ValueError("max_working_bytes must be positive")
    if inplace and not mask.flags.writeable:
        raise ValueError("inplace label mapping requires a writable mask")
    if inplace and mask.size and _may_overlap(mask):
        raise ValueError("inplace label mapping requires non-overlapping pixels")

    limits = np.iinfo(mask.dtype)
    count = 0
    first_key = None
    last_key = None
    for key, value in mapping_dict.items():
        try:
            key, value = index(key), index(value)
        except TypeError as exc:
            raise TypeError("mapping keys and values must be integers") from exc
        if not (limits.min <= key <= limits.max
                and limits.min <= value <= limits.max):
            raise ValueError("mapping keys and values must fit the mask dtype")
        if key != value:
            count += 1
            first_key = key if first_key is None else min(first_key, key)
            last_key = key if last_key is None else max(last_key, key)

    if not count or not mask.size:
        return mask if inplace else mask.copy()

    itemsize = mask.dtype.itemsize
    # searchsorted indices, their boolean-selected copy, a possible contiguous
    # source/gather copy, a gathered value, and comparison/selection masks.
    per_pixel = 2 * np.dtype(np.intp).itemsize + 2 * itemsize + 2
    sparse_bytes = 2 * count * itemsize
    dense_bytes = (last_key + 1) * itemsize if first_key >= 0 else budget + 1
    # A compact slide LUT is worthwhile even when only a few labels change.
    # Otherwise one merge near label 20,000 would send every pixel through
    # searchsorted despite its dense lookup needing less than 80 KiB.
    dense = (dense_bytes <= max(1024 * 1024, sparse_bytes * 4)
             and dense_bytes + per_pixel <= budget)
    lookup_bytes = dense_bytes if dense else sparse_bytes
    if lookup_bytes + per_pixel > budget:
        raise ValueError("max_working_bytes is too small for the label lookup")
    block_pixels = (budget - lookup_bytes) // per_pixel

    if dense:
        lookup = np.arange(last_key + 1, dtype=mask.dtype)
        for key, value in mapping_dict.items():
            if key != value:
                lookup[index(key)] = value
    else:
        keys = np.fromiter((index(key) for key, value in mapping_dict.items()
                            if key != value), dtype=mask.dtype, count=count)
        # Heapsort needs no auxiliary array proportional to the key count.
        keys.sort(kind="heapsort")
        values = np.fromiter((index(mapping_dict[index(key)]) for key in keys),
                             dtype=mask.dtype, count=count)

    result = mask if inplace else np.empty(mask.shape, dtype=mask.dtype)
    for region in _blocks(mask.shape, block_pixels):
        source = mask[region]
        target = result[region]
        if dense:
            if source.max() <= last_key and (mask.dtype.kind == "u" or source.min() >= 0):
                target[...] = lookup[source]
            else:
                valid = source <= last_key
                if mask.dtype.kind == "i":
                    valid &= source >= 0
                if not inplace:
                    target[...] = source
                target[valid] = lookup[source[valid]]
        else:
            positions = np.searchsorted(keys, source)
            np.minimum(positions, count - 1, out=positions)
            valid = keys[positions] == source
            if not inplace:
                target[...] = source
            target[valid] = values[positions[valid]]
    return result
