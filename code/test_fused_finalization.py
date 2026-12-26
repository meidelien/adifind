"""Differential coverage for the single-pass incremental mask finalizer.

The reference below independently performs the original three simultaneous
pixel mappings. It deliberately retains the original property accumulation
order and arithmetic, including identity behavior for missing properties.
"""

import copy

import numpy as np
import pytest


def _root(parent, label):
    """Resolve a forest without calling the production union-find helper."""
    while label in parent and parent[label] != label:
        label = parent[label]
    return label


def _substitute(mask, mapping):
    return np.array(
        [mapping.get(int(label), int(label)) for label in mask.flat],
        dtype=mask.dtype,
    ).reshape(mask.shape)


def _three_pass_reference(mask, parent, properties, minimum, maximum):
    assigned = set(parent) | set(properties)
    assigned.update(_root(parent, label) for label in tuple(assigned))
    assigned.discard(0)
    result = _substitute(mask, {label: _root(parent, label) for label in assigned})

    merged = {}
    for label, prop in properties.items():
        root = _root(parent, label)
        group = merged.setdefault(root, {
            "area": 0,
            "x_sum": 0.0,
            "y_sum": 0.0,
            "min_row": float("inf"),
            "min_col": float("inf"),
            "max_row": 0,
            "max_col": 0,
        })
        group["area"] += prop["area"]
        group["x_sum"] += prop["centroid_x"] * prop["area"]
        group["y_sum"] += prop["centroid_y"] * prop["area"]
        bbox = prop["bbox"]
        group["min_row"] = min(group["min_row"], bbox[0])
        group["min_col"] = min(group["min_col"], bbox[1])
        group["max_row"] = max(group["max_row"], bbox[2])
        group["max_col"] = max(group["max_col"], bbox[3])

    valid = [root for root, prop in merged.items()
             if minimum <= prop["area"] <= maximum]
    area_map = {
        label: _root(parent, label) if _root(parent, label) in valid else 0
        for label in properties
    }
    result = _substitute(result, area_map)
    relabel = {0: 0}
    relabel.update((root, index) for index, root in enumerate(sorted(valid), 1))
    result = _substitute(result, relabel)

    areas, ids, final = {}, [], {}
    for index, root in enumerate(sorted(valid), 1):
        group = merged[root]
        areas[index] = group["area"]
        ids.append(index)
        final[index] = {
            "area": group["area"],
            "centroid_x": group["x_sum"] / group["area"],
            "centroid_y": group["y_sum"] / group["area"],
            "bbox": (group["min_row"], group["min_col"],
                     group["max_row"], group["max_col"]),
        }
    return result, areas, ids, final


def _prop(area, x=1.5, y=2.5, bbox=(0, 0, 4, 5)):
    return {"area": area, "centroid_x": x, "centroid_y": y, "bbox": bbox}


@pytest.fixture
def finalizer(monkeypatch):
    import core_processing as core

    # This oracle intentionally tests the historical summed-property path.
    monkeypatch.setattr(core.config, "TILE_EDGE_POLICY", "legacy")
    monkeypatch.setattr(core.config, "MEMORY_EFFICIENT_MODE", True)
    # Also exercise the incremental branch for zero-sized arrays.
    monkeypatch.setattr(core.config, "MAX_FULL_MASK_PIXELS", -1)
    monkeypatch.setattr(core.config, "ENABLE_GPU_LABEL_MAPPING", False)
    monkeypatch.setattr(core.config, "LABEL_MAPPING_WORKING_MB", 2048 / 1024 ** 2,
                        raising=False)
    monkeypatch.setattr(core.memory_manager, "acquire_label_mapping_lock",
                        lambda timeout=600: "test-lock")
    monkeypatch.setattr(core.memory_manager, "release_label_mapping_lock",
                        lambda lock: None)
    monkeypatch.setattr(core, "_cleanup_processing_runtime", lambda *args: None)
    monkeypatch.setattr(core, "log_resource_snapshot", lambda *args: None)
    return core


def _finalize(core, mask, parent, properties, minimum=1, maximum=10000):
    windows, coords = ["retained-window"], [(3, 4)]
    cleanup = lambda: None
    diagnostics = {}
    result = core._finalize_processed_mask(
        full_mask=mask,
        parent=copy.deepcopy(parent),
        adipocyte_properties=copy.deepcopy(properties),
        min_area_threshold_pixels=minimum,
        max_area_threshold_pixels=maximum,
        height=mask.shape[0],
        width=mask.shape[1],
        image_handler=None,
        async_enabled=False,
        gpu_profiler=None,
        mask_cleanup=cleanup,
        postprocessed_windows=windows,
        processed_window_coords=coords,
        diagnostics=diagnostics,
    )
    assert result[3] is windows
    assert result[4] is coords
    assert result[6] is cleanup
    return result, diagnostics


def _assert_matches_reference(core, mask, parent, properties,
                              minimum=1, maximum=10000):
    expected = _three_pass_reference(mask, parent, properties, minimum, maximum)
    result, diagnostics = _finalize(core, mask, parent, properties, minimum, maximum)
    assert result[0] is mask
    np.testing.assert_array_equal(result[0], expected[0])
    assert result[1] == expected[1]
    assert result[2] == expected[2]
    assert result[5] == expected[3]
    assert diagnostics["label_mapping_path"] == "cpu_fused"
    assert diagnostics["final_adipocytes"] == len(expected[2])
    return result, diagnostics


def test_chained_unions_inclusive_thresholds_weighted_centroids_and_bboxes(finalizer):
    mask = np.array([[80, 20, 30, 4, 11, 12, 0],
                     [6, 70, 80, 4, 11, 12, 0]], dtype=np.uint32)
    # Roots do not need to be the lowest label, and properties are unordered.
    parent = {80: 20, 20: 30, 30: 30, 70: 6, 6: 6}
    properties = {
        80: _prop(2, 1.25, 2.0, (1, 1, 4, 6)),
        12: _prop(11),                 # above maximum
        30: _prop(3, 5.5, 7.0, (2, 0, 9, 7)),
        4: _prop(4, 2.25, 3.75),       # exactly minimum
        11: _prop(3),                  # below minimum
        20: _prop(5, 3.0, 4.0, (0, 2, 6, 10)),
        70: _prop(1, 0.5, 1.0),
        6: _prop(4, 4.0, 6.0),
    }
    result, _diagnostics = _assert_matches_reference(
        finalizer, mask, parent, properties, minimum=4, maximum=10)
    np.testing.assert_array_equal(
        mask, [[3, 3, 3, 1, 0, 0, 0], [2, 2, 3, 1, 0, 0, 0]])
    assert result[1] == {1: 4, 2: 5, 3: 10}
    assert result[2] == [1, 2, 3]
    assert result[5][3] == {
        "area": 10, "centroid_x": 3.4, "centroid_y": 4.5,
        "bbox": (0, 0, 9, 10),
    }


@pytest.mark.parametrize("seed", range(40))
def test_random_forests_match_original_three_pass_outputs(finalizer, seed):
    rng = np.random.default_rng(seed)
    labels = rng.choice(np.arange(1, 100), size=15, replace=False).tolist()
    parent = {}
    # Index order guarantees an acyclic forest while label values are arbitrary.
    for position, label in enumerate(labels):
        if position and rng.random() < 0.8:
            parent[label] = labels[int(rng.integers(position))]
        else:
            parent[label] = label
    properties = {}
    for label in rng.permutation(labels).tolist():
        row, col = rng.integers(0, 20, size=2).tolist()
        properties[label] = _prop(
            int(rng.integers(1, 20)), float(rng.random() * 20),
            float(rng.random() * 20),
            (row, col, row + int(rng.integers(1, 8)),
             col + int(rng.integers(1, 8))),
        )
    mask = rng.choice([0] + labels, size=(13, 17)).astype(np.uint32)
    _assert_matches_reference(finalizer, mask, parent, properties,
                              minimum=10, maximum=50)


def test_missing_root_properties_and_unknown_labels_keep_legacy_identity(finalizer):
    mask = np.array([[0, 10, 20, 41, 7, 200]], dtype=np.uint32)
    # The invalid component's root (20) has no property entry. The old filter
    # therefore leaves it unchanged; fusion must not silently change that rule.
    parent = {10: 20, 41: 41}
    properties = {10: _prop(1), 41: _prop(8), 200: _prop(7)}
    _assert_matches_reference(finalizer, mask, parent, properties, 5, 10)
    np.testing.assert_array_equal(mask, [[0, 20, 20, 1, 7, 2]])


@pytest.mark.parametrize("shape", [(0, 0), (0, 7), (6, 0), (4, 5)])
def test_empty_inputs_need_no_mapping_pass(finalizer, shape):
    mask = np.zeros(shape, dtype=np.uint32)
    result, diagnostics = _assert_matches_reference(finalizer, mask, {}, {})
    assert result[1] == {}
    assert result[2] == []
    assert result[5] == {}
    assert diagnostics["label_mapping_passes"] == 0


def test_empty_properties_still_apply_union_mapping(finalizer):
    mask = np.array([[0, 3, 9, 4]], dtype=np.uint32)
    result, diagnostics = _assert_matches_reference(
        finalizer, mask, {3: 9}, {})
    np.testing.assert_array_equal(mask, [[0, 9, 9, 4]])
    assert result[5] == {}
    assert diagnostics["label_mapping_passes"] == 1


def test_all_components_filtered_out(finalizer):
    mask = np.array([[2, 3, 3], [0, 7, 7]], dtype=np.uint32)
    properties = {2: _prop(2), 3: _prop(3), 7: _prop(20)}
    result, _diagnostics = _assert_matches_reference(
        finalizer, mask, {2: 3}, properties, minimum=6, maximum=10)
    assert not mask.any()
    assert result[1] == {}
    assert result[2] == []


@pytest.mark.parametrize("view_kind", ["columns", "reversed", "transposed", "fortran"])
def test_strided_masks_update_original_storage(finalizer, view_kind):
    base = np.tile(np.array([0, 20, 30, 4, 20, 0], dtype=np.uint32), (8, 1))
    original_base = base.copy()
    if view_kind == "columns":
        mask = base[:, ::2]
    elif view_kind == "reversed":
        mask = base[::-1, ::-1]
    elif view_kind == "transposed":
        mask = base.T
    else:
        base = np.asfortranarray(base)
        mask = base
    properties = {20: _prop(3), 30: _prop(5), 4: _prop(9)}
    result, _diagnostics = _assert_matches_reference(
        finalizer, mask, {20: 30}, properties)
    assert np.shares_memory(result[0], base)
    assert not np.array_equal(base, original_base)
    if view_kind == "columns":
        np.testing.assert_array_equal(base[:, 1::2], original_base[:, 1::2])


def test_memmap_identity_and_on_disk_changes_are_preserved(finalizer, tmp_path):
    path = tmp_path / "mask.uint32"
    mask = np.memmap(str(path), mode="w+", dtype=np.uint32, shape=(4, 7))
    try:
        mask[:] = np.resize(np.array([0, 40, 9, 25], dtype=np.uint32), mask.shape)
        properties = {40: _prop(2), 9: _prop(3), 25: _prop(8)}
        expected = _three_pass_reference(mask, {40: 9}, properties, 1, 10000)[0]
        result, diagnostics = _assert_matches_reference(
            finalizer, mask, {40: 9}, properties)
        assert result[0] is mask
        assert diagnostics["mask_backend"] == "memmap"
        mask.flush()
        reopened = np.memmap(str(path), mode="r", dtype=np.uint32, shape=mask.shape)
        try:
            np.testing.assert_array_equal(reopened, expected)
        finally:
            reopened._mmap.close()
    finally:
        mask._mmap.close()


def test_none_properties_retain_regionprops_fallback(finalizer):
    mask = np.array([[4, 4, 0, 9], [8, 0, 0, 9], [0, 0, 7, 7]], dtype=np.uint32)
    result, diagnostics = _finalize(
        finalizer, mask, {8: 4}, None, minimum=3, maximum=3)
    np.testing.assert_array_equal(result[0], [[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
    assert result[1] == {1: 3}
    assert result[2] == [1]
    assert result[5][1] == {
        "area": 3, "centroid_x": 1 / 3, "centroid_y": 1 / 3,
        "bbox": (0, 0, 2, 2),
    }
    assert "label_mapping_path" not in diagnostics


def test_fusion_invokes_one_inplace_mapper_with_bounded_blocks(finalizer, monkeypatch):
    from optimizations import label_mapping

    class NoWholeMaskCopy(np.ndarray):
        def copy(self, *args, **kwargs):
            raise AssertionError("full mask must not be copied")

        def flatten(self, *args, **kwargs):
            raise AssertionError("full mask must not be flattened")

    mask = np.tile(np.array([0, 40, 9, 25], dtype=np.uint32), (128, 96))
    mask = mask.view(NoWholeMaskCopy)
    properties = {40: _prop(2), 9: _prop(3), 25: _prop(8)}
    expected = _three_pass_reference(mask, {40: 9}, properties, 1, 10000)[0]
    original_address = mask.__array_interface__["data"][0]
    mapper_calls, block_sizes = [], []
    actual_mapper = label_mapping.apply_label_mapping
    actual_blocks = label_mapping._blocks

    def mapper_spy(array, mapping, **kwargs):
        mapper_calls.append((array, kwargs))
        assert array is mask
        assert kwargs == {"inplace": True, "max_working_bytes": 2048}
        return actual_mapper(array, mapping, **kwargs)

    def blocks_spy(shape, max_pixels):
        for region in actual_blocks(shape, max_pixels):
            block = mask[region]
            assert np.shares_memory(block, mask)
            assert block.size <= max_pixels
            assert block.nbytes < 2048
            block_sizes.append(block.size)
            yield region

    def unexpected(*args, **kwargs):
        raise AssertionError("incremental finalization must not rescan or copy the mask")

    monkeypatch.setattr(label_mapping, "apply_label_mapping", mapper_spy)
    monkeypatch.setattr(label_mapping, "_blocks", blocks_spy)
    monkeypatch.setattr(finalizer, "apply_label_mapping_memory_efficient", unexpected)
    monkeypatch.setattr(finalizer, "regionprops_table", unexpected)
    # Neither finalization nor the bounded mapper needs these whole-mask APIs.
    with monkeypatch.context() as guarded:
        guarded.setattr(np, "unique", unexpected)
        guarded.setattr(np, "copy", unexpected)
        guarded.setattr(np, "empty_like", unexpected)
        result, diagnostics = _finalize(finalizer, mask, {40: 9}, properties)

    assert len(mapper_calls) == 1
    assert len(block_sizes) > 1
    assert sum(block_sizes) == mask.size
    assert result[0] is mask
    assert mask.__array_interface__["data"][0] == original_address
    assert diagnostics["label_mapping_passes"] == 1
    np.testing.assert_array_equal(mask, expected)
