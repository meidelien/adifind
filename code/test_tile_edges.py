"""Synthetic algorithm regressions, not model or WSI equivalence evidence."""

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
from PIL import Image
from skimage.measure import regionprops_table

from tile_edges import RecoveryPlan, TileEdgeRecoveryError, edge_flags, finalize_raster, mask_spans


def instances(rectangles, shape, scores=None):
    from detectron2.structures import Boxes, Instances

    result = Instances(shape)
    result.pred_boxes = Boxes(torch.tensor(rectangles, dtype=torch.float32).reshape(-1, 4))
    result.scores = torch.tensor(scores or [0.99] * len(rectangles))
    masks = torch.zeros((len(rectangles), *shape), dtype=torch.bool)
    for i, (x1, y1, x2, y2) in enumerate(rectangles):
        masks[i, y1:y2, x1:x2] = True
    result.pred_masks = masks
    return result


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_internal_sides_mask_edges_box_gaps_and_slide_borders(backend):
    value = instances([[0, 4, 8, 12], [4, 0, 12, 8], [12, 4, 20, 12], [4, 12, 12, 20]], (20, 20))
    boxes, masks = value.pred_boxes.tensor, value.pred_masks
    if backend == "numpy":
        boxes, masks = boxes.numpy(), masks.numpy()
    assert bool(edge_flags(boxes, masks, 10, 10, (40, 40)).all())
    assert not bool(edge_flags(boxes, masks, 0, 0, (20, 20)).any())
    value = instances([[0, 3, 17, 17]], (20, 20))
    value.pred_masks[:, :, :3] = False
    assert bool(edge_flags(value.pred_boxes.tensor, value.pred_masks, 10, 10, (40, 40))[0])


@pytest.mark.parametrize("seed", range(16))
def test_raster_measurements_match_independent_regionprops_with_merged_roots(seed):
    rng = np.random.default_rng(seed)
    original = rng.integers(0, 7, size=(31, 37), dtype=np.uint32)
    parents = {1: 6, 2: 6, 4: 3}
    expected = original.copy()
    expected[(original == 1) | (original == 2)] = 6
    expected[original == 4] = 3
    props = regionprops_table(expected, properties=("label", "area", "centroid", "bbox"))
    minimum, maximum = 100, 500
    valid = [
        int(label)
        for label, area in zip(props["label"], props["area"])
        if minimum <= area <= maximum
    ]
    reference = np.zeros_like(original)
    for aid, label in enumerate(valid, 1):
        reference[expected == label] = aid
    areas, ids, actual = finalize_raster(original, parents, minimum, maximum, working_mb=0.001)
    np.testing.assert_array_equal(original, reference)
    assert ids == list(range(1, len(valid) + 1))
    for aid, label in enumerate(valid, 1):
        i = list(props["label"]).index(label)
        assert areas[aid] == props["area"][i]
        assert actual[aid]["centroid_x"] == props["centroid-1"][i]
        assert actual[aid]["centroid_y"] == props["centroid-0"][i]
        assert actual[aid]["bbox"] == tuple(props[f"bbox-{j}"][i] for j in range(4))


def test_uint32_disconnected_labels_empty_rasters_and_inclusive_thresholds():
    mask = np.array([[0, 70001, 70001], [70002, 0, 0]], dtype=np.uint32)
    areas, ids, props = finalize_raster(mask, {70002: 70001}, 3, 3, working_mb=0.001)
    assert areas == {1: 3} and ids == [1]
    assert props[1]["bbox"] == (0, 0, 2, 3)
    assert mask.dtype == np.uint32
    for shape in ((0, 0), (0, 3), (2, 0)):
        assert finalize_raster(np.zeros(shape, dtype=np.uint32), {}, 1, 100) == ({}, [], {})


def test_global_spans_preserve_holes_and_recovery_budget_fails_explicitly():
    mask = np.array([[1, 0, 1], [1, 1, 0]], dtype=bool)
    spans, bbox = mask_spans(mask, 10, 20, 100)
    np.testing.assert_array_equal(spans, [[2010, 2011], [2012, 2013], [2110, 2112]])
    assert bbox == (20, 10, 22, 13)
    plan = RecoveryPlan("recover_internal", (40, 40), max_views=0)
    with pytest.raises(TileEdgeRecoveryError):
        plan.observe(
            np.array([[0, 0, 3, 2]]), mask[None], np.array([0.99]), np.array([True]), 10, 20, 0.95
        )


def test_recovery_never_uses_negative_origins_on_a_slide_smaller_than_the_tile():
    plan = RecoveryPlan("recover_internal", (40, 10))
    value = instances([[2, 0, 8, 12]], (20, 20))
    plan.observe(
        value.pred_boxes.tensor.numpy(),
        value.pred_masks.numpy(),
        value.scores.numpy(),
        np.array([True]),
        0,
        10,
        0.95,
    )
    request = plan.ordered_requests()[0]
    assert request.x == 0 and request.y >= 0


@pytest.fixture
def core(monkeypatch):
    import core_processing as module

    monkeypatch.setattr(module.config, "TILE_EDGE_POLICY", "recover_internal")
    monkeypatch.setattr(module.config, "MAX_IO_WORKERS", 4)
    monkeypatch.setattr(module.config, "BATCH_INFERENCE_SIZE", 2)
    monkeypatch.setattr(module.config, "DEBUG_MODE", False)
    monkeypatch.setattr(module.config, "ENABLE_PROFILING", False)
    monkeypatch.setattr(module.config, "MEMORY_EFFICIENT_MODE", True)
    monkeypatch.setattr(module.config, "MAX_FULL_MASK_PIXELS", 0)
    monkeypatch.setattr(module.config, "USE_MEMMAP_MASK", False)
    monkeypatch.setattr(
        module, "_initialize_processing_runtime", lambda handler, *a, **k: (handler, False, None)
    )
    monkeypatch.setattr(module, "_cleanup_processing_runtime", lambda *a: None)
    monkeypatch.setattr(
        module, "_prepare_window_arrays", lambda image: (np.array(image), np.array(image))
    )
    monkeypatch.setattr(module, "log_resource_snapshot", lambda *a: None)
    monkeypatch.setattr(module.monitor, "log_gpu_status", lambda *a: None)
    monkeypatch.setattr(module.memory_manager, "acquire_label_mapping_lock", lambda **k: None)
    monkeypatch.setattr(module.memory_manager, "release_label_mapping_lock", lambda *a: None)
    return module


class ArrayHandler:
    width, height = 30, 20

    def read_region(self, origin, level, size):
        x, y = origin
        return Image.new("RGB", size, (x, y, 0))


class RectanglePredictor:
    """Synthetic rectangle fixture wider than the primary windows' overlap."""

    def __init__(self, recover=True):
        self.recover = recover

    def __call__(self, images):
        outputs = []
        for image in images:
            x, y = map(int, image[0, 0, :2])
            h, w = image.shape[:2]
            rect = [[max(0, 8 - x), 4 - y, min(w, 22 - x), 12 - y]]
            if not self.recover and x not in (0, 10):
                rect = []
            outputs.append({"instances": instances(rect, (h, w))})
        return outputs


@pytest.mark.parametrize("executor", ["process_all_windows", "process_selected_windows_threaded"])
def test_both_partial_views_recover_one_cell_without_double_counting(core, tmp_path, executor):
    result = getattr(core, executor)(
        ArrayHandler(),
        RectanglePredictor(),
        (20, 20),
        (10, 10),
        1,
        150,
        str(tmp_path),
        [(0, 0), (10, 0)],
    )
    mask, areas, ids, _, _, props, cleanup = result
    try:
        assert areas == {1: 112} and ids == [1]
        assert np.count_nonzero(mask) == 112
        assert props[1]["bbox"] == (4, 8, 12, 22)
        assert props[1]["centroid_x"] == 14.5
        report = json.loads((tmp_path / "tile_edge_report.json").read_text())
        assert report["clipped_views"] == report["windows"] == 2
        assert report["selected_complete_detections"] == 2
        assert report["unmatched_views"] == 0
        assert core.get_last_execution_diagnostics()["measurement_basis"] == "final_raster"
    finally:
        cleanup()


def test_unrecoverable_views_are_excluded_without_inventing_a_contour(core, tmp_path):
    result = core.process_selected_windows_threaded(
        ArrayHandler(),
        RectanglePredictor(False),
        (20, 20),
        (10, 10),
        1,
        150,
        str(tmp_path),
        [(0, 0), (10, 0)],
    )
    assert result[1] == {} and not np.any(result[0])
    assert json.loads((tmp_path / "tile_edge_report.json").read_text())["unmatched_views"] == 2
    result[-1]()


def test_rejected_high_score_view_cannot_suppress_a_complete_cell(core, tmp_path):
    value = instances([[0, 4, 12, 16], [3, 4, 12, 16]], (20, 20), [0.999, 0.99])
    raster = np.zeros((40, 40), dtype=np.uint32)
    core._process_inference_result(
        {"output": {"instances": value}, "coords": (10, 10)},
        {},
        raster,
        [1],
        threading.Lock(),
        str(tmp_path),
        1,
        1000,
    )
    assert np.count_nonzero(raster) == 108


def test_parallel_overlapping_writers_preserve_one_union_and_exact_area(core, tmp_path):
    raster, parents, counter, lock = np.zeros((20, 20), dtype=np.uint32), {}, [1], threading.Lock()
    value = instances([[4, 4, 12, 12]], (20, 20))

    def write(_):
        core._process_inference_result(
            {"output": {"instances": value}, "coords": (0, 0)},
            parents,
            raster,
            counter,
            lock,
            str(tmp_path),
            1,
            1000,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, range(24)))
    assert finalize_raster(raster, parents, 1, 1000)[0] == {1: 64}


def test_fatal_primary_worker_error_propagates(core, tmp_path, monkeypatch):
    def fail(*a, **k):
        raise TileEdgeRecoveryError("injected limit failure")

    monkeypatch.setattr(core, "_process_inference_result", fail)
    with pytest.raises(TileEdgeRecoveryError, match="injected"):
        core.process_selected_windows_threaded(
            ArrayHandler(),
            RectanglePredictor(),
            (20, 20),
            (10, 10),
            1,
            150,
            str(tmp_path),
            [(0, 0), (10, 0)],
        )


def test_recovery_failure_releases_owned_mask_scratch(core, tmp_path, monkeypatch):
    cleaned = []
    monkeypatch.setattr(
        core,
        "create_mask_array",
        lambda h, w, *a: (np.zeros((h, w), dtype=np.uint32), lambda: cleaned.append(True)),
    )

    class FailedRecovery(RectanglePredictor):
        def __call__(self, images):
            if int(images[0][0, 0, 0]) not in (0, 10):
                raise RuntimeError("actual recovery call failed")
            return super().__call__(images)

    with pytest.raises(RuntimeError, match="recovery call failed"):
        core.process_selected_windows_threaded(
            ArrayHandler(),
            FailedRecovery(),
            (20, 20),
            (10, 10),
            1,
            150,
            str(tmp_path),
            [(0, 0), (10, 0)],
        )
    assert cleaned == [True]


@pytest.mark.parametrize("policy", ["recover_internal", "legacy", "exclude_internal"])
def test_cli_policy_is_explicit_and_saved_in_batch_snapshot(monkeypatch, policy):
    from argument_parser import parse_arguments
    from batch_processing import BatchProcessor

    monkeypatch.setattr(sys, "argv", ["main.py", "slide.svs", "--tile_edge_policy", policy])
    args = parse_arguments()
    assert args.tile_edge_policy == policy
    processor = BatchProcessor.__new__(BatchProcessor)
    processor.args = args
    assert processor._get_config_snapshot()["TILE_EDGE_POLICY"] == policy
