"""Exact storage/finalization regressions; synthetic inputs are not model evidence."""

import copy
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest

from optimizations.compact_labels import CompactLabels, resize_labels_nearest
from tile_edges import finalize_raster


@pytest.mark.parametrize('seed', range(8))
def test_overlapping_writes_slices_and_evictions_match_numpy(tmp_path, seed):
    rng = np.random.default_rng(seed)
    reference = np.zeros((53, 67), dtype=np.uint32)
    labels = CompactLabels(reference.shape, tmp_path, cache_mb=256/1024**2, tile_size=8)
    try:
        for _ in range(70):
            y0, y1 = sorted(rng.integers(0, 54, 2))
            x0, x1 = sorted(rng.integers(0, 68, 2))
            value = rng.integers(0, 2**32, (y1-y0, x1-x0), dtype=np.uint32)
            labels[y0:y1, x0:x1] = value
            reference[y0:y1, x0:x1] = value
            np.testing.assert_array_equal(labels[y0:y1, x0:x1], reference[y0:y1, x0:x1])
        np.testing.assert_array_equal(labels[:, :], reference)
        assert labels.max() == reference.max()
        assert labels.statistics['cache_peak_bytes'] <= labels.cache_limit
        with pytest.raises(TypeError, match='implicit full-slide'):
            np.asarray(labels)
    finally:
        scratch = labels.path
        labels.close()
        labels.close()
    assert not Path(scratch).exists()
    assert labels.statistics['scratch_removed']


@pytest.mark.parametrize('target', [(1, 1), (9, 7), (67, 53), (103, 81), (33, 17)])
def test_resize_matches_opencv_including_uint32_labels(tmp_path, target):
    original = np.random.default_rng(24).integers(0, 90000, (53, 67), dtype=np.uint32)
    labels = CompactLabels(original.shape, tmp_path, cache_mb=256/1024**2, tile_size=8)
    labels[:] = original
    try:
        expected = cv2.resize(original.astype(np.int32), target, interpolation=cv2.INTER_NEAREST)
        np.testing.assert_array_equal(resize_labels_nearest(original, *target), expected)
        np.testing.assert_array_equal(resize_labels_nearest(labels, *target), expected)
        original[1:20, 1:20] = np.iinfo(np.uint32).max
        labels[:] = original
        sampled = resize_labels_nearest(labels, 67, 53)
        np.testing.assert_array_equal(sampled, original)
    finally:
        labels.close()


@pytest.mark.parametrize('seed', range(16))
def test_final_raster_matches_unchanged_dense_path_exactly(tmp_path, seed):
    original = np.random.default_rng(seed).integers(0, 8, (39, 47), dtype=np.uint32)
    parents = {1: 6, 2: 6, 4: 3}
    reference = original.copy()
    expected = finalize_raster(reference, copy.deepcopy(parents), 150, 1600, working_mb=.002)
    labels = CompactLabels(original.shape, tmp_path, cache_mb=256/1024**2, tile_size=8)
    labels[:] = original
    try:
        actual = finalize_raster(labels, copy.deepcopy(parents), 150, 1600, working_mb=.002)
        assert actual == expected
        np.testing.assert_array_equal(labels[:], reference)
    finally:
        labels.close()


def test_empty_and_large_implicit_background_remain_sparse(tmp_path):
    labels = CompactLabels((85556, 136935), tmp_path)
    try:
        assert labels.max() == 0
        assert not list(labels.iter_tiles())
        labels[13:17, 600:605] = np.uint32(9)
        labels[-1, -1] = np.uint32(21)
        assert int(labels[-1, -1]) == 21
        labels.map_labels(np.arange(22, dtype=np.uint32))
        assert labels.max() == 21
        assert len(list(labels.iter_tiles())) == 2
        assert Path(labels.path).stat().st_size < 1024**2
        assert labels.statistics['cache_peak_bytes'] <= 2 * 1024**2
        with pytest.raises(MemoryError, match='budget'):
            labels[:]
    finally:
        labels.close()


def test_non_overlapping_concurrent_writes(tmp_path):
    labels = CompactLabels((64, 64), tmp_path, cache_mb=256/1024**2, tile_size=8)
    def write(index):
        labels[index*8:index*8+8, :] = np.uint32(index+1)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(write, range(8)))
        np.testing.assert_array_equal(labels[:], np.repeat(
            np.arange(1, 9, dtype=np.uint32), 8)[:, None].repeat(64, axis=1))
    finally:
        labels.close()


def test_stitching_writeback_matches_numpy(tmp_path, monkeypatch):
    import core_processing as core
    from test_tile_edges import instances
    import threading
    monkeypatch.setattr(core.config, 'TILE_EDGE_POLICY', 'legacy')
    monkeypatch.setattr(core.config, 'DEBUG_MODE', False)
    labels = CompactLabels((40, 50), tmp_path, cache_mb=256/1024**2, tile_size=8)
    reference = np.zeros(labels.shape, dtype=np.uint32)
    try:
        for mask in [reference, labels]:
            parent, counter = {}, [1]
            for x, y in [(2, 3), (7, 9)]:
                result = {'output': {'instances': instances([[2, 2, 13, 14]], (20, 20))},
                          'coords': (x, y)}
                core._process_inference_result(result, parent, mask, counter,
                                               threading.Lock(), str(tmp_path), 1, 1000)
        np.testing.assert_array_equal(labels[:], reference)
    finally:
        labels.close()


@pytest.mark.skipif(sys.platform not in ('win32', 'linux'), reason='Windows and Linux RAM APIs')
def test_system_ram_detection_without_psutil(monkeypatch):
    import core_processing as core

    monkeypatch.setattr(core, 'psutil', None)
    assert core._total_system_ram_bytes() > 0


@pytest.mark.parametrize(
    'height,ram_gib,storage,tile_policy,use_memmap,backend',
    [
        (5, 64, 'auto', 'recover_internal', False, np.ndarray),
        (10, 64, 'auto', 'recover_internal', False, np.ndarray),
        (11, 64, 'auto', 'recover_internal', True, CompactLabels),
        (11, 127, 'auto', 'exclude_internal', False, CompactLabels),
        (11, 128, 'auto', 'recover_internal', False, np.ndarray),
        (11, 256, 'auto', 'recover_internal', False, np.ndarray),
        (11, None, 'auto', 'recover_internal', False, CompactLabels),
        (11, 64, 'auto', 'legacy', True, np.memmap),
        (11, 64, 'memory', 'recover_internal', True, np.ndarray),
        (11, 64, 'memmap', 'recover_internal', False, np.memmap),
        (5, 256, 'compact', 'recover_internal', False, CompactLabels),
    ],
)
def test_storage_selection(
    tmp_path, monkeypatch, height, ram_gib, storage, tile_policy, use_memmap, backend
):
    import core_processing as core

    total_ram_bytes = None if ram_gib is None else ram_gib * 1024 ** 3
    monkeypatch.setattr(core, '_total_system_ram_bytes', lambda: total_ram_bytes)
    monkeypatch.setattr(core.config, 'TILE_EDGE_POLICY', tile_policy)
    monkeypatch.setattr(core.config, 'LABEL_STORAGE', storage)
    monkeypatch.setattr(core.config, 'COMPACT_LABEL_THRESHOLD_PIXELS', 100)
    monkeypatch.setattr(core.config, 'USE_MEMMAP_MASK', use_memmap)

    mask, cleanup = core.create_mask_array(height, 10, str(tmp_path))
    try:
        assert type(mask) is backend
    finally:
        cleanup()


@pytest.mark.parametrize('executor', ['process_all_windows', 'process_selected_windows_threaded'])
def test_compact_scratch_failures_abort_and_cleanup(tmp_path, monkeypatch, executor):
    from test_tile_edges import core as core_fixture, ArrayHandler, RectanglePredictor
    core = core_fixture.__wrapped__(monkeypatch)
    monkeypatch.setattr(core.config, 'LABEL_STORAGE', 'compact')
    def fail(*args, **kwargs):
        raise OSError('injected scratch write failure')
    monkeypatch.setattr(CompactLabels, '__setitem__', fail)
    args = [ArrayHandler(), RectanglePredictor(), (20, 20), (10, 10), 1, 150, str(tmp_path)]
    if executor == 'process_selected_windows_threaded':
        args.append([(0, 0), (10, 0)])
    with pytest.raises(OSError, match='injected scratch'):
        getattr(core, executor)(*args)
    assert not list(tmp_path.glob('adifind_labels_*.sqlite'))


def test_empty_compact_finalization_and_overlay(tmp_path):
    from visualization import create_optimized_mask_overlay
    labels = CompactLabels((40, 50), tmp_path)
    try:
        assert finalize_raster(labels, {}, 1, 1000) == ({}, [], {})
        overlay = create_optimized_mask_overlay(labels, {}, [], 9, 7, .18)
        np.testing.assert_array_equal(overlay, np.zeros((7, 9, 3), dtype=np.uint8))
    finally:
        labels.close()


@pytest.mark.parametrize('storage', ['auto', 'memory', 'memmap', 'compact'])
def test_storage_cli_options_are_saved_in_batch_provenance(monkeypatch, storage):
    from argument_parser import parse_arguments
    from batch_processing import BatchProcessor
    monkeypatch.setattr(sys, 'argv', ['main.py', 'slide.svs', '--label_storage', storage,
                                     '--label_cache_mb', '8'])
    processor = BatchProcessor.__new__(BatchProcessor)
    processor.args = parse_arguments()
    snapshot = processor._get_config_snapshot()
    assert snapshot['LABEL_STORAGE'] == storage
    assert snapshot['LABEL_CACHE_MB'] == 8
    assert snapshot['COMPACT_LABEL_RAM_THRESHOLD_GIB'] == 128


@pytest.mark.parametrize('first_run,first_backend', [
    (['--label_storage', 'compact', '--label_cache_mb', '8'], CompactLabels),
    (['--memmap_mask', '--label_cache_mb', '8'], np.memmap),
    (['--low_memory'], np.memmap),
])
def test_storage_options_are_resolved_per_run(tmp_path, monkeypatch, first_run, first_backend):
    import config as config_module
    import configuration_manager
    import core_processing
    from argument_parser import parse_arguments
    from batch_processing import BatchProcessor
    from config import Config

    config = Config()
    monkeypatch.setattr(config_module, 'config', config)
    monkeypatch.setattr(configuration_manager, 'config', config)
    monkeypatch.setattr(core_processing, 'config', config)
    monkeypatch.setattr(configuration_manager, '_auto_detect_low_memory', lambda: None)

    monkeypatch.setattr(sys, 'argv', ['main.py', 'slide.svs', *first_run])
    configuration_manager.update_config_from_args(parse_arguments())
    mask, cleanup = core_processing.create_mask_array(10, 10, str(tmp_path))
    try:
        assert type(mask) is first_backend
        expected_cache_mb = 8 if '--label_cache_mb' in first_run else Config.LABEL_CACHE_MB
        assert config.LABEL_CACHE_MB == expected_cache_mb
    finally:
        cleanup()

    monkeypatch.setattr(sys, 'argv', ['main.py', 'slide.svs', '--tile_edge_policy', 'legacy'])
    args = parse_arguments()
    processor = BatchProcessor.__new__(BatchProcessor)
    processor.args = args
    snapshot = processor._get_config_snapshot()
    assert snapshot['LABEL_STORAGE'] == Config.LABEL_STORAGE
    assert snapshot['LABEL_CACHE_MB'] == Config.LABEL_CACHE_MB

    configuration_manager.update_config_from_args(args)
    assert config.LABEL_STORAGE == Config.LABEL_STORAGE
    assert config.LABEL_CACHE_MB == Config.LABEL_CACHE_MB
    assert not config.LOW_MEMORY_MODE
    assert not config.USE_MEMMAP_MASK
    mask, cleanup = core_processing.create_mask_array(10, 10, str(tmp_path))
    try:
        assert type(mask) is np.ndarray
    finally:
        cleanup()
