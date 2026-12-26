"""Replay label finalization and QuPath export on identical saved detections.

Checkpoints are local trusted pickle metadata and lossless run-length encoded
NumPy blocks. Slide inference, checkpoint I/O, hashing and output comparisons
are excluded from the stage timers. The large-slide incremental path keeps one
full mask in RAM. Process RSS peaks are sampled every 10 ms.
"""

import argparse
import gc
import hashlib
import importlib.util
import inspect
import json
import logging
from pathlib import Path
import pickle
import subprocess
import sys
import threading
import time

BLOCK_PIXELS = 2_000_000
ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(mask):
    result = hashlib.sha256()
    flat = mask.reshape(-1)
    for start in range(0, flat.size, BLOCK_PIXELS):
        result.update(flat[start:start + BLOCK_PIXELS])
    return result.hexdigest()


def measured(operation):
    import psutil

    process = psutil.Process()
    initial = process.memory_info().rss
    peak = [initial]
    stopped = threading.Event()

    def sample():
        while not stopped.wait(0.01):
            peak[0] = max(peak[0], process.memory_info().rss)

    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    started = time.perf_counter()
    try:
        result = operation()
        seconds = time.perf_counter() - started
        peak[0] = max(peak[0], process.memory_info().rss)
    finally:
        stopped.set()
        worker.join()
    return result, dict(seconds=seconds, rss_start=initial, rss_peak=peak[0],
                        rss_growth=peak[0] - initial)


def save_checkpoint(directory, params, config):
    import numpy as np

    metadata = dict(params)
    mask = metadata.pop('full_mask')
    for key in ('image_handler', 'gpu_profiler', 'mask_cleanup'):
        metadata.pop(key, None)
    metadata.update(shape=mask.shape, dtype=mask.dtype.str)
    metadata['config'] = {key: getattr(config, key) for key in dir(config)
                          if key.isupper() and isinstance(getattr(config, key),
                              (str, int, float, bool, tuple, list, type(None)))}
    with (directory / 'checkpoint.pkl').open('wb') as stream:
        pickle.dump(metadata, stream)
    flat = mask.reshape(-1)
    with (directory / 'mask_runs.bin').open('wb') as stream:
        for start in range(0, flat.size, BLOCK_PIXELS):
            block = flat[start:start + BLOCK_PIXELS]
            boundaries = np.r_[0, np.flatnonzero(block[1:] != block[:-1]) + 1].astype(np.uint32)
            for array in (np.asarray([block.size], dtype=np.uint32), boundaries, block[boundaries]):
                np.save(stream, array, allow_pickle=False)


def restore_checkpoint(directory):
    import numpy as np

    with (directory / 'checkpoint.pkl').open('rb') as stream:
        metadata = pickle.load(stream)
    mask = np.empty(metadata.pop('shape'), dtype=metadata.pop('dtype'))
    flat = mask.reshape(-1)
    offset = 0
    with (directory / 'mask_runs.bin').open('rb') as stream:
        while offset < flat.size:
            size = int(np.load(stream, allow_pickle=False)[0])
            starts = np.load(stream, allow_pickle=False)
            values = np.load(stream, allow_pickle=False)
            counts = np.diff(np.r_[starts.astype(np.int64), size])
            flat[offset:offset + size] = np.repeat(values, counts)
            offset += size
        if offset != flat.size or stream.read(1):
            raise ValueError('Checkpoint mask size does not match its metadata')
    return mask, metadata


def replay(args):
    # Load Torch's CUDA DLLs before optional CuPy imports on Windows.
    import torch
    import numpy as np
    import core_processing
    import visualization
    from config import config

    checkpoint = args.checkpoint.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    # Historical messages contain escaped surrogate code points. Match the
    # application's tolerant file logging on Windows, including Python 3.8.
    logfile = (output / 'replay.log').open('w', encoding='utf-8', errors='backslashreplace')
    logging.basicConfig(stream=logfile, level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s', force=True)
    if args.backend == 'baseline':
        core_processing = load_module('benchmark_baseline_core', checkpoint / 'baseline_core_processing.py')
        visualization = load_module('benchmark_baseline_visualization', checkpoint / 'baseline_visualization.py')
    mask, params = restore_checkpoint(checkpoint)
    for key, value in params.pop('config').items():
        setattr(config, key, value)
    params.update(full_mask=mask, image_handler=None, async_enabled=False,
                  gpu_profiler=None, mask_cleanup=lambda: None, diagnostics={})
    print('Checkpoint restored:', mask.shape, flush=True)
    input_sha256 = digest(mask)
    gc.collect()
    result, finalization = measured(lambda: core_processing._finalize_processed_mask(**params))
    final_sha256 = digest(result[0])
    print('Finalization:', finalization, flush=True)
    with (checkpoint / 'baseline_results.pkl').open('rb') as stream:
        expected_properties = pickle.load(stream)
    baseline = json.loads((checkpoint / 'baseline.json').read_text(encoding='utf-8'))
    properties_equal = (result[1], result[2], result[5]) == expected_properties
    image_name = 'benchmark'
    _, export = measured(lambda: visualization.export_qupath_annotations(
        result[1], result[0], str(output), image_name, precomputed_properties=result[5]))
    export_path = output / (image_name + '_qupath_annotations.geojson')
    if not export_path.is_file():
        raise RuntimeError('QuPath export did not produce a file; inspect replay.log')
    baseline_geojson = args.baseline_geojson
    if baseline_geojson is None:
        baseline_geojson = next((checkpoint / 'baseline_cli').rglob('*_qupath_annotations.geojson'))
    with baseline_geojson.open(encoding='utf-8') as stream:
        expected_geojson = json.load(stream)
    with export_path.open(encoding='utf-8') as stream:
        actual_geojson = json.load(stream)
    report = dict(backend=args.backend, input_sha256=input_sha256, final_sha256=final_sha256,
                  input_matches_baseline=input_sha256 == baseline['input_sha256'],
                  mask_matches_baseline=final_sha256 == baseline['final_sha256'],
                  properties_match_baseline=properties_equal,
                  geojson_matches_baseline=actual_geojson == expected_geojson,
                  finalization=finalization, export=export, shape=mask.shape,
                  mask_bytes=mask.nbytes, labels=len(result[2]),
                  features=len(actual_geojson['features']), geojson_bytes=export_path.stat().st_size,
                  diagnostics=params['diagnostics'], python=sys.version,
                  numpy=np.__version__, torch=torch.__version__)
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    if not all(report[key] for key in ('input_matches_baseline', 'mask_matches_baseline',
                                       'properties_match_baseline', 'geojson_matches_baseline')):
        raise RuntimeError('Output parity failed; inspect report.json')


def capture(args):
    import torch
    import core_processing
    import visualization

    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    for filename in ('core_processing.py', 'visualization.py'):
        source = subprocess.check_output(['git', '-c', 'safe.directory=' + ROOT.as_posix(),
                                           'show', args.baseline_ref + ':code/' + filename], cwd=str(ROOT))
        (directory / ('baseline_' + filename)).write_bytes(source)
    baseline = load_module('benchmark_baseline_core', directory / 'baseline_core_processing.py')
    baseline_visual = load_module('benchmark_baseline_visualization', directory / 'baseline_visualization.py')
    original = baseline._finalize_processed_mask

    def checkpoint_wrapper(*positional, **keywords):
        params = inspect.signature(original).bind(*positional, **keywords)
        params.apply_defaults()
        save_checkpoint(directory, params.arguments, baseline.config)
        input_hash = digest(params.arguments['full_mask'])
        result, metrics = measured(lambda: original(*positional, **keywords))
        with (directory / 'baseline_results.pkl').open('wb') as stream:
            pickle.dump((result[1], result[2], result[5]), stream)
        report = dict(input_sha256=input_hash, final_sha256=digest(result[0]),
                      finalization=metrics, baseline_ref=args.baseline_ref)
        (directory / 'baseline.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        return result

    core_processing._finalize_processed_mask = checkpoint_wrapper
    visualization.export_qupath_annotations = baseline_visual.export_qupath_annotations
    import main
    sys.argv = ['main.py', str(args.slide.resolve()), '--tissue_guidance', '--gpu_id', '0',
                '--profiling', '--output_dir', str(directory / 'baseline_cli')]
    return main.main() or 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    capture_parser = modes.add_parser('capture', help='Run inference once and save pre-finalization inputs')
    capture_parser.add_argument('--slide', type=Path, required=True)
    capture_parser.add_argument('--output', type=Path, required=True)
    capture_parser.add_argument('--baseline-ref', default='HEAD')
    replay_parser = modes.add_parser('replay', help='Time a backend using a locally generated checkpoint')
    replay_parser.add_argument('--checkpoint', type=Path, required=True)
    replay_parser.add_argument('--backend', choices=['baseline', 'current'], required=True)
    replay_parser.add_argument('--output', type=Path, required=True)
    replay_parser.add_argument('--baseline-geojson', type=Path)
    args = parser.parse_args()
    return capture(args) if args.mode == 'capture' else replay(args)


if __name__ == '__main__':
    raise SystemExit(main() or 0)
