"""Paired preprocessing and full-CLI benchmarks on the example WSI slides.

Run with the application's Python environment:
python code/benchmark_cpu_gpu_comparison.py --output H:/temp/adifind_comparison
Only preprocessing changes; model inference remains on CUDA for both backends.
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def micro_benchmark(slides, repeats, output):
    # Match main.py's import order: PyTorch loads the CUDA runtime DLLs used by
    # this Conda environment before CuPy initializes on Windows.
    import torch
    import cv2
    import cupy as cp
    import numpy as np
    from config import config
    from image_processing import (ImageHandler, calculate_optimal_window_params,
                                  generate_sliding_windows, get_mpp,
                                  is_window_predominantly_black)
    from optimizations.gpu_acceleration import cpu_window_preprocessing, gpu_window_preprocessing
    from tissue_guided_processing import apply_tissue_guidance

    torch.cuda.set_device(0)
    config.ENABLE_TISSUE_GUIDANCE = True
    config.USE_GPU_INFERENCE = True
    config.GPU_ID = 0
    report = dict(
        python=sys.version, numpy=np.__version__, opencv=cv2.__version__,
        opencv_threads=cv2.getNumThreads(), torch=torch.__version__, cupy=cp.__version__,
        gpu=torch.cuda.get_device_name(0), cpu=platform.processor(),
        inversion=True, sobel=True, bilateral=False, slides={},
    )
    for slide_path in slides:
        guidance_dir = output / 'guidance' / slide_path.stem
        guidance_dir.mkdir(parents=True, exist_ok=True)
        handler = ImageHandler(str(slide_path))
        try:
            size, stride = calculate_optimal_window_params(get_mpp(str(slide_path)),
                                                          [2048, 2048], [1024, 1024])
            coords = list(generate_sliding_windows(handler.width, handler.height, size, stride))
            coords, _ = apply_tissue_guidance(handler, coords, size, str(guidance_dir))
            windows, kept_coords = [], []
            for x, y in coords:
                window = handler.read_region((x, y), 0, size).convert('RGB')
                if not is_window_predominantly_black(window):
                    windows.append(np.array(window)[:, :, :3])
                    kept_coords.append((x, y))
        finally:
            handler.close()
        if not windows:
            raise RuntimeError(f'No usable windows: {slide_path}')
        functions = dict(cpu=cpu_window_preprocessing,
                         gpu=lambda image: gpu_window_preprocessing(image, device_id=0,
                                                                     require_gpu=True))
        # Warm both implementations and CUDA compilation/allocations equally.
        for _ in range(3):
            for function in functions.values():
                function(windows[0])
        seconds = dict(cpu=[], gpu=[])
        hashes = hashlib.sha256()
        for window in windows:
            hashes.update(window.tobytes())
        for repeat in range(repeats):
            totals = dict(cpu=0.0, gpu=0.0)
            for index, window in enumerate(windows):
                results = {}
                order = ('cpu', 'gpu') if (repeat + index) % 2 == 0 else ('gpu', 'cpu')
                for backend in order:
                    start = time.perf_counter()
                    results[backend] = functions[backend](window)
                    totals[backend] += time.perf_counter() - start
                # Transfers finish before the helper returns; validation is untimed.
                if not np.array_equal(results['cpu'], results['gpu']):
                    raise AssertionError(f'Pixel mismatch: {slide_path.name}, window {index}')
            for backend in seconds:
                seconds[backend].append(totals[backend])
            print(f'MICRO {slide_path.name} repeat={repeat + 1} {totals}', flush=True)
        median = {key: statistics.median(value) for key, value in seconds.items()}
        report['slides'][slide_path.name] = dict(
            window_size=list(size), stride=list(stride), selected_windows=len(coords),
            processed_windows=len(windows), coordinates=kept_coords,
            input_sha256=hashes.hexdigest(), contiguous_rgb=all(w.flags.c_contiguous for w in windows),
            exact=True, repeats=repeats, total_seconds=seconds,
            median_ms_per_window={key: value * 1000 / len(windows) for key, value in median.items()},
            speedup=median['cpu'] / median['gpu'],
        )
        save_json(output / 'micro.json', report)
    return report


def full_cli_run(backend, index, slides, output):
    run_root = output / f'{index:02d}_{backend}'
    run_root.mkdir()
    command = [sys.executable, '-B', str(ROOT / 'code' / 'main.py'),
               str(slides[0].parent), '--tissue_guidance', '--gpu_id', '0',
               '--profiling', '--output_dir', str(run_root)]
    if backend == 'cpu':
        command.append('--disable_gpu_preprocessing')
    start = time.perf_counter()
    with (run_root / 'console.log').open('w', encoding='utf-8') as log:
        subprocess.run(command, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=600)
    wall = time.perf_counter() - start
    logs = list(run_root.glob('run_*/adifind.log'))
    if len(logs) != 1:
        raise RuntimeError(f'Expected exactly one batch log in {run_root}')
    text = logs[0].read_text(encoding='utf-8')
    if 'GPU window preprocessing unavailable' in text or ' - ERROR - ' in text:
        raise RuntimeError(f'GPU fallback or processing error; inspect {logs[0]}')
    expected_state = 'gpu_preprocessing=on' if backend == 'gpu' else 'gpu_preprocessing=off'
    if expected_state not in text or 'inference=on' not in text:
        raise RuntimeError(f'Incorrect GPU settings in {logs[0]}')
    phases = {}
    current = None
    for line in text.splitlines():
        match = re.search(r'SLIDE CONFIG image=(.*?) dims=.* selected_windows=(\d+)', line)
        if match:
            current = match.group(1)
            phases[current] = dict(selected_windows=int(match.group(2)))
        match = re.search(r'PHASE TIMING \[(window_execution|finalization|export|total_slide)\] ([\d.]+)s', line)
        if match and current:
            phases[current][match.group(1)] = float(match.group(2))
    for slide in slides:
        if 'total_slide' not in phases.get(slide.stem, {}):
            raise RuntimeError(f'Incomplete slide run: {slide.name}')
    state_path = next(run_root.glob('run_*/batch_summary/*_state.json'))
    state = json.loads(state_path.read_text(encoding='utf-8'))
    if state['successful_images'] != len(slides) or state['failed_images'] != 0:
        raise RuntimeError(f'Incomplete batch: {state_path}')
    counts = {path.name: json.loads(path.read_text(encoding='utf-8'))['total_adipocytes']
              for path in run_root.glob('run_*/**/*_summary_stats.json')}
    return dict(backend=backend, command=command, wall_seconds=wall, phases=phases,
                total_adipocytes=state['total_adipocytes'], counts=counts,
                batch_processing_seconds=state['total_processing_time'], log=str(logs[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--micro-only', action='store_true')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    slides = sorted((ROOT / 'example_data').glob('*.svs'))
    if not slides:
        parser.error('No example SVS slides found')
    if args.micro_only:
        micro_benchmark(slides, args.repeats, output)
        return
    # Microbenchmark exits before full CLI measurements, releasing CUDA memory.
    subprocess.run([sys.executable, '-B', __file__, '--micro-only', '--repeats',
                    str(args.repeats), '--output', str(output)], check=True, timeout=600)
    report = dict(micro=json.loads((output / 'micro.json').read_text(encoding='utf-8')),
                  full_runs=[])
    for repeat in range(args.repeats):
        order = ('cpu', 'gpu') if repeat % 2 == 0 else ('gpu', 'cpu')
        for backend in order:
            print(f'FULL start repeat={repeat + 1} backend={backend}', flush=True)
            result = full_cli_run(backend, len(report['full_runs']) + 1, slides, output)
            report['full_runs'].append(result)
            save_json(output / 'comparison.json', report)
            print(f"FULL done backend={backend} wall={result['wall_seconds']:.3f}s "
                  f"adipocytes={result['total_adipocytes']} phases={result['phases']}", flush=True)
    print(f'Results: {output / "comparison.json"}', flush=True)


if __name__ == '__main__':
    main()
