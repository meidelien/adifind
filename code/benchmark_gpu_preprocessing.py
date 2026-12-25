"""Benchmark exact WSI preprocessing, including host/device transfers.

Run: python code/benchmark_gpu_preprocessing.py --size 2000 --repeats 10
Add --slide path/to/slide.svs to validate actual WSI crops as well.
"""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from optimizations.gpu_acceleration import cpu_window_preprocessing, gpu_window_preprocessing


def benchmark(image, device_id, repeats):
    import cupy as cp

    options = dict(device_id=device_id, require_gpu=True)
    expected = cpu_window_preprocessing(image)
    # Warm up JIT compilation, allocations, and transfer buffers.
    for _ in range(3):
        np.testing.assert_array_equal(gpu_window_preprocessing(image, **options), expected)

    cpu_seconds, gpu_seconds, pool_bytes = [], [], []
    for _ in range(repeats):
        start = perf_counter()
        cpu_result = cpu_window_preprocessing(image)
        cpu_seconds.append(perf_counter() - start)
        start = perf_counter()
        gpu_result = gpu_window_preprocessing(image, **options)
        # The helper downloads synchronously, so this includes all GPU work.
        gpu_seconds.append(perf_counter() - start)
        np.testing.assert_array_equal(gpu_result, cpu_result)
        with cp.cuda.Device(device_id):
            pool_bytes.append(cp.get_default_memory_pool().total_bytes())

    return dict(
        shape=list(image.shape), exact=True, repeats=repeats,
        cpu_median_ms=float(np.median(cpu_seconds) * 1000),
        gpu_median_ms=float(np.median(gpu_seconds) * 1000),
        speedup=float(np.median(cpu_seconds) / np.median(gpu_seconds)),
        pool_bytes_after_each_call=pool_bytes,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size', type=int, default=2000)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--slide', type=Path)
    args = parser.parse_args()
    if args.size < 1 or args.repeats < 1:
        parser.error('--size and --repeats must be positive')

    image = np.random.default_rng(42).integers(0, 256, (args.size, args.size, 3), dtype=np.uint8)
    report = {'random': benchmark(image, args.gpu_id, args.repeats)}
    if args.slide:
        openslide_path = os.environ.get('OPENSLIDE_PATH', r'C:\OpenSlide\bin')
        if hasattr(os, 'add_dll_directory') and os.path.isdir(openslide_path):
            with os.add_dll_directory(openslide_path):
                import openslide
        else:
            import openslide

        with openslide.OpenSlide(str(args.slide)) as slide:
            width, height = slide.dimensions
            # Check multiple locations, including a crop padded past the slide.
            for index, (x, y) in enumerate([
                (0, 0), (width // 3, height // 3), (width // 2, height // 2),
                (max(0, width - args.size // 2), max(0, height - args.size // 2)),
            ]):
                image = np.array(slide.read_region((x, y), 0, (args.size, args.size)))[:, :, :3]
                report[f'wsi_crop_{index}'] = benchmark(image, args.gpu_id, args.repeats)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
