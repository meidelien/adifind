# CPU versus GPU Sobel and inversion: paired benchmark

Measured on 2026-09-28 using the existing `detectron` environment. GPU
preprocessing was 2.98x faster for K106942 windows and 4.95x faster for TCGA
windows. The complete two-slide command used 14.3% less time (1.17x speedup).

## Controlled comparison

- AMD Ryzen 9 7950X (16 cores / 32 logical processors), NVIDIA RTX 4070 Ti.
- Python 3.8.17, NumPy 1.24.4, OpenCV 4.8.1, PyTorch 2.0.1+cu118, CuPy 12.3.0.
- Same code, model weights, input slides, tissue guidance, thresholds, exports,
  30 window workers, and serialized shared predictor in both modes.
- Model inference remains on GPU in both modes. CPU mode changes only
  `--disable_gpu_preprocessing`; GPU mode uses the default preprocessing path.
- Inversion and Sobel enabled; bilateral filtering disabled.
- Three measured repeats per backend. Full-run order: CPU, GPU, GPU, CPU, CPU, GPU.
  All six commands completed both slides successfully, with no preprocessing fallback.
- Values below use the median of three repeats; speedup is CPU time / GPU time.

## Preprocessing alone

The same 320 actual tissue-guided windows were read once and converted to
contiguous RGB exactly as in the application. CPU/GPU order alternated for each
paired window and repeat. Each implementation received identical input bytes.
All 960 paired comparisons matched byte for byte using `np.array_equal`.
Warmup, WSI reads, RGB conversion, and equality checks are outside the timer.
GPU times include upload, computation, and synchronous download. Timings cover
the combined inversion-plus-Sobel operation, one window at a time.

| Slide | Window size | Windows | CPU per window | GPU per window | Speedup |
|:------|:------------|--------:|---------------:|---------------:|--------:|
| K106942 | 1100 x 1100 | 140 | 43.61 ms | 14.66 ms | 2.98x |
| TCGA-AC-A23C | 2000 x 2000 | 180 | 138.42 ms | 27.97 ms | 4.95x |

Per-window values are the median repeat's accumulated processing time divided
by its window count. Raw totals for processing every window sequentially:

| Slide | Backend | Repeat 1 | Repeat 2 | Repeat 3 |
|:------|:--------|---------:|---------:|---------:|
| K106942 | CPU | 6.106 s | 5.886 s | 6.230 s |
| K106942 | GPU | 1.942 s | 3.071 s | 2.052 s |
| TCGA-AC-A23C | CPU | 24.915 s | 25.022 s | 24.764 s |
| TCGA-AC-A23C | GPU | 4.866 s | 6.097 s | 5.035 s |

## Full application

Fresh CLI processes used the same directory command for both examples. The
microbenchmark had already read the slides, so these runs used warm OS file
caches. Each run includes model setup and the configured exports. Annotated
TIFF saving is disabled by the current configuration. Banner animation was
disabled in both modes. The wall timer includes process startup and shutdown.

| Measurement | CPU preprocessing | GPU preprocessing | Speedup | Time reduction |
|:------------|------------------:|------------------:|--------:|---------------:|
| K106942 window execution | 14.833 s | 13.320 s | 1.11x | 10.2% |
| TCGA window execution | 26.915 s | 20.097 s | 1.34x | 25.3% |
| K106942 total slide processing | 29.276 s | 27.265 s | 1.07x | 6.9% |
| TCGA total slide processing | 39.594 s | 32.480 s | 1.22x | 18.0% |
| Complete two-slide command | 74.019 s | 63.435 s | 1.17x | 14.3% |

Window execution includes reading, preprocessing, inference, and result merging.
CPU workers can preprocess concurrently in these full runs; the isolated table
measures sequential window latency. Those concurrency differences and the other
processing stages explain why the preprocessing speedup does not translate
directly into an equally large full-command speedup.

| Backend | Wall repeat 1 | Wall repeat 2 | Wall repeat 3 | Median |
|:--------|--------------:|--------------:|--------------:|-------:|
| CPU preprocessing | 71.030 s | 74.019 s | 74.488 s | 74.019 s |
| GPU preprocessing | 62.640 s | 63.435 s | 64.874 s | 63.435 s |

Final counts were 3,072 for K106942 in every run. TCGA counts were 1,290, 1,289,
1,290 for each backend in its respective repeat order. Therefore the full
application did show one-cell variation between repeats in both modes. Exact
preprocessing image equality is verified; full-output determinism is not claimed,
and the cause of the count variation was not investigated in this benchmark.
Three repeats on this workstation establish the measured comparison, not a
guarantee of the same timings on other data or hardware.

## Reproduce and inspect

[Benchmark script](../../code/benchmark_cpu_gpu_comparison.py) and
[raw measurements](2026-09-28-cpu-gpu-preprocessing.json) are included. The raw
JSON records input hashes, all window coordinates, versions, commands, counts,
per-run phase times, and paths to the retained logs and outputs under
`H:\temp\adifind_cpu_gpu_comparison_20260928`.

Use a new output directory for each benchmark:

```powershell
$env:ADIFIND_NO_BANNER = '1'
$env:ADIFIND_NO_ANIM = '1'
python .\code\benchmark_cpu_gpu_comparison.py --repeats 3 --output .\benchmark_results\comparison_01
```

The equivalent individual runs differ only in preprocessing:

```powershell
python .\code\main.py .\example_data --tissue_guidance --gpu_id 0 --profiling --disable_gpu_preprocessing --output_dir .\benchmark_results\cpu
python .\code\main.py .\example_data --tissue_guidance --gpu_id 0 --profiling --output_dir .\benchmark_results\gpu
```
