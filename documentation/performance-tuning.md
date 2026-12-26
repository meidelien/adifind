Back to [Documentation Index](index.md)

# Performance Tuning

Guide to the main performance-related controls in AdiFind, from GPU usage to memory management for large slides.

---

## Optimization Overview

These are the main levers that change how much work AdiFind does or where that work runs.

| Optimization | Effect | Effort |
|:-------------|:-------|:-------|
| **Tissue guidance** | Skips many empty-background windows before full-resolution inference starts. | `--tissue_guidance` |
| **GPU inference** | Runs the core model on the GPU instead of the CPU. | Enabled by default on supported systems |
| **Batch inference** | Processes more windows in each inference call when VRAM allows it. | Tune `BATCH_INFERENCE_SIZE` |
| **Async I/O** | Reads upcoming windows while the current batch is still being processed. | Enabled by default |
| **GPU preprocessing** | Moves Sobel and inversion preprocessing off the CPU when those filters are enabled. | Enabled by default |
| **GPU label mapping** | Moves large-mask relabeling work off the CPU. | Advanced tuning |
| **Tensor core acceleration** | Uses lower-precision inference on supported accelerator hardware when the stack supports it. | Automatic on supported hardware |

> Tip: Start with `--tissue_guidance` because it reduces unnecessary work on empty slide regions.

---

## GPU Paths

### Overview

AdiFind can use the GPU at several stages:

1. Detectron2 inference for the main model
2. GPU preprocessing for inversion and Sobel filtering
3. CuPy operations for distance transforms and other array-heavy work
4. GPU label mapping for large masks
5. CUDA streams for overlapping GPU tasks

### CuPy

CuPy is required for GPU inversion and Sobel preprocessing, and also accelerates distance transforms and related array operations. GPU inference can still work without it when your PyTorch and Detectron2 stack has a supported GPU backend.

Install **one** wheel matching your CUDA stack. Do not install both distributions
in the same environment ([CuPy installation guide](https://docs.cupy.dev/en/stable/install.html)).
CuPy 14 requires NumPy 2, so use a release below 14 with this project's NumPy 1.x constraint.

```bash
# CUDA 12 (the project's Conda and container default)
python -m pip install "cupy-cuda12x>=12,<14"
# For CUDA 11 instead: python -m pip install "cupy-cuda11x>=11,<14"
```

Without CuPy, these operations fall back to CPU implementations.

### Exact window preprocessing

Inversion and Sobel run together on the GPU with one upload and one download per
window. Output matches the original CPU model preprocessing byte for byte:
independent RGB channels, OpenCV's reflected borders, float64 Sobel magnitude,
and uint8 truncation/wraparound for values above 255. Optional bilateral filtering
still uses CPU OpenCV to preserve exact results.

Every preprocessing worker selects the device specified by `--gpu_id`. GPU work
is serialized across these workers to bound temporary VRAM, while the CuPy pool
reuses allocations between windows. If GPU preprocessing fails, that device uses
the CPU reference for subsequent windows and logs the reason once. Restart after
fixing the GPU environment. The desktop startup probe requires actual GPU
execution and checks pixel equality; it cannot succeed by silently falling back.

The window workers share a model predictor. Each predictor permits one inference
batch at a time and waits for that batch's CUDA stream before accepting the next.
Reading and GPU preprocessing still run ahead on the worker threads. This avoids
30 workers entering the same model concurrently and stalling at 0 completed
windows on the tested Windows/CUDA stack. The predictor also restores its selected
CUDA device in each calling worker.

For an existing environment with conflicting CuPy wheels, remove all CuPy
distributions before installing the correct one. Keep `numpy<2`, as required by
this project's legacy dependencies. For a CUDA 12 pip installation:

```bash
python -m pip uninstall cupy cupy-cuda11x cupy-cuda12x
python -m pip install "numpy<2" "cupy-cuda12x>=12,<14"
```

Run parity tests and a transfer-inclusive benchmark from the repository root:

```bash
python -m pytest code/test_gpu_preprocessing.py code/test_predictor_concurrency.py
python code/benchmark_gpu_preprocessing.py --size 2000 --repeats 10 --slide example_data/K106942.svs
```

CUDA tests skip when no CuPy/CUDA device is available; CPU and fallback tests still
run. The benchmark requires a working GPU, checks exact equality on every call,
and reports warm timings and memory-pool usage without enforcing timing thresholds.

Validation on an RTX 4070 Ti (driver 596.36, CuPy 13.4.1, NumPy 1.26.4,
OpenCV 4.12.0): all 343 preprocessing and smoke tests passed, including CUDA tests.
Eight 2000 x 2000 crops from the two example SVS files matched the CPU output
byte for byte on every warmup and timed call. Ten repeats per crop gave the
following ranges of per-crop median times, including transfers and RGB packing:

| Input | CPU | GPU | Speedup |
|:------|:----|:----|:--------|
| Contiguous random RGB | 128–136 ms | 6.3–6.4 ms | 20–21x |
| RGB views sliced from WSI RGBA crops | 140–172 ms | 19–132 ms | 1.1–7.7x |

CuPy's memory pool remained at 240,002,048 bytes (about 229 MiB) throughout each
run. These are preprocessing measurements, excluding slide reads and inference;
they are not full-slide speedups. Validation used temporary dependency overrides
because the local `adifind` environment had incompatible NumPy/OpenCV versions
and conflicting CuPy distributions. That environment was not modified.

Full CLI validation after bounding predictor concurrency used the existing
`detectron` environment (Python 3.8.17, PyTorch 2.0.1+cu118, CuPy 12.3.0) with
30 window workers and GPU preprocessing enabled. The single K106942 run completed
all 140 selected windows in 14.5 seconds and the entire slide in 28.0 seconds,
detecting 3,072 adipocytes. The two-slide directory command then completed both
slides in 59.0 seconds, detecting 4,362 adipocytes with zero failed slides.
The logs contained no GPU-preprocessing fallback. These timings include the
configured exports; annotated TIFF saving was disabled by the current defaults.
All 222 preprocessing and predictor-concurrency tests passed in `detectron`,
including the 30-worker CUDA regression. The full 346-test regression/smoke suite
passed on the Python 3.9 test stack. On Python 3.8, 33 existing desktop/path smoke
tests fail because they use Python 3.9 features (`list[str]` and
`Path.is_relative_to`); those failures do not affect the validated CLI runs.

### Large-slide label mapping and QuPath export

On the 11.7-gigapixel TCGA-BH-A0EB slide, paired replays reduced finalization from
147.9 to 24.7 seconds (5.98x) and QuPath export from 41.1 to 20.5 seconds (2.01x),
with identical masks, properties, and parsed GeoJSON. See the
[benchmark report](benchmarks/2026-10-05-label-finalization.md) for raw timings,
memory measurements, and comparison limits.

With incremental property collection enabled, large slides now compose union-find
merging, area filtering, and consecutive label numbering before applying one
in-place CPU lookup. Previously these operations scanned the full mask three
times, and the first pass also sorted every chunk with `numpy.unique`. The final
mask, area thresholds, property accumulation, and label order are preserved.

The CPU lookup bounds its NumPy lookup and chunk scratch storage with
`LABEL_MAPPING_WORKING_MB` (64 MiB by default). The full-resolution mask itself
is still required and is not part of this scratch budget. Sparse, very large
label IDs use a sorted-key lookup instead of allocating an array up to that ID.
The byte limit applies even when a slide is very wide; `MASK_CHUNK_SIZE` alone
previously allowed gigabytes of temporary storage per chunk. Small slides and
runs without incremental properties retain their existing property calculation.

The large-slide path reports `LABEL MAPPING PATH: CPU (fused finalization)`.
Sobel/inversion and model inference can still run on the GPU. This path reduces
host-memory traffic and avoids transferring the full label mask to CUDA.

QuPath export prunes segment pairs with disjoint bounding boxes before checking
polygon intersections. It retains the original contour extraction, smoothing,
simplification, coordinates, properties, feature order, and rejection rules.
Features stream into compact JSON through a temporary file, which replaces the
destination after successful completion. Parsed GeoJSON is unchanged; whitespace
and file size differ. Existing warnings about invalid or fragmented contours are
preserved, so this optimization does not repair those geometries.

Use `code/benchmark_label_finalization.py` to save one set of actual detections
and replay both implementations against it. The checkpoint stores the original
mask losslessly using run-length encoding. Use a new output directory for each
command and a disk with room for the checkpoint and exports:

```powershell
python .\code\benchmark_label_finalization.py capture --slide 'D:\TCGA-BH-A0EB-01Z-00-DX1.70D7BBA0-214D-4D1A-933C-7CFCDA5416A3.svs' --output H:\temp\label_comparison --baseline-ref d4a802f
python .\code\benchmark_label_finalization.py replay --checkpoint H:\temp\label_comparison --backend baseline --output H:\temp\label_baseline_1
python .\code\benchmark_label_finalization.py replay --checkpoint H:\temp\label_comparison --backend current --output H:\temp\label_current_1
```

Replay excludes inference, checkpoint I/O, hashing, and equality checks from its
finalization/export timers. It verifies SHA-256 hashes of the entire input and
output masks, exact property dictionaries, and parsed GeoJSON against the saved
baseline. RSS is sampled every 10 ms during each measured stage. Repeat the
replays in reverse order to assess timing variability. Replays need RAM for the
full mask; this is a finalization benchmark, not an end-to-end CLI wall timer.

### GPU Configuration

| Option | Default | Description |
|:-------|:--------|:------------|
| `USE_GPU_INFERENCE` | `True` | Run Detectron2 inference on the GPU |
| `USE_CUPY` | `True` | Enable CuPy-backed distance transforms and array ops |
| `USE_GPU_PREPROCESSING` | `True` | Enable GPU Sobel/inversion preprocessing |
| `ENABLE_GPU_LABEL_MAPPING` | `False` | Enable GPU label remapping for large masks |
| `GPU_MEMORY_LIMIT_GB` | `30` | GPU memory limit with headroom left free |
| `ENABLE_GPU_STREAMS` | `True` | Use CUDA streams for parallel GPU work |
| `GPU_STREAM_COUNT` | `20` | Number of concurrent streams |
| `GPU_CLEANUP_INTERVAL` | `50` | Flush GPU memory every N windows |
| `GPU_CLEANUP_AGGRESSIVE` | `False` | Force more aggressive cleanup |

### Disable GPU Paths

```bash
# Full CPU mode
adifind slide.svs --tissue_guidance --disable_gpu_accel

# Keep GPU inference, disable CuPy, GPU preprocessing, and GPU label mapping
adifind slide.svs --tissue_guidance --disable_gpu_ops

# Keep inference and CuPy, disable only GPU preprocessing
adifind slide.svs --tissue_guidance --disable_gpu_preprocessing
```

---

## Batch Inference Tuning

`BATCH_INFERENCE_SIZE` controls how many windows are grouped into each GPU inference call.

| GPU VRAM | Recommended batch size |
|:---------|:-----------------------|
| 8 GB | 1-2 |
| 16 GB | 2-4 |
| 24 GB | 4-8 |
| 48+ GB | 8-16 |

```bash
adifind slide.svs --tissue_guidance --batch_size 8
```

Larger batches can improve utilization, but they also increase VRAM pressure. If you hit CUDA out-of-memory errors, reduce the batch size.

---

## Async I/O

Async I/O prefetches slide windows while the current batch is still being processed.

| Option | Default | Description |
|:-------|:--------|:------------|
| `ENABLE_ASYNC_IO` | `True` | Enable async prefetching |
| `ASYNC_CACHE_SIZE_MB` | `256` | Prefetch cache size |
| `ASYNC_MAX_WORKERS` | `4` | I/O worker threads |
| `ASYNC_PREFETCH_SIZE` | `12` | Windows to prefetch ahead |

For fast local storage, increase `ASYNC_PREFETCH_SIZE`. For slower or network-backed storage, tune worker count more conservatively.

---

## Memory Management

### Standard Mode

For systems with 64 GB RAM or more, default settings are usually sufficient:

| Option | Default | Description |
|:-------|:--------|:------------|
| `MAX_IO_WORKERS` | `25` | I/O thread pool size |
| `CHUNK_WORKERS` | `12` | Mask-processing threads |
| `MASK_CHUNK_SIZE` | `2048` | Mask chunk size in rows |
| `MAX_FULL_MASK_PIXELS` | `500000000` | Full-mask pixel limit before chunked handling |

### Low-Memory Mode

For tighter RAM budgets or very large slides:

```bash
adifind slide.svs --tissue_guidance --low_memory
```

This reduces worker counts, batch size, cache size, and some output scales so the run stays within a smaller memory budget.

### Disk-Backed Masks

For slides that exceed comfortable in-memory mask sizes:

```bash
adifind slide.svs --tissue_guidance --low_memory --memmap_mask
```

This stores the full-slide mask on disk via `numpy.memmap` instead of keeping it fully in RAM.

### Auto-Detection

AdiFind can inspect system RAM and enable low-memory mode automatically when available memory is below `LOW_MEMORY_THRESHOLD_GB`.

---

## I/O Optimization

| Option | Default | Description |
|:-------|:--------|:------------|
| `MAX_IO_WORKERS` | `25` | Thread pool for slide I/O |
| `PARALLEL_CHUNK_PROCESSING` | `True` | Parallelize mask processing |
| `INPLACE_LABEL_REMAPPING` | `True` | Remap labels in place to reduce memory pressure |
| `INCREMENTAL_PROPERTY_COLLECTION` | `True` | Collect properties incrementally |

### Storage Recommendations

| Storage | I/O workers | Notes |
|:--------|:------------|:------|
| NVMe SSD | 25-50 | Good fit for default settings |
| SATA SSD | 15-25 | Tune down if I/O becomes the bottleneck |
| HDD | 5-10 | More limited random-read performance |
| Network storage | 5-15 | Copying to local storage often helps |

---

## Performance Optimizer

AdiFind includes an automatic performance optimizer in `code/optimizations/performance_optimizer.py` that inspects the hardware and adjusts relevant settings:

- GPU detection
- tensor core detection
- memory-aware buffer sizing
- CUDA stream tuning

The optimizer runs automatically at startup.

---

## Benchmarking

### Profiling

```bash
adifind slide.svs --tissue_guidance --profiling
```

Adds detailed per-stage timing to the log output.

### Image-Saving Benchmark

```bash
adifind slide.svs --tissue_guidance --benchmark_saving
```

Compares the available save modes and reports timing and file-size differences.

### GPU Memory Profiling

```python
config.ENABLE_GPU_MEMORY_PROFILING = True
```

Logs GPU memory usage at each processing stage.

---

## Optimization Modules

AdiFind includes specialized optimization modules in `code/optimizations/`:

| Module | Purpose | Effect |
|:-------|:--------|:-------|
| `async_io.py` | Asynchronous window prefetching | Reads upcoming windows while compute is busy |
| `async_integration.py` | Drop-in async I/O wrapper | Applies the same prefetching approach to more call sites |
| `batch_inference.py` | Batched GPU inference | Groups more windows into each inference call |
| `gpu_acceleration.py` | GPU morphology, preprocessing, statistics | Moves array-heavy operations to the GPU when available |
| `gpu_label_mapping.py` | Chunked GPU label remapping | Offloads large-mask relabeling work from the CPU |
| `tensor_core_acceleration.py` | FP16 inference on tensor cores | Uses tensor cores on supported GPUs |
| `memory_streaming.py` | HDF5-backed streaming for gigapixel images | Keeps very large workloads within memory limits |
| `tissue_cache.py` | MD5-based tissue result caching | Avoids repeating tissue-detection work on reruns |
| `performance_optimizer.py` | Auto-tuning coordinator | Chooses settings based on detected hardware |

---

## Quick Tuning Checklist

1. Start with `--tissue_guidance` so empty background regions are skipped early.
2. Install CuPy if you use tumor-distance workflows and want GPU-backed array operations.
3. Match batch size to VRAM with `--batch_size`.
4. Use `--save_mode fast` when output image quality is less important than write time.
5. Use `--low_memory --memmap_mask` for constrained systems or very large slides.
6. Keep slides on fast local storage when possible.
7. Use SLURM arrays for large HPC batches when one-slide-per-job is practical.

---

## See Also

- [Features and Workflows](features.md#tissue-guidance) - Tissue guidance and related workflow effects
- [Configuration](configuration.md) - Tunable options and defaults
- [Architecture](architecture.md) - How the optimization paths fit into the pipeline
- [Deployment](deployment.md#hpc-deployment) - Cluster-specific runtime guidance

---

Back to [Documentation Index](index.md)
