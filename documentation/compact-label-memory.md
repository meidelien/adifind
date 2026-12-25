# Compact label memory

This branch starts from pre-release `1371dc53bc4c10845baefffd9f9a9204d84aa24a`.
It changes label storage and annotation memory allocation. Model checkpoints,
MPP, tile coordinates, confidence/NMS/merge thresholds, area rounding, primary
worker scheduling and sequential recovery remain unchanged.

## Storage and access

`CompactLabels` stores occupied 512x512 tiles as lossless zlib-compressed uint32
payloads in disposable SQLite scratch. An LRU bounds decoded tiles to
`LABEL_CACHE_MB` (64 MiB by default); SQLite has an additional 8 MiB page-cache
budget. Background-only tiles have no stored payload. SQLite reuses its disk
pages across updates. Scratch growth remains data-dependent.

Slices are bounded NumPy copies. The stitching transaction still reads the
entire window to calculate the original overlap/union ratio, then writes only
the changed cell's bounding box. Implicit whole-raster NumPy conversion is
rejected. Compact scratch I/O failures propagate and release owned scratch.

The finalizer visits occupied tiles, accumulates integer row-run areas and
coordinate sums, and remaps labels in a second pass. Splitting runs at tile
boundaries preserves these integer quantities and exclusive bounding boxes.
The existing coordinate-sum overflow guard remains in force. ROI filtering
uses bounded tile remapping. CSV, distances and QuPath continue to use the
canonical final-raster cell properties and bounded cell crops.

Annotation sampling obtains OpenCV INTER_NEAREST's exact source indices from
one-dimensional coordinate arrays, then gathers only the output pixels. It
preserves uint32 labels and avoids the former full-slide int32/float32 copy.

Large level-zero tumour masks use an exact lazy nearest-neighbour projection.
It keeps the small source labels and one-dimensional source-coordinate maps,
instead of allocating a full-slide uint16 array (21.8 GiB on the TCGA input).
The renderer composes both original resize index maps, retaining the former
thumbnail-to-level-zero-to-output sampling, including rounding. The canonical
tumour analysis grid used for distances remains unchanged. Small level-zero
projections retain their existing dense representation.

## Configuration and limits

- `--label_storage auto` selects compact storage above 500,000,000 pixels for
  final-raster tile-edge policies when detected total RAM is below 128 GiB or RAM
  detection is unavailable. Smaller slides and systems with at least 128 GiB of
  RAM use the existing dense or low-memory choice.
- `--label_storage compact` forces compact labels on a final-raster policy.
- `--label_storage memory` explicitly retains the dense mask.
- `--label_storage memmap` and the existing `--memmap_mask` explicitly select
  the existing memmap implementation.
- `--label_cache_mb` sets the decoded-tile budget; the minimum is 1 MiB.
- Explicit compact storage rejects the historical `legacy` tile-edge policy;
  `auto` preserves its existing dense/memmap implementation.
- Model, inference, tumour/tissue and output-image allocations are separate
  from the label cache. The annotated-image pixel cap still applies.
- The currently validated application path is the normal CLI all-window and
  selected-window pipeline. Direct calls to historical helper functions that
  expect a full NumPy mask must use the dense/memmap backend.
- No new parallel-inference or parallel-recovery implementation is included.

## Validation

Differential tests compare dense and compact final pixels, areas, centroids,
bounding boxes and IDs, including merged roots, filtering, cache eviction,
overlapping writes, uint32 IDs and empty masks. Sampling is compared against
OpenCV for downsampling, upsampling and unchanged dimensions. Scratch failure
tests verify fatal propagation and removal for both primary executors.

The complete test suite passed: **910 tests**, including the new storage,
sampling, failure-cleanup and CLI-provenance checks. The existing developer
environment reports its pre-existing duplicate-CuPy-package warning.

K106942 was run through GPU inference/preprocessing at 2000x2000 windows and
1700 stride with four source workers, tissue guidance and legacy-consensus
tumour segmentation. A validation observer sent the **same actual predictions**
from 54 primary and 11 recovery windows through both compact and dense storage.
All 180,729,166 final label pixels, measurements for all **2,507 cells**, and
nearest-neighbour annotation samples matched exactly. CSV and QuPath export
completed through the normal compact pipeline. The observer adds a dense mask
and duplicate work, so that validation run is not a performance benchmark.

A final K106942 run also forced lazy tumour projection on this smaller slide.
Its real tumour labels matched the original dense level-zero projection at
every pixel and at multiple annotation sizes, retaining both resize steps.
The adipocyte pixel/measurement comparisons and normal exports passed again.

The initial TCGA diagnostic run exposed the additional dense uint16 tumour
projection and was stopped at a 24.91 GiB process-RAM peak. It is retained as
an aborted diagnostic, not a successful timing result.

## Real large-slide benchmark, 2026-12-04

Tested code: `8bec122` (on top of `8e4506c`), baseline `1371dc5`. The input was
the same user-supplied TCGA-BH-A0EB SVS as the preceding Rust comparison:
136,935x85,556 pixels at 0.2485 MPP. Checkpoint and slide hashes were verified.
Hardware was a Ryzen 9 7950X, 127.14 GiB detected physical RAM and RTX 4070 Ti
with 12,282 MiB device memory. NVIDIA driver: 610.88.

Both Python versions used GPU inference and GPU preprocessing, four primary
workers, batch one, sequential recovery, 2000x2000 windows, 1700 stride, tissue
guidance and legacy-consensus tumour analysis. There were 3,312 primary and
348 recovery windows. Both exported measurements, QuPath with embedded
measurements/metadata, and a 5,060x3,161 uncompressed RGB TIFF. Neither exported
a full-resolution raw label TIFF. Fresh processes used warm filesystem/kernel
caches; background applications remained running.

| Measurement | Original, fresh control (1 run) | Compact (median of 3 runs) |
|---|---:|---:|
| Complete process lifetime | 540.32 s | 694.12 s |
| Peak process working set | 104.08 GiB | 3.10 GiB |
| Primary window processing | 292.87 s | 392.35 s |
| Sequential recovery | 109.02 s | 121.12 s |
| Finalization | 57.63 s | 75.06 s |
| Export stage | 19.86 s | 36.82 s |
| Annotated-image stage | 19.12 s | 13.85 s |
| Sampled whole-device GPU peak | 11,767 MiB | 11,762 MiB |
| Final cells | 18,327 | 18,327 |

Compact complete-process times were **694.12, 694.69 and 691.25 seconds**.
Against the fresh control, this reduced peak process RAM by **97.03%** and
increased runtime by **28.47%**. It is a bounded-memory trade-off, not an
inference-speed optimization. GPU memory was essentially unchanged. The three
earlier original-Python runs had a 597.98-second median and 95.78 GiB median
peak working set; they are retained separately, rather than combined with the
faster fresh control. Phase medians are not additive.

The decoded label cache peaked at exactly 64 MiB, with approximately 133.45 MiB
of compact SQLite scratch. Scratch was removed after every completed run.
Other model, temporary and output allocations explain the remaining process
RAM; filesystem caches are outside the process working-set counter.

Every run had 18,327 CSV rows and spatially matched cells. Compared with the
fresh original control, **18,323 of 18,327 cells had identical pixel areas**.
The other four differed by at most 72 pixels, with a maximum centroid shift
of 0.151621 pixels (0.037678 microns); similar ownership differences occur
between independent original completion-order runs. Nearest-tumour distances
matched exactly. The full 16MP RGB annotation was pixel-identical to the
original reference. All three compact repeats had identical per-cell areas,
centroids and nearest-tumour distances. Each QuPath export retained 18,327
cell features, 18,390 polygon parts, embedded measurements and tumour metadata.

The large-slide full-resolution label masks were **not** compared pixelwise.
Exact dense-versus-compact label-pixel validation applies to the coupled
K106942 run described above. No general model or clinical equivalence is
claimed from the count or RGB agreement.

The [committed benchmark summary](benchmarks/2026-12-04-compact-label-memory.json)
records input/checkpoint hashes, per-run times, configuration, memory and
validation limits. Full local commands, process samples, outputs and the HTML
report are retained under `E:/adifind-python-memory-20261204/bench-final/`.
Synthetic tests alone establish no model or WSI equivalence; the exact real
pixel comparison above applies specifically to K106942 and its recorded run.
