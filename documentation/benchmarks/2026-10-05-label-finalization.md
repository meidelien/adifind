# Large-slide label finalization and QuPath export

The optimized large-slide path composes union-find merging, area filtering, and
consecutive IDs into one in-place lookup. It removes the previous per-chunk
`numpy.unique` calls and two additional full-mask passes. A byte budget replaces
row count as the bound on lookup/chunk scratch memory. QuPath export prunes
disjoint segment pairs during validation and streams compact JSON features.

## Input and comparison

- Slide: `TCGA-BH-A0EB-01Z-00-DX1.70D7BBA0-214D-4D1A-933C-7CFCDA5416A3.svs`.
- Mask: 136,935 x 85,556 pixels, uint32; 11,715,610,860 pixels / 43.64 GiB.
- One inference run selected 3,312 windows and assigned 18,972 initial labels.
  Its finalization produced 18,331 adipocytes and 18,407 polygon features.
- The original functions were saved from commit `d4a802f` before editing. The
  pre-finalization mask and property/union-find metadata were saved once and
  restored for each backend in a fresh process. Lossless run-length encoding
  reduced the saved mask to 98,168,144 bytes; the restored array is full-size.
- AMD Ryzen 9 7950X, 127.1 GiB usable system RAM, NVIDIA RTX 4070 Ti; Windows,
  Python 3.8.17, NumPy 1.24.4, PyTorch 2.0.1+cu118, OpenCV 4.8.1.
- Both label-mapping implementations run on CPU. GPU Sobel/inversion and GPU
  model inference were used to generate the shared detections.
- Stage timers exclude inference, checkpoint restoration, hashing, and equality
  checks. Finalization includes label merging, area filtering, numbering,
  properties, the mapping lock, and normal cleanup. Export includes contour
  extraction, smoothing, simplification, validation, and disk writing.

## Timings and memory

Two fresh-process replays per backend, in order optimized, baseline, baseline,
optimized. Values below are the median of the two observations. These are
measurements on this workstation, not a guarantee for other slides or hardware.

| Stage | Original | Optimized | Speedup |
|:--|--:|--:|--:|
| Label finalization (merge, area filter, renumber, properties) | 147.89 s | 24.75 s | 5.98x |
| QuPath GeoJSON export | 41.15 s | 20.47 s | 2.01x |

| Observation | Original | Optimized |
|:--|--:|--:|
| Finalization repeat 1 | 148.41 s | 25.06 s |
| Finalization repeat 2 | 147.36 s | 24.43 s |
| Export repeat 1 | 40.67 s | 20.90 s |
| Export repeat 2 | 41.63 s | 20.05 s |
| Finalization sampled RSS growth | 1,606.3 MiB | 42.2 MiB |
| Export sampled RSS growth | 145.5 MiB | 16.0 MiB |
| GeoJSON file size | 67,107,725 bytes | 18,650,685 bytes |

Finalization working-memory growth fell by about 97%; the complete mask still
uses 43.64 GiB. GeoJSON is 72% smaller because whitespace is omitted. Both exports
were written to the same `H:\temp` volume. The benchmark's file logger needed a
Windows Unicode correction between the first and second pairs; the second pair
confirmed the same speed and exact outputs with working file logs.

The original user log recorded 103 s for applying merged labels, followed by
about 25 s each for filtering and renumbering: 154.39 s total finalization.
The new path performs all three transformations together, so comparing its
single pass to the entire old finalization is the like-for-like comparison.

All four replays matched. [Raw measurements](2026-10-05-label-finalization.json)
include stage RSS samples summarized as start/peak values, hashes, versions,
counts, and diagnostics. Stage totals should not be presented as full-CLI
speedups: inference and slide reading remain substantial costs.

## Output fidelity

Every replay verifies the entire input and output masks by SHA-256, compares the
complete area/ID/property dictionaries, and compares parsed GeoJSON including
all coordinates, feature order, multipart IDs, and measurements.

Input mask SHA-256:
`c0cb8ca9ff0fa66a26e9f5355ec9dc1fb68b58b38b384e746c801c773d795234`

Final mask SHA-256:
`c7f7c19f3fa3c256432766108698431aecb83e75c6889fd204cc9167cb00af77`

The earlier user run detected 18,333 adipocytes, while this independent inference
run detected 18,331. Full-pipeline inference determinism is not claimed. The
optimization comparison uses exactly the same saved detections in both modes.
Warnings about invalid and fragmented contours remain; changing geometry was
outside this optimization.

## Reproduce

See [the benchmark driver](../../code/benchmark_label_finalization.py) and
[the performance guide](../performance-tuning.md#large-slide-label-mapping-and-qupath-export).
Pin `--baseline-ref d4a802f` to reproduce the original implementation. Use new
output directories for each run. Locally generated checkpoints contain trusted
pickle metadata and are intended for replay on the same application stack.

The measurements here concern a resident 43.64 GiB mask. That full-resolution
mask remains allocated. The 64 MiB limit covers NumPy lookup/chunk scratch space,
not total process RAM, Python property dictionaries, or allocator overhead. RSS
peaks are sampled every 10 ms, so they are empirical peaks rather than exact
allocation bounds. Disk-backed masks are covered by regression tests but were
not used for these timings.
