# Adipocyte recovery at internal tile seams

Adipocyte analysis defaults to `--tile_edge_policy recover_internal`. This applies
to generic batched processing and tissue/ROI-selected threaded processing.

## Why cells were cut

An adipocyte wider than the overlap can be incomplete in both neighboring
inference windows. The historical algorithm retained some such partial views.
It also overwrote existing cell pixels even when mask IoU was too low to merge
the labels. Concurrent read/merge/write operations were not atomic across
overlapping workers. Straight cell cuts at an input tile boundary can therefore
affect the scientific label raster and measured area, not just the RGB overlay.

## Corrected contract

1. Before box NMS, exclude a whole detection if its box lies within one original
   level-zero pixel of an internal tile boundary, or its mask reaches that edge.
   Actual slide raster borders are exempt. High-confidence clipped views are
   collected before area filtering so a small fragment can recover a valid cell.
2. After the primary windows, infer one additional view centered on each clipped
   box. Origins are floored and clamped nonnegative inside the slide. Identical
   windows are deduplicated and processed in Y/X order. Existing preprocessing,
   checkpoint, MPP and pixel-area thresholds are retained.
3. Recovery candidates must be interior, high-confidence masks within the area
   limits. After box NMS, select the candidate with greatest actual pixel
   intersection if it covers at least half the clipped view; ties use input
   index. Emit the same selected detection only once per recovery window. No
   unrelated recovery detections are added. Recovery never recurses.
4. Serialize each complete label read/union/write operation across workers.
   Measure the actual final raster, resolve merged roots, apply the inclusive
   area limits and assign consecutive uint32 IDs. Overlapping model views are
   not summed into the cell area. Centroids use occupied pixel coordinates;
   bounding-box maxima are exclusive, matching the existing dense finalizer.

No smoothing, extrapolation or invented contour fills an incomplete detection.
The final-raster measurement path is necessary because the historical large-slide
incremental finalizer sums detection areas. Multiple complete views of a recovered
cell could otherwise exceed the maximum area threshold or inflate its area.
The corrected finalizer scans bounded chunks of row runs, then remaps the mask
in place. It uses `LABEL_MAPPING_WORKING_MB` scratch, with at least one row and
additional O(assigned-label) tables. NumPy/memmap rasters stay uint32. Coordinate
sums exceeding int64 bounds fail explicitly.

The retained recovery-span budget is 128 MiB / 100,000 clipped views. Exceeding
the budget fails the run; worker exceptions for this condition propagate. Recovery
and finalization failures release owned mask scratch. They do not quietly produce
a successful partial result.

## Reports, compatibility and limitations

`tile_edge_report.json` records the selected policy, excluded detections, clipped
views, recovery windows, neural images, selected complete detections, unmatched
views and elapsed recovery time. These are view counts, not unique cell counts.
A view unmatched in its own recovery window may already be represented by another
complete primary detection. Execution diagnostics identify `final_raster` as the
measurement basis; recovery time is a separate phase. Batch/config snapshots save
the policy.

- `recover_internal` is the default, including the desktop's normal invocation.
- `exclude_internal` excludes incomplete views without extra inference.
- `legacy` explicitly retains historical edge acceptance and finalization. Label
  mutation is serialized in all policies to prevent concurrent overlap races.

Historical completed results are not rewritten. Newly processed slides from an
older batch without a recorded tile policy use the new default. A saved explicit
policy is restored on resume. Use a new analysis when comparing scientific
policies rather than combining results across versions.

The method does not establish biological ground truth or fix arbitrary detector
errors, holes, cell merges, true slide-border truncation or cells too large for a
recovery window. A cell missed by the model or outside the area policy can remain
unmeasured. Recovery adds I/O/inference and exact raster measurements add scans;
historical performance timings do not include these costs.

## Validation on the supplied slide — 2026-12-01

Actual eager CUDA inference used the supplied SVS, 136,935 × 85,556 pixels, MPP
0.2485, 2,000-pixel windows / 1,700-pixel stride, confidence 0.95 and existing
250–25,000 µm² bounds converted to integer pixels. The local Python checkpoint
SHA-256 was `d4ccc3212b23b0dbbfdad8679c2d1ffc5e5c1957aaf0d3034ebf0be66299675a`.
Preparation used existing CPU inversion/Sobel. No checkpoint or model output was
fabricated or committed.

Three real slide regions used six primary model calls. Their captured primary
outputs were reused for controlled legacy/corrected comparisons; five new
recovery windows performed actual model inference. The inspected results were:

| Region | Legacy inspected area (pixels) | Corrected inspected area (pixels) |
| --- | ---: | ---: |
| Wide adipocyte crossing Y=69,700 | 127,135 | 152,277 |
| Upper adipose cell crossing Y=73,100 | 90,190 | 98,973 |
| Left adipose fragment | 64,366 | No complete match; excluded |

The first cell's top changed from Y=69,700 to Y=69,608, extending across the former
cut; its bottom was Y=70,028. Actual source and before/after mask crops were
visually inspected. Local evidence remains under the ignored Rust investigation
folder `exports/truncation_20261201/python_port_real_final`.

This validates the Python adipocyte ROI processing and recovery stages on real
slide pixels. It is not a full Python WSI run,
biological ground truth or a general CPU/CUDA/model-equivalence claim.

Regression coverage includes both executors, a cell wider than the overlap,
pre-NMS rejection, overlapping writers, exact measurements against independent
`skimage.regionprops_table`, holes/disconnected masks, IDs above 65,535, empty
rasters, physical slide edges, clamped origins, budget failures, cleanup and saved
CLI policy. The historical fused-finalization oracle explicitly selects legacy.
CI runs the new tests alongside the existing smoke and GPU tests.
