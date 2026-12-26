Back to [Documentation Index](index.md)

# Output Reference

Complete reference for all files and data formats produced by AdiFind.

---

## Directory Structure

Each run creates a timestamped output directory:

```
adifind_results_{slide_name}_{YYYYMMDD_HHMMSS}/
├── adipocyte_information_{name}.csv         # Per-adipocyte measurements
├── {name}_adifind_annotated.tiff              # Visual overlay of all detections
├── {name}_qupath_annotations.geojson         # QuPath-compatible annotations (if QuPath GeoJSON export is enabled)
├── {name}_summary_stats.json                 # Aggregate statistics
├── {name}_tumor_zone_overlay.tiff            # Tumor zone visualization (if tumor enabled)
├── {name}_tumor_consensus.geojson             # Interim 2-of-4 candidate (if interim ensemble enabled)
├── {name}_tumor_sensitive.geojson             # Interim union review aid (if interim ensemble enabled)
├── {name}_tumor_review_overlay.png            # Pink consensus + amber disagreement review image
├── {name}_tumor_vote_map.npz                  # Vote and candidate masks for reproducible QC
├── {name}_tumor_qc.json                       # Tumour-mask source and review status
├── {name}_distance_colored.tiff              # Distance-colored image (if --save_distance_map)
├── {name}_tissue_detection.json              # Tissue guidance results (if tissue enabled)
├── {name}_tissue_window_grid.tiff            # Debug grid overlay (if --save_tissue_window_grid)
└── {name}_region_statistics.json             # Per-region tissue stats (if tissue enabled)
```

When `--output_dir ROOT` is supplied, this per-slide directory is created beneath `ROOT/run_{YYYYMMDD_HHMMSS}/`. Batch runs use the same run root with one subdirectory per slide plus `batch_summary/`; resumed runs continue using the run root recorded in their state file.

> ℹ️ **Note:** Not all files are produced in every run. Optional files depend on enabled features (`--tissue_guidance`, `--tumor_segmentation`, `--save_distance_map`, QuPath GeoJSON export settings, etc.).

---

## Legacy eight-view artifacts

The default breast v1 pipeline (`legacy`, algorithm `legacy_d4_v1`) also writes
`{name}_tumor_consensus.geojson`, `{name}_tumor_sensitive.geojson`,
`{name}_tumor_review_overlay.png`, `{name}_tumor_vote_map.npz` and
`{name}_tumor_qc.json`. The pink/amber overlay shows consensus and sensitive-only
pixels. The union is exported as `Possible tumour` for review.

The NPZ contains `vote_map` (integer counts 0–8), `consensus_mask`,
`sensitive_mask`, `uncertain_mask` (union minus filtered consensus),
`disagreement_mask` (support from 1–7 views), `selected_labels`, and the eight
aligned masks named `bgr_r0`, `bgr_r0_hflip`, `bgr_r90`, `bgr_r90_hflip`,
`bgr_r180`, `bgr_r180_hflip`, `bgr_r270`, and `bgr_r270_hflip`.

QC records the color contract, transforms, thresholds, pixel counts, vote
histogram, per-view/total runtime, method version and checkpoint path. Agreement
counts are not calibrated probabilities. Upgraded results are tagged
`legacy_tta_consensus` or `legacy_tta_sensitive`, with QC status
`unvalidated_legacy_tta`. `legacy_single` retains the historical `legacy` source.

## CSV Output — Per-Adipocyte Results

**File:** `adipocyte_information_{name}.csv`

This is the primary data output. Each row represents one detected adipocyte.

### Standard Columns

| Column | Type | Unit | Description |
|:-------|:-----|:-----|:------------|
| `Adipocyte_ID` | int | — | Unique identifier for the adipocyte |
| `Area_Microns_Squared` | float | µm² | Cross-sectional area |
| `Centroid_X` | float | pixels | X coordinate of cell center (full-resolution) |
| `Centroid_Y` | float | pixels | Y coordinate of cell center (full-resolution) |

### Tumor Distance Columns

Present when tumour analysis is enabled with `--tumor_segmentation` or `--tumor_annotations`:

| Column | Type | Unit | Description |
|:-------|:-----|:-----|:------------|
| `Distance_To_Closest_Tumour` | float | µm | Minimum adipocyte-edge distance to the nearest tumor mask pixel |
| `Distance_Bin` | string | — | Categorical bin: `Close` (≤100 µm), `Medium` (100–500 µm), or `Far` (>500 µm) |
| `Tumour_Mask_Source` | string | — | `legacy_tta_consensus`, `legacy_tta_sensitive`, historical `legacy`, `interim_consensus`, `interim_sensitive`, `manual_drawn`, or `expert_geojson` |
| `Tumour_Mask_QC_Status` | string | — | `unvalidated_legacy_tta`, `not_assessed`, `unvalidated_interim_review_required`, or `reviewed_external` |

`Closest_Tumour_ID` identifies the tumor supplying `Distance_To_Closest_Tumour` and matches `tumor_id` in `{name}_tumor_results.csv`. Tumor distance analysis considers all tumor regions and selects the minimum adipocyte-edge distance. The ID is blank when no association is available; it is never assumed to be 1. Distances retain the spatial precision of the tumor analysis grid. The two provenance fields identify which mask supplied that boundary.

### Signed Tumor Edge Distances

Tumor distance analysis exports `Signed_Distance_To_Tumour_Edge` in micrometers.

| Value | Meaning |
|:------|:--------|
| Negative | The adipocyte is fully inside the mask; the magnitude is its shortest edge-to-boundary clearance |
| Positive | The adipocyte is outside the mask; the value is its shortest distance to the nearest tumor boundary |
| Zero | The adipocyte touches or crosses a boundary |
| Blank | No tumor or no valid adipocyte pixels were available, or measurement failed |

These measurements use boundary-pixel centers on the tumor analysis grid, with physical X/Y spacing. Polygon holes, the image extent and interfaces between separately labeled V1 tumor instances count as boundaries. For an interior cell, the closest adipocyte edge is used rather than its centroid or deepest point. Precision remains limited by the analysis grid.

The unsigned `Distance_To_Closest_Tumour` column records zero for overlapping cells. In the signed column, `-1` means a measured clearance of one micrometer inside, and missing values are blank. Summary JSON records the signed distance definition and sign convention.

### Extended Property Columns

Present when `--extended_properties` is enabled:

| Column | Type | Unit | Description |
|:-------|:-----|:-----|:------------|
| `Eccentricity` | float | — | Shape eccentricity (0 = circle, 1 = line) |
| `Solidity` | float | — | Area / convex hull area (1 = fully convex) |
| `Extent` | float | — | Area / bounding box area |
| `Perimeter` | float | pixels | Perimeter length |
| `Equivalent_Diameter` | float | pixels | Diameter of a circle with the same area |

---

## Manual tumor artifacts

`--tumor_pipeline manual` writes a decision for every slide. Accepted decisions produce:

| File | Content |
|:-----|:--------|
| `{name}_manual_tumor.geojson` | Closed Polygon features in level-0 pixels, including excluded holes and contiguous T1–Tn names. QuPath-compatible; native metadata records `manual_polygon_v1`, slide identity and drawing grid shape. |
| `{name}_manual_tumor_labels.npz` | Compressed `uint16` labeled drawing-grid mask and grid dimensions. No level-0 tumor array is created. |
| `{name}_manual_tumor_preview.png` | Boundary/fill preview with tumor IDs. |
| `{name}_manual_tumor_state.json` | Accepted/skipped outcome, algorithm version, slide identity (filename, dimensions, size, modification time), grid shape, provenance, and accepted GeoJSON checksum. |

Authoritative JSON, mask and preview writes use temporary files and atomic replacement; the decision state is committed last. A partially written decision is not reused as completed. Resume validates slide identity and the accepted GeoJSON checksum. A changed accepted file must be explicitly reimported with `--tumor_annotations` or revised in a new manual drawing run.

Native manual GeoJSON imports retain their recorded grid resolution and provenance, including on headless hosts. Accepted results have source `manual_drawn` and QC status `user_defined`; this records user-defined geometry, not an independent validation. Manual tumor CSV areas and centroids use level-0 pixels, physical areas use the slide's X/Y spacing, and renderers use preview coordinates. IDs, nearest-tumor assignments, grid associations and overlays all use the same accepted labels.

Canceling records source `manual_skipped` and produces adipocyte results without tumor distance or signed-distance columns. The skip decision applies only to that slide and is reused when its batch resumes. The existing ROI JSON schema is unchanged.

## CSV Output — Tumor Results

**File:** `{name}_tumor_results.csv`

The tumor CSV keeps one row per tumor region and records every numbered image-grid cell occupied by that region’s mask. These are mask-overlap associations, independent of whether adipocytes were detected in those cells.

| Column | Description |
|:-------|:------------|
| `grid_ids` | Sorted JSON list of occupied grid IDs, for example `[0, 1, 4]` |
| `grid_count` | Number of grid cells in `grid_ids` |
| `grid_size_um` | Grid cell size in micrometers configured for this run (`GRID_CELL_SIZE_MICRONS`) |
| `grid_size_pixels` | Effective cell side length in level-0 pixels, including integer rounding |
| `grid_rows` | Number of grid rows across the image, including the partial bottom row |
| `grid_columns` | Number of grid columns across the image, including the partial right column |
| `grid_mpp` | Microns-per-pixel value used by this run's numbered image grid |

IDs start at zero in the top-left corner and increase left to right, then top to bottom. They match the annotated image labels and `Grid_ID` in the adipocyte CSV. The cell side in pixels is `max(1, int(grid_size_um / grid_mpp))`, using the actual run setting rather than assuming the default grid size.

A cell is listed when it contains tumor-mask pixels. Holes and empty parts of a tumor's bounding box do not create associations; touching a grid boundary alone does not count. Coarse masks are mapped to the level-0 image grid using nearest-neighbor rasterization without creating another full-resolution mask. Overlap precision therefore follows the tumor mask resolution.

---

## Summary Statistics — JSON

**File:** `{name}_summary_stats.json`

```json
{
  "image_name": "K106942",
  "image_path": "/path/to/K106942.svs",
  "total_adipocytes": 15234,
  "total_windows_processed": 428,
  "mpp": 0.2528,
  "window_size": [2000, 2000],
  "stride": [1700, 1700],
  "processing_time_seconds": 360.5,
  "median_area_microns_squared": 1850.3,
  "mean_area_microns_squared": 2140.7,
  "std_area_microns_squared": 1420.1,
  "min_area_microns_squared": 250.0,
  "max_area_microns_squared": 24890.5,
  "num_tumors_detected": 3,
  "confidence_threshold": 0.80,
  "tissue_guidance_enabled": true,
  "tumor_segmentation_enabled": true
}
```

---

## Annotated Thumbnail — TIFF

**File:** `{name}_adifind_annotated.tiff`

A downscaled version of the slide with all detected adipocytes outlined. The scale is controlled by `--annotated_scale` (default: 0.3 = 30% of full resolution).
This file is omitted when annotated-image saving is disabled via `config.SAVE_ANNOTATED_IMAGE = False` or `--skip_image_annotation`.

### Save Modes

| Mode | Format | Compression | Use Case |
|:-----|:-------|:------------|:---------|
| `fast` | JPEG in TIFF | JPEG (~85% quality) | Fastest save, smallest files |
| `balanced` | TIFF | LZW compressed | Good balance of speed and quality |
| `high_quality` | TIFF | Optimized deflate | Best visual quality, larger files |

Set via `--save_mode` on the command line.

---

## QuPath Annotations — GeoJSON

**File:** `{name}_qupath_annotations.geojson`

Standard GeoJSON `FeatureCollection` compatible with QuPath's import function. See [QuPath Integration](qupath-integration.md) for import instructions.

Each feature contains:
- **Polygon or MultiPolygon geometry** — One annotation per adipocyte ID, including disconnected parts
- **Classification** — `"Adipocyte"` (configurable)
- **Measurements** — Numeric CSV fields with matching names and values, including area in µm² and available tumor distances in µm (when enabled)
- **Metadata** — Text CSV fields such as distance bins and tumor-mask provenance

`adipocyte_id` matches the CSV's `Adipocyte_ID`. Invalid contours can still be skipped; the collection's `adifind_export.skipped_adipocytes` object records their IDs and reasons.

With `--include_tumor_in_qupath`, the same file also contains separate `Tumor` annotations. Their boundaries come from the distance-analysis masks in level-0 coordinates, including holes and instance IDs. `tumor_id` (also a `Tumour_ID` measurement) on tumor objects matches adipocyte `Closest_Tumour_ID` values. The flag is off by default and does not gate adipocyte distance measurements or change existing separate tumor-mask exports. `--skip_qupath_annotation` suppresses the main GeoJSON entirely.

---

## Tumor Zone Overlay — TIFF

**File:** `{name}_tumor_zone_overlay.tiff`

Generated when `--tumor_segmentation` is enabled and `SAVE_TUMOR_ZONE_OVERLAY_IMAGE = True`.

Shows the slide with color-coded proximity zones:

| Zone | Color | Distance |
|:-----|:------|:---------|
| Near | Yellow | ≤ 1,500 µm |
| Intermediate | Green | 1,500–5,000 µm |
| Distal | Blue | > 5,000 µm |

---

## Distance-Colored Visualization — TIFF

**File:** `{name}_distance_colored.tiff`

Generated when `--save_distance_map` is passed (requires `--tumor_segmentation`).

Each adipocyte is color-coded by its distance to the nearest tumor, using a continuous color gradient. Closer adipocytes are warmer (red/yellow), distant ones are cooler (blue).

---

## Tissue Detection Results — JSON

**File:** `{name}_tissue_detection.json`

Generated when `--tissue_guidance` is enabled. Contains the detected tissue bounding boxes and their confidence scores. Used for caching.

---

## Region Statistics — JSON

**File:** `{name}_region_statistics.json`

Generated when tissue guidance is enabled and `SAVE_REGION_STATISTICS = True`. Contains per-tissue-region statistics including area coverage and window counts.

---

## Batch Outputs

When processing multiple images, additional batch-level files are created in the base output directory:

| File | Description |
|:-----|:------------|
| `batch_summary.json` | Machine-readable summary with per-image results |
| `batch_statistics.txt` | Human-readable statistics table |
| `processing_log.txt` | Detailed processing log with timing |
| `batch_state_{id}.json` | State file for resume/retry (see [CLI Workflows](cli-workflows.md#batch-workflows)) |

---

## See Also

- [CLI Workflows](cli-workflows.md) — How to generate these outputs
- [Features and Workflows](features.md#tumor-analysis) — Distance columns and zone visualization
- [QuPath Integration](qupath-integration.md) — Importing GeoJSON into QuPath
- [CLI Reference](cli-reference.md) — Flags that control output

---

Back to [Documentation Index](index.md)
