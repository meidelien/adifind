Back to [Documentation Index](index.md)

# Features and Workflows

Use this page as the canonical guide to AdiFind's feature-level workflows. It explains what each major capability does, when to enable it, and how the pieces fit together in a real analysis run.

---

## Processing Flow

AdiFind is built around a multi-resolution workflow. It uses low-resolution overview passes to understand where tissue and tumor context are located, then spends full-resolution inference only where that context matters.

### Slide ingestion and resolution handling

`ImageHandler` selects the best available reader for the input:

- OpenSlide for common WSI formats
- `slideio` with GDAL for selected TIFF variants and CZI support when available
- Pillow for standard raster images

For pyramidal slides, AdiFind reads from the most appropriate level instead of always forcing full-resolution I/O during overview stages.

### MPP-aware analysis

AdiFind reads microns-per-pixel metadata when available and falls back to configured defaults only when metadata is missing or invalid. That physical scale is then used to adapt window sizing and convert measurements into biologically meaningful units.

<p align="center">
  <img src="../media/Asset%2029@4x.png" alt="Annotated whole-slide AdiFind output with tumor context, adipose tissue labels, and distance-to-tumor overlay." width="960"/>
  <br/>
  <em>AdiFind links whole-slide context, tumor proximity, and full-resolution adipocyte measurement in one workflow.</em>
</p>

### Full-resolution adipocyte inference

Once the relevant regions are known, AdiFind runs overlapping sliding windows over the selected full-resolution areas. Adipocyte detection uses Detectron2-based instance segmentation, and overlapping detections are merged afterward so each final adipocyte is represented once rather than as multiple window fragments.

### Outputs

A standard run can produce merged label masks, annotated review images, CSV measurements, summary JSON, and QuPath-ready annotation exports. Tumor-aware runs add distance measurements and tumor-context visualizations.

See [Output Reference](output-reference.md) for file-level details.

---

## Tissue Guidance

Tissue-guided processing is often the first workflow option to enable for whole-slide analysis. It detects tissue regions on a low-resolution thumbnail and restricts full-resolution adipocyte inference to the windows that overlap real tissue instead of empty glass.

Enable it with:

```bash
adifind slide.svs --tissue_guidance
```

Use the debug overlay when you need to inspect the selected windows:

```bash
adifind slide.svs --tissue_guidance --save_tissue_window_grid
```

The effect depends on how much of the slide is tissue versus empty background:

| Tissue coverage | Effect |
|:----------------|:-------|
| 5-10% | Often skips a large amount of empty background before full-resolution inference starts. |
| 10-25% | Usually removes many windows that would otherwise be scanned. |
| 25-50% | Still reduces background work, but more of the slide already contains tissue. |
| > 50% | The effect is smaller because much of the slide still needs analysis. |

If the tissue-guidance model is unavailable, AdiFind falls back to full-slide scanning with a warning rather than failing the run.

Configuration details live in [Configuration](configuration.md). Workflow examples live in [CLI Workflows](cli-workflows.md).

---

## Tumor Analysis

Tumor analysis adds a second overview-stage model that segments tumor regions and computes the Euclidean distance from each adipocyte to the nearest tumor boundary.

Enable tumor analysis:

```bash
adifind slide.svs --tissue_guidance --tumor_segmentation
```

Save the distance-colored visualization:

```bash
adifind slide.svs --tissue_guidance --tumor_segmentation --save_distance_map
```

The default `legacy` pipeline uses the existing breast v1 checkpoint on eight
orientations of the same maximum-1024-pixel RGB thumbnail: four quarter-turn
rotations, each with and without horizontal reflection. Inputs are converted to
BGR consistently and predictions are transformed back exactly before voting.
Consensus keeps pixels supported by at least four views and removes connected
fragments smaller than `MIN_TUMOR_AREA_PIXELS` (default 100 thumbnail pixels).
The same threshold filters individual detections before voting. Views run
sequentially using one loaded model, so the tumor stage performs eight inference
passes. This changes the default v1 masks and region IDs from earlier releases.

Use `--tumor_segmentation --tumor_pipeline legacy_single` to reproduce the
historical single-pass channel handling and instance labels. The original
`optimized_segment_tumour_on_thumbnail` Python function retains that behavior;
`optimized_segment_tumour_legacy_tta` exposes the upgraded result.

The eight-view path exports consensus and sensitive-union candidates, a review
overlay, per-view masks, votes and disagreement, plus versioned QC metadata.
The vote fraction describes orientation agreement, not calibrated tumor
probability. `--tumor_mask_policy sensitive` selects the union for measurements;
the default consensus usually covers less area. Neither rule has been calibrated
against reviewed boundaries for this cohort. No dilation, hole filling, stain
normalization or boundary smoothing is applied. Final visualization labels are
projected directly from the fused thumbnail; distance precision still follows
the existing coarse analysis grid.

Batch snapshots record the algorithm version. Resuming an older legacy batch
without that version selects `legacy_single`, keeping its original method.

For a tumor-only comparison without rerunning adipocyte detection:

```powershell
python code/compare_tumor_tta.py slide.svs --model_dir C:\models --output_dir G:\AdiFind_results
```

This creates `legacy_tta_comparison_<timestamp>/` with `comparison.png`, the
historical single-pass labels, all eight aligned overlays, both fused candidates,
disagreement, and `comparison_stats.json`. All comparison calculations stay at
thumbnail resolution; no level-0 tumor masks are allocated. Dice/IoU compare the
methods' agreement, not accuracy against a reference annotation.

The resulting CSV adds tumor-distance columns:

| Column | Description |
|:-------|:------------|
| `Closest_Tumour_ID` | ID of the tumor supplying the minimum distance, matching the tumor-results CSV |
| `Distance_To_Closest_Tumour` | Minimum distance in microns from an adipocyte edge to the nearest tumor mask pixel |
| `Signed_Distance_To_Tumour_Edge` | Edge clearance in microns: negative inside the tumor, positive outside, zero touching/crossing its boundary |
| `Distance_Bin` | Categorical tumor-distance bin |

When no tumor is found, adipocyte detection still proceeds. The tumor-distance fields are left empty or `NaN`, and tumor-specific visualizations are skipped.

Tumor distance analysis compares each adipocyte against all tumor regions. The distance and tumor ID come from the same nearest pair of mask pixels. Small adipocytes and cell IDs above 65535 retain their measurements; distance precision remains limited by the tumor analysis grid. An unavailable tumor ID is left blank rather than assigned to tumor 1.

Tumor distance analysis exports signed edge clearance for intratumoral adipocytes. A cell fully inside a tumor has a negative distance whose magnitude is the shortest distance from its edge to the tumor boundary. Cells touching or crossing the boundary have zero clearance. Missing signed measurements are blank, so `-1` is a valid measured clearance of one micron inside. The existing `Distance_To_Closest_Tumour` column continues to record zero for overlap.

The tumor-results CSV also lists every image-grid cell overlapped by each tumor in `grid_ids`, with `grid_count`, the run's grid size in micrometers and pixels, and the grid dimensions. IDs match the image overlay and the adipocyte CSV's `Grid_ID`. See the [tumor CSV reference](output-reference.md#csv-output--tumor-results).

The tumor-results CSV also lists every image-grid cell overlapped by each tumor in `grid_ids`, with `grid_count`, the run's grid size in micrometers and pixels, and the grid dimensions. IDs match the image overlay and the adipocyte CSV's `Grid_ID`. See the [tumor CSV reference](output-reference.md#csv-output--tumor-results).

### Interim stain-robust review workflow

For slides whose staining or acquisition differs from the model's training domain, the opt-in interim pipeline compares four inference views: legacy channel handling, corrected RGB-to-BGR handling, and corrected horizontal and vertical flip views. It does not dilate, erode, close, or otherwise synthesize a boundary.

Generate candidates with the consensus mask selected for distance analysis:

```bash
adifind slide.svs --output_dir results --tumor_segmentation \
    --tumor_pipeline interim_ensemble --tumor_mask_policy consensus
```

The consensus contains pixels supported by at least two views. The sensitive mask is the four-view union and is a review aid; amber regions in the review overlay are sensitive-only disagreements. Both automatic masks are marked `unvalidated_interim_review_required` and must be reviewed before cohort measurements.

For the recommended two-pass workflow:

1. Import `{name}_tumor_consensus.geojson` into QuPath and use `{name}_tumor_sensitive.geojson` plus the pink/amber review overlay as aids.
2. Correct the tumour boundary in QuPath, preserving the level-0 slide coordinate system. Reclassify any accepted `Possible tumour` region as `Tumour`, then export the reviewed tumour annotations as GeoJSON. `Possible tumour` features are deliberately ignored on reviewed import so candidates cannot silently become measurements.
3. Rerun AdiFind with the reviewed file. It takes precedence over model inference:

```bash
adifind slide.svs --output_dir reviewed-results \
    --tumor_annotations reviewed_tumour.geojson
```

Reviewed polygons, multipolygons, and holes are rasterized on both the thumbnail and distance-analysis grids. A region keeps the same ID across the tumor CSV, adipocyte distances, and QuPath annotations even when another region disappears on one grid. When a region appears only on the analysis grid, its CSV area and centroid come from that grid and are expressed in thumbnail pixel units. These distances are tagged `expert_geojson` with QC status `reviewed_external`. Until representative slides have expert annotations for quantitative calibration, use the reviewed GeoJSON rather than an automatic interim mask for final cohort measurements.

Use [Output Reference](output-reference.md) for the exact file and schema behavior, and [Configuration](configuration.md) for the tumor-related thresholds and output controls.

---

## Manual tumor boundaries

Use `manual` when you want to define closed tumor regions yourself. It enables tumor analysis without downloading, loading, or running tumor weights. The editor opens after each slide loads, before prediction models are configured. The adipocyte model and optional tissue guidance still run normally.

Install the optional GUI dependency in the same environment that runs the analysis:

```bash
python -m pip install "PySide6==6.9.3"
# Or install AdiFind with its GUI extra from the repository root:
python -m pip install ".[gui]"
```

The local Windows environment was validated with Python 3.9.21 and PySide6 6.9.3. Interactive drawing requires a graphical display. Saved GeoJSON reuse works headlessly without PySide6.

```bash
adifind slide.svs --tumor_pipeline manual --tumor_manual_max_dim 4096 \
    --save_distance_map --save_image_annotation --show_grid --show_adipocyte_ids
```

Choose Freehand, Polygon, Rectangle, or Ellipse. Freehand drawing can span several strokes: releasing the mouse pauses the stroke and keeps the same region open. Polygon clicks add vertices. **Finish region (N)**, or the **N** key, explicitly closes and commits the current region; the next stroke or click starts a new region. Clicking the first vertex, double-clicking, and pressing Enter do not finish a region. Draft outlines remain unfilled until explicitly finished.

Scroll to zoom in or out, and pan with the middle mouse button or Space + drag. Zoom, pan, Fit image, tool changes and focus changes preserve the open draft. If you navigate while holding the drawing button, that stroke pauses; release and press again to resume at the desired point. You can switch between Freehand and Polygon while continuing the same outline. Choose **Select / edit** to drag draft vertices, or select a completed region to edit it. Enable **Draw excluded hole** before starting a hole in the selected region; holes use the same explicit finish action. **Show fill** switches completed regions between filled and outline views.

Undo/Redo covers individual strokes, polygon vertices, draft edits, finishing, deletion and loading. **Discard draft (Esc)** explicitly clears an unfinished region, and Undo restores it. If validation fails when finishing, the entire draft stays visible for further drawing or vertex correction. Finish or discard any open draft before loading, saving or accepting boundaries, so unfinished work is never silently omitted.

Small accidental self-crossings are cleaned up automatically by trimming tiny loops; the editor shows a message and the corrected outline for review. Cleanup is undoable, preserves unaffected vertices and existing holes, and is limited to six visible pixels (capped at 24 drawing-grid pixels) with at most 1% of a boundary's area removed. Larger crossings, overlapping or touching regions, invalid holes, and geometry lost at the drawing resolution are rejected with an explanation. The previous valid boundaries remain available. Saved-file imports and analysis still require valid geometry. **Accept boundaries** requires at least one valid region. Regions are numbered T1–Tn in accepted feature order; CSV IDs use the corresponding numbers. Deleting a region renumbers the remaining regions contiguously.

**Cancel — adipocytes only**, or closing the editor, skips tumor measurements for that slide. Unsaved edits require discard confirmation. The next batch slide still opens its own editor. The accepted/skipped decision is committed alongside each slide's outputs before adipocyte inference, so interrupted batch resumes reuse completed decisions. Slide identity checks reject annotations from a different or changed slide.

Manual masks use the drawing grid (4096 maximum dimension by default), with independent X/Y scaling to slide coordinates and physical spacing. Model confidence, detection-area and tumor-significance filters do not apply. Holes remain excluded, including for nearest-tumor and signed edge measurements. Output areas and centroids are converted to level-0 coordinates for tumor CSV export. Overlay masks stay on bounded grids.

Adipocyte ROI selection remains independent and can be combined with tumor drawing:

```bash
adifind slide.svs --tumor_pipeline manual --roi_freehand --tissue_guidance
```

Use **Load GeoJSON** and **Save GeoJSON** inside the editor to revise boundaries. Start a new manual run to revise an already accepted decision; resuming its existing batch intentionally reuses that decision. To reuse an accepted native file without opening the editor:

```bash
adifind slide.svs --tumor_annotations results/slide_manual_tumor.geojson
```

Keep the native `adifind_manual_tumor` metadata to retain its analysis resolution and `manual_drawn` / `user_defined` provenance. Generic external QuPath files follow the existing reviewed-annotation import behavior. Manual mode defines one generic tumor boundary.

---

## Desktop GUI

AdiFind includes a desktop application for users who want a guided setup experience without leaving the same underlying CLI pipeline. The current GUI is implemented with **PySide6** and launches the analysis in a subprocess so GUI runs stay aligned with the reproducible command-line workflow.

Launch it with:

```bash
conda activate adifind
python code/adifind_desktop.py
```

The desktop app provides:

- file and directory selection
- run configuration for core analysis options
- tissue-guidance, tumor-analysis, and ROI controls
- a tumor source selector: **Automatic model** (default), **Draw manually**, or **Load saved GeoJSON**; loaded paths apply only to the currently selected slide and are not saved in preferences
- GPU and output configuration
- live progress and log streaming
- a preview of the equivalent CLI command

The desktop GUI requires a graphical display. For headless environments such as Docker without display passthrough or HPC compute nodes, use the CLI instead.

---

## ROI Workflow

ROI selection lets you restrict analysis to the part of the slide you actually want to measure. This is useful for targeted review, reproducible comparisons, and excluding irrelevant tissue or background.

Interactive ROI drawing:

```bash
adifind slide.svs --tissue_guidance --roi_freehand
```

Saved polygon input:

```bash
adifind slide.svs --tissue_guidance --roi_polygon_file path/to/roi.json
```

Expected JSON structure:

```json
{
  "polygons_full_res": [
    [[100, 200], [300, 200], [300, 500], [100, 500]]
  ]
}
```

ROI restriction can be combined with tissue guidance and tumor analysis. In those cases, windows must satisfy both the ROI filter and the relevant feature filters.

Interactive ROI selection requires a display. For headless environments, use `--roi_polygon_file`.

---

## Interoperability

AdiFind outputs are designed to fit into existing pathology workflows rather than replace them. In particular, the pipeline exports adipocytes as QuPath-compatible GeoJSON polygons with per-object metadata such as adipocyte ID, centroid coordinates, and area.

<p align="center">
  <img src="../media/adifind_stardist_example.png" alt="QuPath view showing AdiFind adipocyte masks together with StarDist nuclei detections." width="960"/>
  <br/>
  <em>AdiFind integrates cleanly with existing QuPath workflows, including side-by-side review with StarDist nuclei segmentation.</em>
</p>

For the exact import workflow, use [QuPath Integration](qupath-integration.md).

---

## Next Steps

- [CLI Workflows](cli-workflows.md) for common command-line runs
- [CLI Reference](cli-reference.md) for every available flag
- [Configuration](configuration.md) for thresholds, cache paths, and environment variables
- [Output Reference](output-reference.md) for files, columns, and schemas
- [QuPath Integration](qupath-integration.md) for downstream review in QuPath

---

Back to [Documentation Index](index.md)
