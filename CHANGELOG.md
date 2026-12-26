# Changelog

## 1.0.1 - 2026-12-25

This update adds workflow options and improves processing of large whole-slide
images.

- Added manual tumor-boundary workflows alongside automatic tumor analysis.
- Improved slide processing and exports, including more reliable recovery of
  adipocytes at internal tile seams.
- Reduced memory use for final-raster analysis on qualifying large slides.
- Fixed non-editable wheel installation and the Python API and CLI entry points;
  standard wheels now include all three model checkpoints.
- Removed tracked Python bytecode, runtime logs, and generated resolution
  caches from the source tree; these files are now ignored.

### Behavior to review before updating

Internal tile-seam recovery is now the default. It excludes incomplete edge
views and can change masks, areas, counts, and cell IDs compared with earlier
versions. Use `--tile_edge_policy legacy` to retain the previous seam behavior.
Physical slide borders and general segmentation errors are not changed by this
option.

Automatic tumor segmentation now combines eight views of the slide thumbnail.
This can change tumor masks and adipocyte distances. Use
`--tumor_pipeline legacy_single` to select the previous single-view tumor model
workflow.
