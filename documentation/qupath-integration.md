Back to [Documentation Index](index.md)

# QuPath Integration

AdiFind exports detection results as GeoJSON annotations compatible with [QuPath](https://qupath.github.io/), enabling visual overlay of detected adipocytes on the original whole-slide image in QuPath's interactive viewer.

---

## What Gets Exported

Each adipocyte with valid geometry is exported as one annotation in GeoJSON format with:

- geometry: a `Polygon`, or one `MultiPolygon` containing disconnected parts of the same adipocyte
- classification: `"Adipocyte"` by default
- identity: `adipocyte_id`, matching `Adipocyte_ID` in the adipocyte information CSV
- measurements: numeric CSV fields, including physical area, centroids, grid ID, closest tumor ID, and available tumor distances when measurement export is enabled
- metadata: text CSV fields, including distance bins and mask provenance

Measurements use the same field names and values as the CSV, including extended properties when requested. `Distance_To_Closest_Tumour` and signed edge distances are in micrometers. Signed distances are negative inside the tumor and positive outside. Unavailable numeric measurements are omitted; valid negative signed distances and the CSV's existing unsigned missing-value sentinels are preserved. Legacy lowercase `area_pixels`, `centroid_x`, `centroid_y`, and `adipocyte_id` properties remain available.

Invalid contours can still prevent an adipocyte from being exported. The file's `adifind_export.skipped_adipocytes` object records skipped IDs and reasons, and the run log reports the skips. For valid geometry, each adipocyte ID appears once, including when its outline has disconnected parts.

### Optional tumor annotations

The main GeoJSON contains adipocyte annotations by default. To include tumor outlines alongside them:

```bash
adifind slide.svs --tumor_segmentation --include_tumor_in_qupath
```

Tumors are separate annotation objects classified as **Tumor**. Each tumor annotation includes its `tumor_id`, also available as the numeric `Tumour_ID` measurement. Tumor annotation IDs match adipocyte `Closest_Tumour_ID` measurements. Tumor annotations also retain mask source and QC metadata.

Tumor geometry comes from the mask used for distance analysis, preserves polygon holes and instance IDs, and is scaled to level-0 slide coordinates. Its precision remains that of the tumor analysis grid. A tumor-only GeoJSON can be written when tumor inclusion is enabled and no adipocytes are detected.

The flag requires an enabled tumor workflow and does not itself enable analysis or override disabled QuPath output. Adipocyte distance measurements are included whenever available, independently of this flag. Existing separate tumor GeoJSON files retain their current behavior.

---

## Importing into QuPath

1. Open the same WSI in QuPath.
2. Choose **File -> Import Objects**.
3. Select the `*_qupath_annotations.geojson` file from the AdiFind output directory.
4. Review the imported polygon overlays on the slide.

After import, you can continue with QuPath classification, measurement review, and overlay inspection alongside other pathology annotations.

---

## Output File

The GeoJSON file is written to the output directory:

```text
adifind_results_{name}_{timestamp}/
`- {name}_qupath_annotations.geojson
```

### GeoJSON structure

```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "geometry": {
        "type": "Polygon",
        "coordinates": [[[10, 10], [20, 10], [20, 20], [10, 10]]]
      },
      "properties": {
        "objectType": "annotation",
        "name": "Adipocyte_1",
        "classification": {"name": "Adipocyte"},
        "adipocyte_id": 1,
        "measurements": {
          "Adipocyte_ID": 1,
          "Area_Microns_Squared": 1850.3,
          "Closest_Tumour_ID": 2,
          "Distance_To_Closest_Tumour": 150.0
        },
        "metadata": {"Distance_Bin": "Medium"}
      }
    }
  ]
}
```

---

## Configuration

| Option | Default | Description |
|:-------|:--------|:------------|
| `ENABLE_QUPATH_EXPORT` | `True` | Enable QuPath GeoJSON export |
| `SAVE_QUPATH_GEOJSON` | `True` | Save GeoJSON output |
| `INCLUDE_TUMOR_IN_QUPATH` | `False` | Runtime opt-in set by `--include_tumor_in_qupath`; reset to off when omitted from a new run |
| `SAVE_QUPATH_SCRIPT` | `True` | Reserved compatibility setting; Groovy script export is not implemented in the current runtime path |
| `QUPATH_ANNOTATION_CLASS` | `"Adipocyte"` | Classification name for exported annotations |
| `INCLUDE_MEASUREMENTS_IN_QUPATH` | `True` | Include measurement properties in the GeoJSON |

Disable QuPath export if you do not need it:

```python
config.ENABLE_QUPATH_EXPORT = False
```

Or disable the outputs individually:

```python
config.SAVE_QUPATH_GEOJSON = False
```

From the CLI, use `--save_qupath_annotation` or `--skip_qupath_annotation` to override the QuPath GeoJSON export setting for a single run.

---

## See Also

- [Output Reference](output-reference.md) for all output file formats
- [Configuration](configuration.md) for QuPath export options
- [CLI Workflows](cli-workflows.md) for processing workflows

---

Back to [Documentation Index](index.md)
