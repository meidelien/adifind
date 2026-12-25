<div align="center">

<img src="media/adifind_logo_cropped.png" alt="AdiFind logo" width="420"/>

### Automated Adipocyte Detection for Whole-Slide Images

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3C2.16-ee4c2c.svg)](https://pytorch.org/)
[![Detectron2](https://img.shields.io/badge/Detectron2-0.6+-blue.svg)](https://github.com/facebookresearch/detectron2)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-AdiFind-blue?logo=huggingface)](https://huggingface.co/letarg/adifind)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/meidelien/adifind/ci.yml?branch=main&label=CI)](https://github.com/meidelien/adifind/actions/workflows/ci.yml)

[Features](documentation/features.md) | [QuPath Integration](#qupath-integration) | [Documentation](#documentation) | [Citation](#citation)

</div>

---

AdiFind provides automated adipocyte detection and measurement in whole-slide histology images. AdiFind uses customized Detectron2-based models for instance segmentation, tissue-guided window selection, optional tumor distance analysis, ROI-restricted processing, and QuPath-ready exports so you can move from whole-slide context to per-cell measurements without a manual annotation workflow.

## Latest release: 1.0.1

This update adds manual tumor-boundary workflows, improves processing of large
slides, and makes adipocyte recovery at internal tile seams more reliable.
The seam-recovery change can alter masks, measurements, counts, and cell IDs
compared with earlier versions. See the [1.0.1 release notes](CHANGELOG.md)
for details and the option to use the previous seam behavior.

Adipocyte analysis now defaults to centered recovery at internal tile seams.
Incomplete edge views are excluded before NMS/stitching; one additional inference
pass recovers matching complete cells. Areas, centroids and bounding boxes come
from the final uint32 raster, including on large slides, so overlapping views are
not counted twice. Unrecovered fragments remain excluded and are reported in
`tile_edge_report.json`. This deliberately changes some historical masks, areas,
counts and IDs. Physical slide borders and general segmentation errors remain
separate review questions. See [tile-seam recovery](documentation/tile-seam-recovery.md)
for validation, limits and the explicit `--tile_edge_policy legacy` option.

> **Models:** Standard wheels include all three checkpoints (about 2.4 GiB). Building a wheel from source downloads them automatically. The provided installers and container builds prepare models automatically; editable installs can use `adifind-download-models`.


<p align="center">
  <img src="media/Asset%2029@4x.png" alt="Annotated whole-slide AdiFind output with tumor context, adipose tissue labels, and distance-to-tumor overlay." width="960"/>
  <br/>
  <em>AdiFind can summarize whole-slide context, adipose regions, and tumor distance information in a single annotated output.</em>
</p>



What AdiFind produces:

- per-adipocyte measurements with spatial coordinates and optional tumor distances
- annotated TIFF overlays for whole-slide review
- GeoJSON adipocyte annotations for QuPath
- summary JSON files for downstream analysis and reproducibility



## Bounded-memory label storage

Final-raster analyses default to lossless compressed label tiles for slides over
500 million pixels on systems with less than 128 GiB of RAM. If RAM detection is
unavailable, large slides default to compact storage. `--label_storage compact`
selects this backend explicitly, and `--label_cache_mb 64` sets its decoded tile
cache. The cache excludes model/inference buffers, output images, SQLite's small
page cache and filesystem
caches, so it is not a limit on total process RAM. Labels retain full-resolution
`uint32` IDs, thresholds, coordinates and final-raster measurements.

The annotation renderer samples the output grid without casting the complete
slide mask first. Large tumour overlays retain exact lazy nearest-neighbour
projections instead of expanding a second full-slide array. Compact storage
uses temporary SQLite/zlib scratch in the analysis output directory and removes
it after the analysis. Scratch is not a
resumable checkpoint; its size and I/O depend on slide content. Storage errors
abort compact analyses rather than silently dropping windows.

Other slides use existing dense or low-memory storage under `auto`.
`--label_storage memory` selects the dense backend. `--memmap_mask` or
`--label_storage memmap` selects the existing memory-mapped backend. Explicit
compact storage requires
`recover_internal` or `exclude_internal`; legacy summed-detection analysis
retains its existing dense/memmap path. This change does not parallelize GPU
forward calls or tile-edge recovery, and it does not change output enablement.

See [implementation and validation](documentation/compact-label-memory.md) for
the tested scope, remaining limits and benchmark results.

## QuPath Integration

AdiFind exports QuPath-ready annotations so whole-slide review, zoomed inspection, and downstream pathology workflows can continue in a tool many labs already use.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="media/AdiFind_QuPath_demo.png" alt="QuPath overview displaying imported AdiFind adipocyte annotations across an example whole-slide image." width="100%"/>
      <br/>
      <em>Whole-slide QuPath review shows imported AdiFind annotations across the processed tissue region.</em>
    </td>
    <td align="center" width="50%">
      <img src="media/AdiFind_QuPath_demo_zoomed_in.png" alt="Zoomed QuPath view showing individual AdiFind adipocyte annotations and measurements." width="100%"/>
      <br/>
      <em>Zoomed QuPath inspection lets you examine individual adipocytes and their stored measurements directly in context.</em>
    </td>
  </tr>
</table>


<table>
  <tr>
    <td align="center" width="50%">
      <img src="media/adifind_stardist_example_zoomed_out.png" alt="QuPath overview displaying imported AdiFind adipocyte annotations across an example whole-slide image." width="100%"/>
      <br/>
      <em>Whole-slide QuPath review shows imported AdiFind annotations(light green) across the processed tissue region.</em>
    </td>
    <td align="center" width="50%">
      <img src="media/adifind_stardist_example.png" alt="Zoomed QuPath view showing individual AdiFind adipocyte annotations and measurements." width="100%"/>
      <br/>
      <em>AdiFind also interoperates with existing QuPath workflows, here exemplified with StarDist nuclei segmentation(red dots).</em>
    </td>
  </tr>
</table>



## Documentation

<div align="center">

| Do you want to... | Go here |
|:-------------|:--------|
| Install AdiFind | [Installation Guide](documentation/INSTALL.md) |
| Run your first analysis | [Quick Start](documentation/getting-started.md) |
| Process slides from the CLI | [Command Line Interface](documentation/cli-workflows.md) |
| Understand tissue guidance, tumor analysis, GUI, and ROI workflows | [Features and Workflows](documentation/features.md) |
| Review outputs in QuPath | [QuPath Integration](documentation/qupath-integration.md) |
| Work from Python or Jupyter | [Python API](documentation/python-api.md) and [Quickstart notebook](notebooks/quickstart.ipynb) |
| Understand what image formats AdiFind supports | [Supported File Formats](documentation/supported_file_formats.md) |
| Configure model paths, cache, and runtime defaults | [Configuration](documentation/configuration.md) |
| Deploy with Docker or on HPC | [Deployment](documentation/deployment.md) |

</div>

Browse the full documentation portal at [documentation](documentation/index.md).

<details>
<summary>Advanced and reference pages</summary>

- [CLI reference](documentation/cli-reference.md)
- [Output reference](documentation/output-reference.md)
- [Performance tuning](documentation/performance-tuning.md)
- [Architecture](documentation/architecture.md)
- [Troubleshooting](documentation/troubleshooting.md)
- [Contributing](documentation/contributing.md)

</details>

## Citation

If you use AdiFind in your research/work, please cite:

```bibtex
@article{adifind2026,
  title = {Computer vision quantification of tumour-adipocyte architecture across obesity-associated cancers reveals a prognostic association in breast cancer},
  author = {Lien, Martin Eide and Hartel, Gunter and Tran, Khoa A and Waddell, Nicola and Brownrigg, Sunniva S and Bouttle, Kelsie and O'Mara, Tracy and Halberg, Nils},
  journal = {npj Precision Oncology},
  year = {2026},
  url = {https://github.com/meidelien/adifind}
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

<div align="center">

**Questions?** [Open an issue](https://github.com/meidelien/adifind/issues) | **Contributing?** See [Contributing](documentation/contributing.md)

</div>
