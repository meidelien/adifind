# Changelog

## 1.0.1 - 2026-12-25

### Big slides, less RAM

AdiFind can now store full-resolution segmentation labels as losslessly compressed
tiles on disk. It cleans up the temporary files when the run finishes.

By default, compact storage kicks in for slides over **500 million pixels**
when the machine has **less than 128 GiB of RAM** or AdiFind can't detect total RAM.
Use `--label_storage compact` to select it explicitly. The decoded tile cache
defaults to **64 MiB** and can be adjusted with `--label_cache_mb`.

In one large-slide benchmark, **peak RAM dropped from 104.1 GiB to 3.1 GiB**.
The run took about **28% longer**. [Benchmark details](documentation/compact-label-memory.md#real-large-slide-benchmark-2026-12-04)

### Other changes

- Added manual tumor-boundary workflows alongside automatic tumor analysis.
- Automatic tumor segmentation now combines eight views of the slide thumbnail.
  This can change tumor masks and adipocyte-to-tumor distances.
- Updated the quickstart notebook to check GPU compatibility and fall back to CPU.
- Fixed wheel installation and the Python API and CLI entry points. Standard
  wheels now include all three model checkpoints.
- Removed tracked Python bytecode, runtime logs, and generated resolution
  caches from the source tree; these files are now ignored.
