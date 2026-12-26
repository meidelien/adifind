#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CLI argument parsing and validation for AdiFind."""

import os
import logging
import argparse
import re
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from model_registry import TUMOR_PIPELINE_VERSIONS


def get_adifind_version():
    """Read the application version without importing heavyweight modules."""
    source_path = Path(__file__).resolve().parent / "adifind.py"
    try:
        source_text = source_path.read_text(encoding="utf-8")
    except OSError as exc:
        logging.warning("Could not read AdiFind version from %s: %s", source_path, exc)
    else:
        match = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', source_text, re.MULTILINE)
        if match:
            return match.group(1)
        logging.warning("No AdiFind version declaration found in %s", source_path)
    try:
        return version("adifind")
    except PackageNotFoundError:
        logging.warning("AdiFind distribution metadata is unavailable")
        return "unknown"

VALID_IMAGE_EXTENSIONS = {
    '.svs', '.ndpi', '.tiff', '.tif', '.vms', '.vmu', '.scn',
    '.mrxs', '.svslide', '.bif', '.czi', '.png', '.jpg', '.jpeg'
}


def parse_arguments(argv=None):
    """Parse an explicit argument list or the process command line."""
    parser = argparse.ArgumentParser(description='AdiFind: Advanced Adipocyte Detection in WSI')
    parser.add_argument('--version', action='version', version=f'%(prog)s {get_adifind_version()}')
    
    parser.add_argument('image_path', type=str, nargs='?', help='Path to the whole slide image or directory containing images')
    parser.add_argument('--output_dir', type=str, default=None, 
                       help='Bindable output root; writes beneath run_<timestamp> (default: auto-generated)')
    parser.add_argument('--window_size', type=int, nargs=2, default=[2048, 2048],
                       help='Window size for processing [width height]')
    parser.add_argument('--stride', type=int, nargs=2, default=[1024, 1024],
                       help='Stride for sliding window [stride_x stride_y]')
    parser.add_argument('--min_area', type=float, default=None,
                       help='Minimum adipocyte area in \u00B5m\u00B2')
    parser.add_argument('--max_area', type=float, default=None,
                       help='Maximum adipocyte area in \u00B5m\u00B2')
    parser.add_argument('--tile_edge_policy', '--tile-edge-policy',
                        choices=['recover_internal', 'exclude_internal', 'legacy'],
                        default='recover_internal',
                        help='Recover complete cells at internal tile seams (default); '
                             'exclude_internal omits fragments; legacy retains historical stitching')
    parser.add_argument('--config_file', type=str, default=None,
                       help='Path to custom configuration file')
    parser.add_argument('--tissue_guidance', action='store_true',
                       help='Enable tissue guidance for targeted processing')
    parser.add_argument('--save_tissue_window_grid', action='store_true',
                       help='Save low-res thumbnail with tissue-guided window grid overlay')
    parser.add_argument('--tumor_segmentation', action='store_true',
                       help='Enable tumor segmentation and distance analysis')
    parser.add_argument(
        '--tumor_pipeline',
        choices=list(TUMOR_PIPELINE_VERSIONS),
        default='legacy',
        help='Tumor pipeline: legacy uses eight views; legacy_single is the original single pass; manual draws boundaries without a tumor model (default: legacy)'
    )
    parser.add_argument(
        '--tumor_mask_policy',
        choices=['consensus', 'sensitive'],
        default='consensus',
        help='Mask selected from legacy or interim ensemble votes (default: consensus)'
    )
    parser.add_argument(
        '--tumor_annotations',
        type=str,
        default=None,
        help='Reviewed level-0 QuPath GeoJSON tumor annotations; bypasses tumor model inference'
    )
    parser.add_argument('--tumor_manual_max_dim', type=int, default=4096,
                        help='Manual tumor drawing/analysis preview maximum dimension, 256–16384 (default: 4096)')
    parser.add_argument('--save_distance_map', action='store_true',
                       help='Save distance-colored visualization (requires tumor segmentation or annotations)')
    parser.add_argument('--extended_properties', action='store_true',
                       help='Calculate additional morphological properties (eccentricity, solidity, extent, perimeter, equivalent_diameter)')
    parser.add_argument('--annotated_scale', type=float, default=0.3,
                       help='Scaling factor for annotated image output (default: 0.3)')
    parser.add_argument('--save_mode', type=str, default='balanced',
                       choices=['fast', 'balanced', 'high_quality'],
                       help='Image saving mode: fast (JPEG), balanced (compressed TIFF), high_quality (optimized TIFF)')
    annotated_output_group = parser.add_mutually_exclusive_group()
    annotated_output_group.add_argument(
        '--save_image_annotation',
        action='store_true',
        help='Force saving the base annotated TIFF output for this run (overrides config SAVE_ANNOTATED_IMAGE)'
    )
    annotated_output_group.add_argument(
        '--skip_image_annotation',
        action='store_true',
        help='Skip saving the base annotated TIFF output for this run (overrides config SAVE_ANNOTATED_IMAGE)'
    )
    qupath_output_group = parser.add_mutually_exclusive_group()
    qupath_output_group.add_argument(
        '--save_qupath_annotation',
        action='store_true',
        help='Force saving the QuPath GeoJSON annotation for this run (overrides config QuPath GeoJSON export settings)'
    )
    qupath_output_group.add_argument(
        '--skip_qupath_annotation',
        action='store_true',
        help='Skip saving the QuPath GeoJSON annotation for this run (overrides config QuPath GeoJSON export settings)'
    )
    parser.add_argument(
        '--include_tumor_in_qupath',
        action='store_true',
        help='Include separate tumor annotations in the main QuPath GeoJSON (default: off; requires a tumor workflow; adipocyte distance measurements are exported independently)'
    )
    parser.add_argument('--benchmark_saving', action='store_true',
                       help='Benchmark different image saving methods and show performance comparison')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Show detailed startup diagnostics, GPU status per window, and debug-level log messages')
    parser.add_argument('--profiling', action='store_true',
                       help='Enable detailed profiling information and timing reports')
    parser.add_argument(
        '--debug',
        nargs='?',
        const='processed',
        choices=['processed', 'unprocessed'],
        default=None,
        metavar='MODE',
        help='Enable debug mode. MODE: processed (default) or unprocessed (adds raw-window exports)'
    )
    parser.add_argument('--gpu_id', type=int, default=0,
                       help='GPU ID to use for processing')
    parser.add_argument('--disable_gpu_accel', action='store_true',
                       help='Disable GPU inference and GPU-accelerated ops; run in CPU-only mode')
    parser.add_argument('--disable_gpu_ops', action='store_true',
                       help='Disable CuPy ops, GPU preprocessing, and GPU label mapping while keeping GPU inference enabled')
    parser.add_argument('--disable_gpu_preprocessing', action='store_true',
                       help='Disable GPU Sobel/inversion preprocessing while keeping other GPU paths enabled')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Number of windows to batch for GPU inference (default: from config.py)')
    parser.add_argument('--resume_batch', type=str, default=None,
                       help='Resume batch processing from a previous state file')
    parser.add_argument('--resume_failed', action='store_true',
                       help='Retry processing of previously failed images (overrides config setting)')
    parser.add_argument('--list_resumable', action='store_true',
                       help='List all resumable batch jobs in the current directory')
    parser.add_argument('--dry_run', action='store_true',
                       help='Show what would be processed without actually processing images')
    parser.add_argument(
        '--gpu_probe_only',
        action='store_true',
        help=argparse.SUPPRESS,
    )

    # ROI selection options
    parser.add_argument('--roi_freehand', action='store_true',
                       help='Enable interactive freehand ROI selection on a downscaled thumbnail')
    parser.add_argument('--roi_polygon_file', type=str, default=None,
                       help='Path to a previously saved ROI polygon JSON file (skips interactive GUI)')
    parser.add_argument('--roi_max_dim', type=int, default=2048,
                       help='Max dimension (pixels) for ROI thumbnail (default: 2048)')
    parser.add_argument('--roi_min_coverage', type=float, default=0.2,
                       help='Minimum ROI coverage (0-1) required for a window to be processed (default: 0.2)')
    
    # Memory optimization options
    parser.add_argument('--low_memory', action='store_true',
                       help='Enable low-memory mode for systems with 64GB RAM or less (uses disk-backed mask storage)')
    parser.add_argument('--memmap_mask', action='store_true',
                       help='Use memory-mapped file for mask storage (reduces RAM but slower I/O)')
    parser.add_argument('--label_storage', choices=('auto', 'memory', 'memmap', 'compact'),
                        default=None,
                        help='Automatic compact tiles for final-raster slides over 500 million '
                             'pixels on systems with less than 128 GiB of RAM')
    parser.add_argument('--label_cache_mb', type=int, default=None,
                        help='Decoded compact-label cache in MiB (minimum 1; default 64)')
    
    # Adipocyte ID visualization toggle
    adipocyte_id_group = parser.add_mutually_exclusive_group()
    adipocyte_id_group.add_argument('--show_adipocyte_ids', action='store_true',
                                    help='Show adipocyte ID numbers on annotated images')
    adipocyte_id_group.add_argument('--hide_adipocyte_ids', action='store_true',
                                    help='Hide adipocyte ID numbers on annotated images (default: hidden)')
    
    # Analysis grid visualization toggle
    grid_group = parser.add_mutually_exclusive_group()
    grid_group.add_argument('--show_grid', action='store_true',
                           help='Show analysis grid overlay on annotated images')
    grid_group.add_argument('--hide_grid', action='store_true',
                           help='Hide analysis grid overlay on annotated images (default: shown)')
    
    args = parser.parse_args(argv)
    args.tumor_algorithm_version = TUMOR_PIPELINE_VERSIONS[args.tumor_pipeline]
    return args


def get_image_files(image_path):
    """
    Get list of image files to process.
    
    Args:
        image_path: Path to image file or directory
        
    Returns:
        List of image file paths to process
    """
    if os.path.isdir(image_path):
        image_files = [
            os.path.join(image_path, f)
            for f in os.listdir(image_path)
            if os.path.isfile(os.path.join(image_path, f))
            and Path(f).suffix.lower() in VALID_IMAGE_EXTENSIONS
        ]
        return sorted(image_files)  # Sort for consistent processing order
    else:
        # Process a single image file
        return [image_path]


def validate_inputs(args):
    """Validate input arguments and files."""
    # Check if image file or directory exists
    if not os.path.exists(args.image_path):
        raise FileNotFoundError(f"Image file or directory not found: {args.image_path}")
    
    # If it's a directory, check for valid image files
    if os.path.isdir(args.image_path):
        image_files = [
            f for f in os.listdir(args.image_path)
            if os.path.isfile(os.path.join(args.image_path, f))
            and Path(f).suffix.lower() in VALID_IMAGE_EXTENSIONS
        ]
        if not image_files:
            raise FileNotFoundError(f"No valid image files found in directory: {args.image_path}")
        logging.info(f"Found {len(image_files)} image files to process")
    else:
        # Validate single image format
        image_ext = Path(args.image_path).suffix.lower()
        if image_ext not in VALID_IMAGE_EXTENSIONS:
            logging.warning("Image format %s may not be supported", image_ext)
    
    # Validate window size and stride
    if args.window_size[0] <= 0 or args.window_size[1] <= 0:
        raise ValueError("Window size must be positive")
    
    if args.stride[0] <= 0 or args.stride[1] <= 0:
        raise ValueError("Stride must be positive")
    
    # Validate area thresholds
    if args.min_area is not None and args.min_area <= 0:
        raise ValueError("Minimum area must be positive")
    
    if args.max_area is not None and args.max_area <= 0:
        raise ValueError("Maximum area must be positive")
    
    if args.min_area is not None and args.max_area is not None:
        if args.min_area >= args.max_area:
            raise ValueError("Minimum area must be less than maximum area")
    
    # Validate annotated scale
    if args.annotated_scale <= 0:
        raise ValueError("Annotated scale must be positive")
    
    if args.annotated_scale > 2.0:
        logging.warning("Annotated scale %.2f is greater than 2.0 - this may use significant memory", args.annotated_scale)

    tumor_annotations = getattr(args, 'tumor_annotations', None)
    if (getattr(args, 'include_tumor_in_qupath', False)
            and not (args.tumor_segmentation or tumor_annotations
                     or args.tumor_pipeline == 'manual')):
        raise ValueError('--include_tumor_in_qupath requires --tumor_segmentation, '
                         '--tumor_annotations, or --tumor_pipeline manual')
    if not 256 <= getattr(args, 'tumor_manual_max_dim', 4096) <= 16384:
        raise ValueError('--tumor_manual_max_dim must be between 256 and 16384')
    if args.tumor_pipeline == 'manual' and tumor_annotations:
        raise ValueError('Use --tumor_pipeline manual to draw, or --tumor_annotations to reuse a file; use Load inside the editor to revise boundaries.')
    if tumor_annotations:
        if not os.path.isfile(tumor_annotations):
            raise FileNotFoundError(f"Tumor annotation GeoJSON not found: {tumor_annotations}")
        if Path(tumor_annotations).suffix.lower() not in {'.geojson', '.json'}:
            raise ValueError("--tumor_annotations must reference a .geojson or .json file")
        if os.path.isdir(args.image_path):
            raise ValueError("--tumor_annotations currently supports single-slide runs only")

    if (
        getattr(args, 'tumor_mask_policy', 'consensus') == 'sensitive'
        and getattr(args, 'tumor_pipeline', 'legacy') not in {'legacy', 'interim_ensemble'}
    ):
        raise ValueError("--tumor_mask_policy sensitive requires --tumor_pipeline legacy or interim_ensemble")

    # ROI validation
    if hasattr(args, 'roi_max_dim') and args.roi_max_dim is not None:
        if args.roi_max_dim <= 0:
            raise ValueError("ROI max dim must be positive")
    if hasattr(args, 'roi_min_coverage') and args.roi_min_coverage is not None:
        if args.roi_min_coverage < 0.0 or args.roi_min_coverage > 1.0:
            raise ValueError("ROI min coverage must be between 0.0 and 1.0")
    
    logging.info("? Input validation passed")


__all__ = [
    'get_adifind_version',
    'parse_arguments',
    'validate_inputs',
    'get_image_files',
    'VALID_IMAGE_EXTENSIONS',
]
