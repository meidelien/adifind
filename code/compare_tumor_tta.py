"""Compare historical breast v1 inference with eight-view voting on one slide.

Only thumbnails are processed; no adipocyte detection or level-0 mask allocation
is performed. Use --help for the standalone command-line interface.
"""

import argparse
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import sys
import time


def _overlay(rgb, mask, color=(230, 57, 70)):
    import numpy as np

    image = rgb.copy()
    image[mask] = (0.55 * image[mask] + 0.45 * np.asarray(color)).astype(np.uint8)
    return image


def _overlap(first, second):
    import numpy as np

    intersection = int(np.count_nonzero(first & second))
    union = int(np.count_nonzero(first | second))
    size_sum = int(np.count_nonzero(first)) + int(np.count_nonzero(second))
    return {'iou': intersection / union if union else 1.0,
            'dice': 2 * intersection / size_sum if size_sum else 1.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image_path', type=Path, help='Whole-slide image readable by OpenSlide')
    parser.add_argument('--output_dir', type=Path, default=Path('adifind_results'),
                        help='Root for a new legacy_tta_comparison_<timestamp> directory')
    parser.add_argument('--model_dir', default=None,
                        help='Directory containing adifind_tumor.pth (otherwise uses normal model settings)')
    parser.add_argument('--gpu_id', type=int, default=0)
    args = parser.parse_args()
    if not args.image_path.is_file():
        parser.error(f'Slide not found: {args.image_path}')

    # Keep Windows DLL-directory handles alive throughout OpenSlide use.
    dll_handles = []
    if os.name == 'nt':
        for directory in (os.environ.get('OPENSLIDE_PATH', r'C:\OpenSlide\bin'),
                          str(Path(sys.prefix) / 'Library' / 'bin')):
            if Path(directory).is_dir():
                dll_handles.append(os.add_dll_directory(directory))

    import numpy as np
    import openslide
    from PIL import Image, ImageDraw
    import torch
    from config import config
    from tumor_detection import (
        configure_tumour_model, optimized_segment_tumour_on_thumbnail,
        optimized_segment_tumour_legacy_tta, save_legacy_tumor_artifacts,
    )

    logging.basicConfig(level=logging.INFO, format='%(message)s')
    config.USE_GPU_INFERENCE = torch.cuda.is_available()
    config.GPU_ID = args.gpu_id
    if config.USE_GPU_INFERENCE:
        torch.cuda.set_device(args.gpu_id)
    print('Reading the 1024-pixel slide thumbnail...', flush=True)
    with openslide.OpenSlide(str(args.image_path)) as slide:
        full_shape = (slide.dimensions[1], slide.dimensions[0])
        rgb = np.asarray(slide.get_thumbnail((1024, 1024)).convert('RGB'))
    output = args.output_dir / ('legacy_tta_comparison_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True, exist_ok=False)
    Image.fromarray(rgb).save(output / 'thumbnail.png')
    predictor = configure_tumour_model(args.model_dir)

    print('Running historical single-pass segmentation...', flush=True)
    start = time.perf_counter()
    # The thumbnail labels are independent of full_shape. Use thumbnail-sized
    # projections here to keep the original function's behavior without a WSI allocation.
    baseline = optimized_segment_tumour_on_thumbnail(rgb, predictor, rgb.shape[:2])[0]
    baseline_seconds = time.perf_counter() - start
    print('Running eight orientations sequentially...', flush=True)
    result = optimized_segment_tumour_legacy_tta(
        rgb, predictor, full_shape, create_projections=False,
    )
    qc = save_legacy_tumor_artifacts(str(output), args.image_path.stem, rgb, result, full_shape)
    np.save(output / 'legacy_single_labels.npy', baseline)

    panels = (
        ('Historical single pass', baseline > 0, 'legacy_single'),
        ('Consensus: at least 4 of 8, area filtered', result['consensus_mask'], 'consensus'),
        ('Sensitive union: at least 1 of 8', result['sensitive_mask'], 'sensitive'),
        ('Disagreement: 1 to 7 of 8', result['disagreement_mask'], 'disagreement'),
    )
    height, width = rgb.shape[:2]
    comparison = Image.new('RGB', (2 * width, 2 * (height + 32)), 'white')
    draw = ImageDraw.Draw(comparison)
    for index, (title, mask, filename) in enumerate(panels):
        image = Image.fromarray(_overlay(rgb, mask))
        image.save(output / f'{filename}.png')
        x, y = (index % 2) * width, (index // 2) * (height + 32)
        draw.text((x + 8, y + 9), title, fill='black')
        comparison.paste(image, (x, y + 32))
    comparison.save(output / 'comparison.png')
    views_dir = output / 'aligned_views'
    views_dir.mkdir()
    for name, mask in result['per_view_masks'].items():
        Image.fromarray(_overlay(rgb, mask)).save(views_dir / f'{name}.png')

    baseline_binary = baseline > 0
    stats = {
        'image_path': str(args.image_path.resolve()),
        'full_shape': list(full_shape),
        'thumbnail_shape': list(rgb.shape[:2]),
        'algorithm_version': result['algorithm_version'],
        'model_checkpoint': result.get('model_checkpoint'),
        'score_threshold': result.get('score_threshold'),
        'min_tumor_area_pixels': result['min_tumor_area_pixels'],
        'baseline_runtime_seconds': baseline_seconds,
        'baseline_includes_first_inference_warmup': True,
        'tta_runtime_seconds': result['runtime_seconds'],
        'view_seconds': result['view_seconds'],
        'baseline_positive_pixels': int(np.count_nonzero(baseline_binary)),
        'consensus_positive_pixels': qc['consensus_pixels'],
        'sensitive_positive_pixels': qc['sensitive_pixels'],
        'vote_histogram': qc['vote_histogram'],
        'baseline_vs_consensus': _overlap(baseline_binary, result['consensus_mask']),
        'baseline_vs_sensitive': _overlap(baseline_binary, result['sensitive_mask']),
        'reference_annotations_available': False,
        'overlap_metrics_are_accuracy_metrics': False,
        'level_0_masks_allocated': False,
    }
    (output / 'comparison_stats.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    print(json.dumps({'output_dir': str(output.resolve()), **stats}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
