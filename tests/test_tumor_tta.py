"""Eight-view geometry, fusion, exports and legacy resume regression checks."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

CODE_DIR = Path(__file__).resolve().parents[1] / 'code'
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from tumor_tta import TTA_VIEWS, predict_tumor_tta
from model_registry import TUMOR_PIPELINE_VERSIONS


def oriented(array, turns, reflected):
    rotated = np.rot90(array, turns, axes=(0, 1))
    return rotated[:, ::-1] if reflected else rotated


def test_rectangular_views_are_unique_contiguous_bgr_and_restore_pixel_locations():
    rgb = np.zeros((7, 11, 3), dtype=np.uint8)
    rgb[:, :, 0] = np.arange(11)
    rgb[:, :, 1] = np.arange(7)[:, None]
    rgb[:, :, 2] = 200
    seen = []

    def predict(view):
        assert view.flags.c_contiguous
        assert all(stride > 0 for stride in view.strides)
        seen.append(view.copy())
        # Derive the mask from image content, independently of the inverse transform.
        return (view[:, :, 2] >= 3) & (view[:, :, 1] >= 2)

    result = predict_tumor_tta(rgb, predict, min_area=1)
    expected = (rgb[:, :, 0] >= 3) & (rgb[:, :, 1] >= 2)
    assert len(seen) == 8
    assert len({(image.shape, image.tobytes()) for image in seen}) == 8
    for image, (name, turns, reflected) in zip(seen, TTA_VIEWS):
        assert np.array_equal(image, oriented(rgb[:, :, ::-1], turns, reflected))
        assert np.array_equal(result['per_view_masks'][name], expected)
    assert np.array_equal(result['vote_map'], expected.astype(np.uint8) * 8)
    assert np.array_equal(result['consensus_mask'], expected)
    assert not result['disagreement_mask'].any()


def scripted_masks():
    common = np.zeros((12, 17), dtype=bool)
    common[2:8, 3:9] = True
    three_votes = np.zeros_like(common)
    three_votes[2:6, 12:15] = True
    fragment = np.zeros_like(common)
    fragment[10, 1] = True
    masks = [fragment | (common if index < 4 else False) |
             (three_votes if index < 3 else False) for index in range(8)]
    return common, three_votes, fragment, masks


def test_four_votes_include_three_exclude_and_small_consensus_fragments_are_removed():
    common, low_support, fragment, masks = scripted_masks()
    predictions = iter(oriented(mask, turns, reflected)
                       for mask, (_, turns, reflected) in zip(masks, TTA_VIEWS))
    result = predict_tumor_tta(np.zeros((12, 17, 3), dtype=np.uint8),
                               lambda _view: next(predictions), min_area=4)
    assert np.array_equal(result['consensus_mask'], common)
    assert np.array_equal(result['sensitive_mask'], common | low_support | fragment)
    assert np.all(result['vote_map'][common] == 4)
    assert np.all(result['vote_map'][low_support] == 3)
    assert result['vote_map'][10, 1] == 8
    assert result['filtered_consensus_pixels'] == 1
    assert np.array_equal(result['disagreement_mask'], common | low_support)
    assert np.array_equal(result['uncertain_mask'], low_support | fragment)


def test_empty_predictions_and_shape_errors():
    rgb = np.zeros((5, 9, 3), dtype=np.uint8)
    result = predict_tumor_tta(rgb, lambda view: np.zeros(view.shape[:2], dtype=bool))
    assert not result['consensus_mask'].any()
    assert not result['sensitive_mask'].any()
    with pytest.raises(ValueError, match='expected'):
        predict_tumor_tta(rgb, lambda _view: np.zeros((9, 5), dtype=bool))


@pytest.fixture
def tumor(monkeypatch):
    pytest.importorskip('cv2')
    for name, module in {
        'detectron2.config': types.SimpleNamespace(get_cfg=None),
        'detectron2.engine': types.SimpleNamespace(DefaultPredictor=None),
        'image_processing': types.SimpleNamespace(CustomBatchPredictor=None),
        'system_utils': types.SimpleNamespace(memory_manager=None),
        'cupy': None,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location('_tta_test_tumor', CODE_DIR / 'tumor_detection.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.config, 'MIN_TUMOR_AREA_PIXELS', 1)
    return module


class Tensor:
    def __init__(self, array):
        self.array = array

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class Predictor:
    def __init__(self, masks):
        self.masks = iter(masks)
        self.calls = 0

    def __call__(self, images):
        assert len(images) == 1 and images[0].flags.c_contiguous
        self.calls += 1
        masks = next(self.masks)
        instances = type('Instances', (), {'__len__': lambda self: len(masks)})()
        instances.pred_masks = Tensor(masks)
        return [{'instances': instances}]


def repeat_predictor(mask):
    return Predictor([oriented(mask, turns, reflected)[None, ...]
                      for _, turns, reflected in TTA_VIEWS])


def test_wrapper_preserves_holes_deterministic_ids_and_projects_directly(tumor):
    mask = np.zeros((12, 17), dtype=bool)
    mask[1:7, 1:8] = True
    mask[3:5, 3:6] = False
    mask[8:11, 12:16] = True
    predictor = repeat_predictor(mask)
    result = tumor.optimized_segment_tumour_legacy_tta(
        np.zeros((12, 17, 3), dtype=np.uint8), predictor, (650, 1130),
    )
    labels = result['tumor_mask_thumbnail']
    assert predictor.calls == 8
    assert result['num_tumors'] == 2
    assert labels[1, 1] == 1 and labels[8, 12] == 2
    assert not labels[3:5, 3:6].any()
    assert result['tumor_areas'] == [36, 12]
    for key, shape in (('tumor_mask_fullres', (650, 1130)), ('tumor_mask_analysis', (4, 7))):
        ys = np.arange(shape[0]) * mask.shape[0] // shape[0]
        xs = np.arange(shape[1]) * mask.shape[1] // shape[1]
        assert np.array_equal(result[key], labels[ys[:, None], xs])


def test_per_detection_area_filter_runs_before_votes(tumor, monkeypatch):
    monkeypatch.setattr(tumor.config, 'MIN_TUMOR_AREA_PIXELS', 4)
    big = np.zeros((8, 12), dtype=bool)
    big[2:5, 2:5] = True
    tiny = np.zeros_like(big)
    tiny[6, 10] = True
    predictor = Predictor([
        np.stack([oriented(big, turns, reflected), oriented(tiny, turns, reflected)])
        for _, turns, reflected in TTA_VIEWS
    ])
    result = tumor.optimized_segment_tumour_legacy_tta(
        np.zeros((8, 12, 3), dtype=np.uint8), predictor, (800, 1200), create_projections=False,
    )
    assert np.array_equal(result['consensus_mask'], big)
    assert not result['sensitive_mask'][6, 10]
    assert result['tumor_mask_analysis'] is None and result['tumor_mask_fullres'] is None


@pytest.mark.parametrize('policy', ['consensus', 'sensitive'])
def test_selected_masks_and_artifact_provenance(tumor, tmp_path, policy):
    common, low_support, fragment, masks = scripted_masks()
    predictor = Predictor([oriented(mask, turns, reflected)[None, ...]
                           for mask, (_, turns, reflected) in zip(masks, TTA_VIEWS)])
    rgb = np.zeros((12, 17, 3), dtype=np.uint8)
    result = tumor.optimized_segment_tumour_legacy_tta(
        rgb, predictor, (1200, 1700), mask_policy=policy, create_projections=False,
    )
    assert np.array_equal(result['tumor_mask_thumbnail'] > 0, result[f'{policy}_mask'])
    qc = tumor.save_legacy_tumor_artifacts(str(tmp_path), 'slide', rgb, result, (1200, 1700), policy)
    assert qc['source'] == f'legacy_tta_{policy}'
    assert qc['view_count'] == 8
    assert qc['algorithm_version'] == TUMOR_PIPELINE_VERSIONS['legacy']
    assert qc['input_color_order'] == 'BGR'
    assert sum(qc['vote_histogram']) == 12 * 17
    with np.load(tmp_path / 'slide_tumor_vote_map.npz') as archive:
        assert all(name in archive for name, _, _ in TTA_VIEWS)
        assert np.array_equal(archive['selected_labels'], result['tumor_mask_thumbnail'])
        assert 'disagreement_mask' in archive
    document = json.loads((tmp_path / 'slide_tumor_consensus.geojson').read_text())
    assert document['features']
    for feature in document['features']:
        for ring in feature['geometry']['coordinates']:
            assert all(0 <= x < 1700 and 0 <= y < 1200 for x, y in ring)
    assert (tmp_path / 'slide_tumor_review_overlay.png').is_file()


@pytest.mark.parametrize('pipeline', list(TUMOR_PIPELINE_VERSIONS))
def test_cli_pipeline_and_version(pipeline, monkeypatch):
    from argument_parser import parse_arguments
    monkeypatch.setattr(sys, 'argv', ['adifind', 'slide.svs', '--tumor_pipeline', pipeline])
    args = parse_arguments()
    assert args.tumor_pipeline == pipeline
    assert args.tumor_algorithm_version == TUMOR_PIPELINE_VERSIONS[pipeline]


@pytest.mark.parametrize('version,expected', [(None, 'legacy_single'),
                                            (TUMOR_PIPELINE_VERSIONS['legacy'], 'legacy')])
def test_resume_preserves_old_or_new_method(version, expected):
    from main import _apply_saved_batch_args
    args = types.SimpleNamespace(tumor_pipeline='legacy', tumor_algorithm_version=None,
                                 extended_properties=True, resume_batch='state.json')
    saved = {'tumor_pipeline': 'legacy', 'extended_properties': False}
    if version:
        saved['tumor_algorithm_version'] = version
    _apply_saved_batch_args(args, saved)
    assert args.tumor_pipeline == expected
    assert args.tumor_algorithm_version == TUMOR_PIPELINE_VERSIONS[expected]
    assert args.extended_properties and args.resume_batch == 'state.json'


def test_resume_rejects_unknown_algorithm_version():
    from main import _apply_saved_batch_args
    args = types.SimpleNamespace(tumor_pipeline='legacy', tumor_algorithm_version=None,
                                 extended_properties=False)
    with pytest.raises(ValueError, match='unsupported tumor algorithm'):
        _apply_saved_batch_args(args, {'tumor_pipeline': 'legacy', 'tumor_algorithm_version': 'future'})


@pytest.mark.parametrize('pipeline', ['legacy', 'interim_ensemble'])
def test_sensitive_policy_accepted_for_voting_pipelines(pipeline, monkeypatch, tmp_path):
    from argument_parser import parse_arguments, validate_inputs
    slide = tmp_path / 'slide.svs'
    slide.touch()
    monkeypatch.setattr(sys, 'argv', ['adifind', str(slide), '--tumor_segmentation',
                                     '--tumor_pipeline', pipeline, '--tumor_mask_policy', 'sensitive'])
    validate_inputs(parse_arguments())


@pytest.mark.parametrize('pipeline', list(TUMOR_PIPELINE_VERSIONS))
def test_new_batch_snapshot_records_method_even_for_programmatic_args(tmp_path, pipeline):
    from batch_processing import BatchProcessor
    processor = BatchProcessor.__new__(BatchProcessor)
    processor.args = types.SimpleNamespace(tumor_pipeline=pipeline)
    processor.batch_id = 'test'
    processor.image_files = []
    processor.base_output_dir = str(tmp_path)
    processor.summary_dir = str(tmp_path)
    state = processor._initialize_new_batch(processor.args)
    assert state.args_snapshot['tumor_algorithm_version'] == TUMOR_PIPELINE_VERSIONS[pipeline]
    assert state.config_snapshot['TUMOR_ALGORITHM_VERSION'] == TUMOR_PIPELINE_VERSIONS[pipeline]
    assert state.config_snapshot['TUMOR_PIPELINE'] == pipeline


def test_fused_labels_drive_closest_ids_and_signed_distances(tumor, monkeypatch):
    monkeypatch.setattr(tumor.config, 'MIN_TUMOR_PIXELS_FOR_DISTANCE', 1)
    monkeypatch.setattr(tumor.config, 'USE_CUPY', False)
    mask = np.zeros((12, 17), dtype=bool)
    mask[1:7, 1:8] = True
    mask[8:11, 12:16] = True
    result = tumor.optimized_segment_tumour_legacy_tta(
        np.zeros((12, 17, 3), dtype=np.uint8), repeat_predictor(mask),
        (24, 34), create_projections=False,
    )
    cells = np.zeros((24, 34), dtype=np.uint32)
    cells[6:8, 6:8] = 1
    cells[6, 18] = 65537
    cells[20, 32] = 70000
    distances, ids, signed = tumor.optimized_compute_adipocyte_distance_metrics(
        {1: 4, 65537: 1, 70000: 1}, cells, result['tumor_mask_thumbnail'],
        .5, cells.shape, return_signed_edge_distances=True,
    )
    assert ids == {1: 1, 65537: 1, 70000: 2}
    assert distances[1] == 0 and distances[65537] > 0 and distances[70000] > 0
    assert signed[1] < 0 and signed[65537] > 0 and signed[70000] > 0
