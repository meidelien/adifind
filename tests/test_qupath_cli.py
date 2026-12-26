"""CLI opt-in, configuration isolation and resume behavior for QuPath tumors."""

import copy
import sys
from pathlib import Path

import pytest

CODE = Path(__file__).resolve().parents[1] / 'code'
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from argument_parser import parse_arguments, validate_inputs
from config import config
from configuration_manager import update_config_from_args


@pytest.fixture(autouse=True)
def restore_config():
    snapshot = copy.deepcopy(vars(config))
    yield
    vars(config).clear()
    vars(config).update(snapshot)


def arguments(monkeypatch, tmp_path, *flags):
    path = tmp_path / 'slide.svs'
    path.touch()
    monkeypatch.setattr(sys, 'argv', ['adifind', str(path), *flags])
    return parse_arguments()


def test_tumor_export_defaults_off_and_does_not_leak_between_runs(monkeypatch, tmp_path):
    args = arguments(monkeypatch, tmp_path, '--tumor_segmentation', '--include_tumor_in_qupath')
    validate_inputs(args)
    update_config_from_args(args)
    assert config.INCLUDE_TUMOR_IN_QUPATH is True
    args = arguments(monkeypatch, tmp_path)
    assert args.include_tumor_in_qupath is False
    update_config_from_args(args)
    assert config.INCLUDE_TUMOR_IN_QUPATH is False
    assert config.ENABLE_TUMOR_SEGMENTATION is False


def test_tumor_export_requires_explicit_tumor_workflow(monkeypatch, tmp_path):
    args = arguments(monkeypatch, tmp_path, '--include_tumor_in_qupath')
    with pytest.raises(ValueError, match='--include_tumor_in_qupath requires'):
        validate_inputs(args)


@pytest.mark.parametrize('workflow', ['model', 'manual', 'reviewed'])
def test_all_tumor_workflows_allow_opt_in(monkeypatch, tmp_path, workflow):
    flags = ['--include_tumor_in_qupath']
    if workflow == 'model':
        flags += ['--tumor_segmentation']
    elif workflow == 'manual':
        flags += ['--tumor_pipeline', 'manual']
    else:
        source = tmp_path / 'source.geojson'
        source.write_text('{}')
        flags += ['--tumor_annotations', str(source)]
    args = arguments(monkeypatch, tmp_path, *flags)
    validate_inputs(args)
    update_config_from_args(args)
    assert config.INCLUDE_TUMOR_IN_QUPATH and config.ENABLE_TUMOR_SEGMENTATION


def test_skip_qupath_export_wins_over_tumor_inclusion(monkeypatch, tmp_path):
    import main

    args = arguments(monkeypatch, tmp_path, '--tumor_segmentation',
                     '--include_tumor_in_qupath', '--skip_qupath_annotation')
    validate_inputs(args)
    update_config_from_args(args)
    monkeypatch.setattr(main, 'export_qupath_annotations', lambda *a, **kw: pytest.fail('Export is disabled'))
    assert main._maybe_export_qupath_geojson({}, None, str(tmp_path), 'slide', {},
                                           include_tumor=True) is False


@pytest.mark.parametrize('saved,current,expected', [(True, False, True), (False, True, True),
                                                   (False, False, False), (None, False, False)])
def test_resume_retains_saved_choice_and_allows_explicit_opt_in(
        monkeypatch, tmp_path, saved, current, expected):
    import main

    args = arguments(monkeypatch, tmp_path, *(['--include_tumor_in_qupath'] if current else []))
    saved_args = {'tumor_pipeline': 'legacy', 'tumor_algorithm_version': args.tumor_algorithm_version}
    if saved is not None:
        saved_args['include_tumor_in_qupath'] = saved
    main._apply_saved_batch_args(args, saved_args)
    assert args.include_tumor_in_qupath is expected


def test_main_forwards_csv_rows_and_tumor_opt_in(monkeypatch):
    import main

    monkeypatch.setattr(config, 'ENABLE_QUPATH_EXPORT', True)
    monkeypatch.setattr(config, 'SAVE_QUPATH_GEOJSON', True)
    calls = []
    monkeypatch.setattr(main, 'export_qupath_annotations', lambda *a, **kw: calls.append(kw))
    rows, features = {7: {'Adipocyte_ID': 7}}, iter(())
    assert main._maybe_export_qupath_geojson({}, None, 'unused', 'slide', {},
        measurement_rows=rows, tumor_features=features, include_tumor=True)
    assert calls == [{'measurement_rows': rows, 'tumor_features': features, 'include_tumor': True}]
