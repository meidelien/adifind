"""Manual geometry, durable decisions, runtime routing and Qt event regressions."""
import copy
import csv
import json
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[1] / 'code'
sys.path.insert(0, str(CODE)) if str(CODE) not in sys.path else None
import manual_tumor as manual


@pytest.fixture(autouse=True)
def restore_config():
    from config import config
    snapshot = copy.deepcopy(vars(config))
    yield
    vars(config).clear()
    vars(config).update(snapshot)


def rectangle(x, y, w, h):
    return [[x, y], [x+w, y], [x+w, y+h], [x, y+h]]


@pytest.fixture
def scene(tmp_path):
    path = tmp_path / 'rectangular.svs'
    path.write_bytes(b'test slide identity')
    identity = manual.slide_identity(path, (800, 1600))
    regions = [dict(outer=rectangle(100, 100, 600, 500), holes=[rectangle(200, 200, 200, 200)]),
               dict(outer=rectangle(1000, 200, 400, 400), holes=[])]
    return path, identity, regions


def test_rectangular_grid_holes_ids_and_roundtrip(scene, tmp_path):
    _, identity, regions = scene
    grid = (200, 400)
    labels = manual.rasterize_regions(regions, (800, 1600), grid)
    assert labels.dtype == np.uint16
    assert labels[30, 30] == 1
    assert labels[75, 75] == 0
    assert labels[75, 300] == 2
    assert set(np.unique(labels)) == {0, 1, 2}
    doc = manual.make_geojson(regions, identity, grid)
    assert [f['id'] for f in doc['features']] == ['T1', 'T2']
    assert doc['features'][0]['geometry']['coordinates'][0][0] == [100., 100.]
    path = tmp_path / 'native.geojson'
    manual.atomic_json(path, doc)
    result = manual.read_annotations(path, identity, (10, 10))
    assert result['grid_shape'] == grid  # Native imports retain drawing detail.
    assert result['source'] == 'manual_drawn' and result['qc_status'] == 'user_defined'
    np.testing.assert_array_equal(result['labels'], labels)
    _, _, compact, count, areas, centers = manual.analysis_result(result)
    assert compact is result['labels'] and count == 2
    assert areas[0] == 151*126 - 51*51
    assert centers[1] == (300., 100.)


@pytest.mark.parametrize('regions,match', [
    ([dict(outer=[[10, 10], [100, 100], [10, 100], [100, 10]], holes=[])], 'self-intersects'),
    ([dict(outer=rectangle(-1, 10, 100, 100), holes=[])], 'inside the image'),
    ([dict(outer=rectangle(10, 10, 100, 100), holes=[]),
      dict(outer=rectangle(50, 50, 100, 100), holes=[])], 'overlap'),
    ([dict(outer=rectangle(10, 10, 100, 100), holes=[rectangle(5, 5, 40, 40)])], 'strictly inside'),
    ([dict(outer=rectangle(10, 10, 100, 100), holes=[rectangle(20, 20, 40, 40), rectangle(30, 30, 10, 10)])], 'holes must not'),
    ([dict(outer=rectangle(12, 12, .01, .01), holes=[])], 'disappears'),
    ([], 'at least one'),
])
def test_invalid_geometry_rejected(regions, match):
    with pytest.raises(ValueError, match=match):
        manual.rasterize_regions(regions, (800, 1600), (200, 400))


def test_atomic_accepted_skip_decisions_and_slide_mismatch(scene, tmp_path):
    path, identity, regions = scene
    accepted = manual.save_decision(tmp_path, path.stem, identity, (200, 400), regions,
                                    np.zeros((200, 400, 3), np.uint8))
    reused = manual.load_decision(tmp_path, path.stem, identity)
    np.testing.assert_array_equal(accepted['labels'], reused['labels'])
    paths = manual.decision_paths(tmp_path, path.stem)
    assert all(p.is_file() for p in paths.values())
    with np.load(paths['mask']) as archive:
        np.testing.assert_array_equal(archive['labels'], accepted['labels'])
    assert not list(tmp_path.glob('*.tmp'))
    with pytest.raises(ValueError, match='changed slide'):
        manual.load_decision(tmp_path, path.stem, dict(identity, size_bytes=999))
    manual.save_decision(tmp_path, 'skip', identity, (200, 400))
    assert manual.load_decision(tmp_path, 'skip', identity)['source'] == 'manual_skipped'
    paths['annotation'].write_text('{}')
    with pytest.raises(ValueError, match='changed after acceptance'):
        manual.load_decision(tmp_path, path.stem, identity)


def test_interruption_does_not_commit_a_decision(scene, tmp_path, monkeypatch):
    path, identity, regions = scene
    original = manual.atomic_json
    def interrupt(target, value):
        if str(target).endswith('_state.json'):
            raise OSError('simulated interruption')
        original(target, value)
    monkeypatch.setattr(manual, 'atomic_json', interrupt)
    with pytest.raises(OSError):
        manual.save_decision(tmp_path, path.stem, identity, (200, 400), regions)
    assert manual.load_decision(tmp_path, path.stem, identity) is None


def test_cancel_then_accept_and_reuse_without_gui(scene, tmp_path, monkeypatch):
    import roi_guidance
    path, identity, regions = scene
    second = tmp_path / 'second.svs'
    second.write_bytes(b'other slide')
    handler = SimpleNamespace(height=800, width=1600)
    monkeypatch.setattr(roi_guidance, '_build_thumbnail', lambda *a: (np.zeros((200, 400, 3), np.uint8), .25, .25))
    calls = []
    def editor(image, slide, grid, **kwargs):
        calls.append(slide['name'])
        return None if len(calls) == 1 else regions
    first, _ = manual.prepare_manual_annotation(handler, path, tmp_path/'out', 400, editor=editor)
    next_slide, _ = manual.prepare_manual_annotation(handler, second, tmp_path/'out', 400, editor=editor)
    assert first['source'] == 'manual_skipped'
    assert next_slide['source'] == 'manual_drawn'
    def forbidden(*args, **kwargs):
        pytest.fail('A completed decision must not reopen the editor')
    assert manual.prepare_manual_annotation(handler, path, tmp_path/'out', 400, editor=forbidden)[0]['outcome'] == 'skipped'
    assert manual.prepare_manual_annotation(handler, second, tmp_path/'out', 4096, editor=forbidden)[0]['labels'].shape == (200, 400)
    assert calls == [path.name, second.name]


def test_headless_import_without_qt_and_no_level0_allocation(scene, tmp_path, monkeypatch):
    import roi_guidance
    path, identity, regions = scene
    annotation = tmp_path/'native.geojson'
    manual.atomic_json(annotation, manual.make_geojson(regions, identity, (200, 400)))
    monkeypatch.setitem(sys.modules, 'PySide6', None)
    monkeypatch.setitem(sys.modules, 'tumor_annotation_editor', None)
    monkeypatch.setattr(roi_guidance, '_build_thumbnail', lambda *a: (np.zeros((200, 400, 3), np.uint8), .25, .25))
    decision, _ = manual.prepare_manual_annotation(SimpleNamespace(height=800, width=1600),
        path, tmp_path/'headless', annotation_path=annotation)
    assert manual.analysis_result(decision)[2].shape == (200, 400)
    assert manual.decision_paths(tmp_path/'headless', path.stem)['state'].is_file()


def test_headless_interactive_error(monkeypatch):
    import tumor_annotation_editor
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    with pytest.raises(RuntimeError, match='requires a GUI display'):
        tumor_annotation_editor.draw_tumor_boundaries(None, {}, (20, 20))


@pytest.fixture
def qt(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    pytest.importorskip('PySide6')
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    return app


@pytest.fixture
def dialog(qt, scene):
    from tumor_annotation_editor import editor_classes
    _, identity, _ = scene
    Dialog, _ = editor_classes()
    window = Dialog(np.full((400, 800, 3), 230, np.uint8), identity, (400, 800), (1, 2))
    window.show()
    qt.processEvents()
    yield window
    window.hide()
    window.deleteLater()
    qt.processEvents()


def drag(dialog, start, end, points=()):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtTest import QTest
    view = dialog.view
    viewport = view.viewport()
    def pixel(point):
        return view.mapFromScene(QPointF(*point))
    QTest.mousePress(viewport, Qt.LeftButton, pos=pixel(start))
    for point in points:
        QTest.mouseMove(viewport, pixel(point))
    QTest.mouseMove(viewport, pixel(end))
    QTest.mouseRelease(viewport, Qt.LeftButton, pos=pixel(end))


@pytest.mark.parametrize('tool', ['rect', 'ellipse', 'freehand', 'polygon'])
def test_qt_draw_tools_undo_redo_and_delete(dialog, qt, tool):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtTest import QTest
    QTest.mouseClick(dialog.tool_buttons[tool], Qt.LeftButton)
    if tool == 'polygon':
        for point in [(80, 80), (250, 80), (250, 260)]:
            QTest.mouseClick(dialog.view.viewport(), Qt.LeftButton, pos=dialog.view.mapFromScene(QPointF(*point)))
        QTest.mouseDClick(dialog.view.viewport(), Qt.LeftButton, pos=dialog.view.mapFromScene(QPointF(80, 260)))
    else:
        drag(dialog, (80, 80), (80, 80) if tool == 'freehand' else (250, 260),
             [(250, 80), (250, 260), (80, 260)] if tool == 'freehand' else ())
    assert dialog.has_draft() and not dialog.regions
    QTest.mouseClick(dialog.finish_button, Qt.LeftButton)
    assert len(dialog.regions) == 1, dialog.status.text()
    original = copy.deepcopy(dialog.regions)
    QTest.mouseClick(dialog.undo_button, Qt.LeftButton)
    assert not dialog.regions and not dialog.accept_button.isEnabled()
    QTest.mouseClick(dialog.redo_button, Qt.LeftButton)
    assert dialog.regions == original
    dialog.select_region(0)
    QTest.mouseClick(dialog.delete_button, Qt.LeftButton)
    assert not dialog.regions
    dialog.undo()
    assert dialog.regions == original


def test_qt_holes_vertex_edits_selection_invalid_and_roundtrip(dialog, qt, tmp_path):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtTest import QTest
    dialog.set_tool('rect')
    drag(dialog, (80, 80), (300, 300))
    assert dialog.finish_draft()
    dialog.hole_mode.setChecked(True)
    drag(dialog, (140, 140), (200, 200))
    assert dialog.finish_draft()
    assert len(dialog.regions[0]['holes']) == 1
    dialog.hole_mode.setChecked(False)
    dialog.set_tool('select')
    QTest.mouseClick(dialog.view.viewport(), Qt.LeftButton, pos=dialog.view.mapFromScene(QPointF(100, 100)))
    assert dialog.selected == 0
    old = copy.deepcopy(dialog.regions)
    drag(dialog, (80, 80), (60, 70))
    assert dialog.regions != old
    dialog.undo()
    assert dialog.regions == old
    dialog.redo()
    dialog.select_region(0)
    edited = copy.deepcopy(dialog.regions)
    # Moving an outer corner into its hole is rejected, preserving the document.
    drag(dialog, (60, 70), (250, 250))
    assert dialog.regions == edited
    assert dialog.last_error
    dialog.show_fill.setChecked(False)
    dialog.select_region(0)
    QTest.mouseClick(dialog.delete_hole_button, Qt.LeftButton)
    assert not dialog.regions[0]['holes']
    dialog.undo()
    assert len(dialog.regions[0]['holes']) == 1
    filename = tmp_path/'revision.geojson'
    dialog.save_file(filename)
    dialog.delete_region()  # undo clears selection; explicitly select for deletion
    dialog.select_region(0)
    dialog.delete_region()
    dialog.load_file(filename)
    assert len(dialog.regions) == 1 and len(dialog.regions[0]['holes']) == 1
    dialog.accept_boundaries()
    assert dialog.accepted_regions == dialog.regions


def test_qt_bounds_clamping_and_invalid_drawing_feedback(dialog):
    dialog.set_tool('rect')
    drag(dialog, (80, 80), (-20, -20))
    assert dialog.finish_draft()
    assert len(dialog.regions) == 1
    assert min(min(p) for p in dialog.regions[0]['outer']) == 0
    before = copy.deepcopy(dialog.regions)
    drag(dialog, (20, 20), (100, 100))
    assert not dialog.finish_draft()
    assert dialog.regions == before
    assert 'overlap' in dialog.status.text()


def test_qt_cancel_and_window_close_confirm_unsaved_edits(dialog, monkeypatch):
    from PySide6.QtGui import QCloseEvent
    from PySide6.QtWidgets import QMessageBox
    dialog.set_tool('rect')
    drag(dialog, (50, 50), (200, 200))
    responses = []
    def cancel(*args):
        responses.append(1)
        return QMessageBox.Cancel
    monkeypatch.setattr(QMessageBox, 'question', cancel)
    event = QCloseEvent()
    dialog.closeEvent(event)
    assert not event.isAccepted() and len(responses) == 1
    monkeypatch.setattr(QMessageBox, 'question', lambda *a: QMessageBox.Discard)
    dialog.reject()
    assert dialog.accepted_regions is None


def test_manual_cli_config_and_versions(tmp_path, monkeypatch):
    from argument_parser import parse_arguments, validate_inputs
    from configuration_manager import update_config_from_args
    from config import config
    from main import _apply_saved_batch_args
    path = tmp_path/'slide.png'
    path.write_bytes(b'x')
    monkeypatch.setattr(sys, 'argv', ['adifind', str(path), '--tumor_pipeline', 'manual'])
    args = parse_arguments()
    validate_inputs(args)
    update_config_from_args(args)
    assert config.ENABLE_TUMOR_SEGMENTATION
    assert args.tumor_algorithm_version == 'manual_polygon_v1'
    assert args.tumor_manual_max_dim == 4096
    args.tumor_manual_max_dim = 128
    with pytest.raises(ValueError, match='256 and 16384'):
        validate_inputs(args)
    args.tumor_manual_max_dim = 4096
    args.tumor_annotations = str(path)
    with pytest.raises(ValueError, match='use Load'):
        validate_inputs(args)


def test_desktop_source_cli_and_session_paths(qt, tmp_path, monkeypatch):
    from PySide6 import QtCore
    from adifind_desktop import RunConfig, build_cli_argv, MainWindow
    cli = build_cli_argv(RunConfig(enable_tumor=True, tumor_source='manual', tumor_manual_max_dim=8192))
    assert cli[cli.index('--tumor_pipeline')+1] == 'manual'
    assert cli[cli.index('--tumor_manual_max_dim')+1] == '8192'
    cli = build_cli_argv(RunConfig(enable_tumor=True, tumor_source='file', tumor_annotations='test.geojson'))
    assert '--tumor_annotations' in cli and '--tumor_pipeline' not in cli
    QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat, QtCore.QSettings.UserScope, str(tmp_path))
    settings_class = QtCore.QSettings
    class IniSettings(settings_class):
        def __init__(self, organization, application):
            super().__init__(settings_class.IniFormat, settings_class.UserScope, organization, application)
    monkeypatch.setattr(QtCore, 'QSettings', IniSettings)
    win = MainWindow()
    try:
        assert win.cmbTumorSource.currentData() == 'automatic'
        win.cbTumor.setChecked(True)
        win.cmbTumorSource.setCurrentIndex(1)
        assert win._collect_cfg().tumor_source == 'manual'
        win.leTumorAnnotations.setText('old_slide.geojson')
        win.leInput.setText('another_slide.svs')
        assert not win.leTumorAnnotations.text()
        win.leTumorAnnotations.setText('session_only.geojson')
        win._save_settings()
        assert not QtCore.QSettings('adi', 'adifind_desktop').contains('tumor_annotations')
        win._set_resume_mode(True)
        assert not win.cmbTumorSource.isEnabled()
    finally:
        win.hide()
        win.deleteLater()
        QtCore.QSettings('adi', 'adifind_desktop').clear()
        qt.processEvents()


@pytest.fixture
def tumor_backend(monkeypatch):
    """Keep inference dependencies out of model-free orchestration tests."""
    for name, module in {
        'detectron2.config': SimpleNamespace(get_cfg=None),
        'detectron2.engine': SimpleNamespace(DefaultPredictor=None),
        'image_processing': SimpleNamespace(CustomBatchPredictor=None),
        'system_utils': SimpleNamespace(memory_manager=None),
        'cupy': None,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location('tumor_detection', CODE / 'tumor_detection.py')
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'tumor_detection', module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def runtime(monkeypatch, scene, tumor_backend):
    """Run the real orchestration/geometry/export with synthetic adipocyte results."""
    import main
    import roi_guidance
    tumor_detection = tumor_backend
    import visualization
    from config import config
    from PIL import Image
    path, identity, regions = scene
    events = []
    class Handler:
        width, height, is_slide = 1600, 800, True
        def __init__(self, _):
            self.slide = SimpleNamespace(properties={'openslide.mpp-x': '.5', 'openslide.mpp-y': '.75'},
                level_dimensions=[(1600, 800)],
                get_thumbnail=lambda _: Image.fromarray(np.zeros((200, 400, 3), np.uint8)))
        def close(self):
            events.append('closed')
    def forbidden(*args, **kwargs):
        pytest.fail('Manual tumor mode must never download/configure/infer a tumor model')
    import model_downloader
    monkeypatch.setattr(model_downloader, 'ensure_model', forbidden)
    for name in ('configure_tumour_model', 'optimized_segment_tumour_on_thumbnail',
                 'optimized_segment_tumour_legacy_tta', 'optimized_segment_tumour_interim_ensemble'):
        monkeypatch.setattr(tumor_detection, name, forbidden)
    monkeypatch.setattr(main, '_load_runtime_dependencies', lambda: None)
    monkeypatch.setattr(main, 'export_results_csv', visualization.export_results_csv)
    monkeypatch.setattr(main, 'ImageHandler', Handler)
    monkeypatch.setattr(main, 'get_mpp', lambda _: .5)
    monkeypatch.setattr(main, 'calculate_optimal_window_params', lambda *a: ((256, 256), (256, 256)))
    monkeypatch.setattr(main, 'log_resource_snapshot', lambda *a: None)
    monkeypatch.setattr(main, 'monitor', SimpleNamespace(log_gpu_status=lambda *a: None))
    monkeypatch.setattr(main, 'configure_adipocyte_model', lambda: events.append('adipocyte_model'))
    monkeypatch.setattr(main, 'flush_gpu_memory', lambda: None)
    monkeypatch.setattr(main, 'generate_sliding_windows', lambda *a: [(0, 0)])
    monkeypatch.setattr(main, 'get_last_execution_diagnostics', lambda: {})
    monkeypatch.setattr(main, 'glob', SimpleNamespace(glob=lambda *a: []))
    monkeypatch.setattr(main, 'calculate_area_statistics', lambda *a: ([], 0, 0))
    monkeypatch.setattr(main, 'calculate_distance_statistics', lambda *a: None)
    monkeypatch.setattr(main, 'export_qupath_annotations', visualization.export_qupath_annotations)
    monkeypatch.setattr(main, '_should_run_annotated_image_phase', lambda: True)
    cells = np.zeros((800, 1600), np.uint32)
    properties = {}
    for aid, (x, y) in enumerate([(500, 450), (280, 280), (900, 450)], 1):
        cells[y:y+2, x:x+2] = aid
        properties[aid] = dict(area=4, centroid_x=x+.5, centroid_y=y+.5, bbox=(y, x, y+2, x+2))
    monkeypatch.setattr(main, 'process_all_windows', lambda **k: (cells, {1: 4, 2: 4, 3: 4},
        [1, 2, 3], [], [], properties, None))
    monkeypatch.setattr(main, 'process_selected_windows_threaded', main.process_all_windows)
    monkeypatch.setattr(roi_guidance, '_build_thumbnail', lambda *a: (np.zeros((200, 400, 3), np.uint8), .25, .25))
    overlays = []
    def overlay(*a, **k):
        overlays.append((a[5], k['tumor_centroids'], k['thumbnail_size']))
        return {}
    monkeypatch.setattr(main, 'annotate_image_with_adipocytes', overlay)
    monkeypatch.setattr(tumor_detection, 'save_tumor_thumbnail_overlay', lambda *a: None)
    for key, value in dict(ENABLE_TUMOR_SEGMENTATION=True, TUMOR_PIPELINE='manual', TUMOR_ANNOTATIONS=None,
                           ENABLE_TISSUE_GUIDANCE=False, USE_CUPY=False, SAVE_UNPROCESSED_IMAGE=False,
                           SAVE_POSTPROCESSED_IMAGE=False, SAVE_DISTANCE_COLORED_IMAGE=False).items():
        monkeypatch.setattr(config, key, value)
    return main, events, overlays


def test_runtime_cancel_one_slide_accept_next_no_models(runtime, scene, tmp_path, monkeypatch):
    import tumor_annotation_editor
    main, events, overlays = runtime
    path, _, regions = scene
    calls = []
    def editor(*a, **k):
        events.append('editor')
        calls.append(1)
        return None if len(calls) == 1 else regions
    monkeypatch.setattr(tumor_annotation_editor, 'draw_tumor_boundaries', editor)
    args = SimpleNamespace(output_dir=str(tmp_path), window_size=[256, 256], stride=[256, 256],
                           tumor_manual_max_dim=400, roi_freehand=False)
    skipped = main.process_single_image(str(path), args, str(tmp_path/'skip_run'))
    assert skipped['total_adipocytes'] == 3 and skipped['tumor_mask_source'] == 'manual_skipped'
    assert events.index('editor') < events.index('adipocyte_model')
    assert overlays[-1][0] is None
    csv_path = next((tmp_path/'skip_run').glob('*adipocyte_information*.csv'))
    row = next(csv.DictReader(csv_path.open()))
    assert row['Tumour_Mask_Source'] == 'manual_skipped'
    assert 'Distance_To_Closest_Tumour' not in row and 'Signed_Distance_To_Tumour_Edge' not in row
    accepted = main.process_single_image(str(path), args, str(tmp_path/'accept_run'))
    assert accepted['total_adipocytes'] == 3 and accepted['num_tumors'] == 2
    assert accepted['tumor_mask_source'] == 'manual_drawn'
    assert overlays[-1][0].shape == (200, 400)
    assert overlays[-1][2] == (400, 200)
    tumor_rows = list(csv.DictReader((tmp_path/'accept_run'/f'{path.stem}_tumor_results.csv').open()))
    assert float(tumor_rows[1]['centroid_x']) == 1200
    assert float(tumor_rows[1]['centroid_y']) == 400
    assert float(tumor_rows[1]['area_pixels']) == 101*101*16
    assert float(tumor_rows[1]['area_um2']) == pytest.approx(101*101*16*.5*.75)
    assert tumor_rows[1]['tumor_id'] == '2'
    adipocyte_rows = list(csv.DictReader(next((tmp_path/'accept_run').glob('*adipocyte_information*.csv')).open()))
    assert [r['Closest_Tumour_ID'] for r in adipocyte_rows] == ['1', '1', '2']
    assert float(adipocyte_rows[0]['Signed_Distance_To_Tumour_Edge']) < 0
    assert float(adipocyte_rows[1]['Signed_Distance_To_Tumour_Edge']) > 0  # Excluded hole.
    assert float(adipocyte_rows[2]['Distance_To_Closest_Tumour']) == 50  # Actual X scale.
    assert all('Grid_ID' in r for r in adipocyte_rows)
    assert args.output_dir == str(tmp_path)
    # Reprocessing either interrupted slide reuses its local decision.
    main.process_single_image(str(path), args, str(tmp_path/'skip_run'))
    main.process_single_image(str(path), args, str(tmp_path/'accept_run'))
    assert len(calls) == 2


def test_tiny_manual_region_bypasses_model_significance_threshold(monkeypatch, tumor_backend):
    tumor_detection = tumor_backend
    monkeypatch.setattr(tumor_detection.config, 'MIN_TUMOR_PIXELS_FOR_DISTANCE', 50)
    monkeypatch.setattr(tumor_detection.config, 'USE_CUPY', False)
    labels = np.zeros((10, 20), np.uint16)
    labels[5:7, 10:12] = 1
    cells = np.zeros((100, 200), np.uint32)
    cells[50, 80] = 3
    auto, _ = tumor_detection.optimized_compute_adipocyte_distance_metrics({3: 1}, cells, labels, .5, cells.shape)
    distances, ids, signed = tumor_detection.optimized_compute_adipocyte_distance_metrics(
        {3: 1}, cells, labels, .5, cells.shape, authoritative_mask=True, mpp_xy=(.5, .75),
        return_signed_edge_distances=True)
    assert auto == {3: -1}
    assert distances == {3: 10.} and ids == {3: 1} and signed[3] > 0


@pytest.mark.parametrize('with_cells', [True, False])
def test_runtime_qupath_tumor_opt_in_includes_separate_class_and_csv_distances(
        runtime, scene, tmp_path, monkeypatch, with_cells):
    import tumor_annotation_editor
    from config import config

    main, _, _ = runtime
    path, _, regions = scene
    monkeypatch.setattr(tumor_annotation_editor, 'draw_tumor_boundaries', lambda *a, **kw: regions)
    monkeypatch.setattr(config, 'INCLUDE_TUMOR_IN_QUPATH', True)
    monkeypatch.setattr(config, 'ENABLE_QUPATH_EXPORT', True)
    monkeypatch.setattr(config, 'SAVE_QUPATH_GEOJSON', True)
    monkeypatch.setattr(config, 'INCLUDE_MEASUREMENTS_IN_QUPATH', True)
    if not with_cells:
        monkeypatch.setattr(main, 'process_all_windows', lambda **kw: (
            np.zeros((800, 1600), np.uint32), {}, [], [], [], {}, None))
    output = tmp_path / 'combined_run'
    args = SimpleNamespace(output_dir=str(tmp_path), window_size=[256, 256], stride=[256, 256],
                           tumor_manual_max_dim=400, roi_freehand=False)
    result = main.process_single_image(str(path), args, str(output))
    assert result['num_tumors'] == 2
    assert result['total_adipocytes'] == (3 if with_cells else 0)
    features = json.loads((output / f'{path.stem}_qupath_annotations.geojson').read_text())['features']
    tumors = [f for f in features if f['properties']['classification']['name'] == 'Tumor']
    adipocytes = [f for f in features if f['properties']['classification']['name'] == 'Adipocyte']
    assert {f['properties']['tumor_id'] for f in tumors} == {1, 2}
    assert len(adipocytes) == (3 if with_cells else 0)
    if with_cells:
        rows = list(csv.DictReader((output / f'adipocyte_information_{path.stem}.csv').open()))
        by_id = {f['properties']['adipocyte_id']: f['properties'] for f in adipocytes}
        for row in rows:
            measurements = by_id[int(row['Adipocyte_ID'])]['measurements']
            assert measurements['Distance_To_Closest_Tumour'] == float(row['Distance_To_Closest_Tumour'])
            assert measurements['Signed_Distance_To_Tumour_Edge'] == float(row['Signed_Distance_To_Tumour_Edge'])


def test_batch_snapshots_and_old_new_version_resume(scene, tmp_path):
    from batch_processing import BatchProcessor
    from main import _apply_saved_batch_args
    path, _, _ = scene
    args = SimpleNamespace(tumor_pipeline='manual', tumor_algorithm_version=manual.VERSION,
                           tumor_manual_max_dim=8192, output_dir=str(tmp_path), include_tumor_in_qupath=True)
    processor = BatchProcessor(str(tmp_path/'batch'), [str(path)], args)
    assert processor.batch_state.args_snapshot['tumor_algorithm_version'] == manual.VERSION
    assert processor.batch_state.config_snapshot['TUMOR_ALGORITHM_VERSION'] == manual.VERSION
    assert processor.batch_state.args_snapshot['include_tumor_in_qupath'] is True
    assert processor.batch_state.config_snapshot['INCLUDE_TUMOR_IN_QUPATH'] is True
    resumed = SimpleNamespace(tumor_pipeline='legacy', tumor_algorithm_version='legacy_d4_v1',
                              tumor_manual_max_dim=4096)
    _apply_saved_batch_args(resumed, processor.batch_state.args_snapshot)
    assert resumed.tumor_pipeline == 'manual' and resumed.tumor_manual_max_dim == 8192
    _apply_saved_batch_args(resumed, {'tumor_pipeline': 'legacy'})
    assert resumed.tumor_pipeline == 'legacy_single'
    with pytest.raises(ValueError, match='unsupported tumor algorithm'):
        _apply_saved_batch_args(resumed, dict(tumor_pipeline='manual', tumor_algorithm_version='manual_future'))


def test_roi_file_format_and_manual_regions_are_independent(scene, tmp_path, monkeypatch):
    import roi_guidance
    _, _, regions = scene
    # Original adipocyte ROI JSON stays unchanged and works without Qt.
    original_json = {'polygons_full_res': [rectangle(0, 0, 800, 799)]}
    roi_file = tmp_path/'roi_polygon_fullres.json'
    roi_file.write_text(json.dumps(original_json))
    monkeypatch.setattr(roi_guidance, '_build_thumbnail', lambda *a: (np.zeros((200, 400, 3), np.uint8), .25, .25))
    roi_mask, sx, sy, polygons = roi_guidance.select_freehand_roi(
        SimpleNamespace(width=1600, height=800), load_polygon_file=str(roi_file))
    assert polygons == original_json['polygons_full_res']
    assert roi_mask[100, 100] == 1 and roi_mask[100, 300] == 0
    tumor = manual.rasterize_regions(regions, (800, 1600), (200, 400))
    assert tumor[100, 300] == 2  # Tumor outside the adipocyte ROI is preserved.
    windows = roi_guidance.filter_windows_by_roi([(0, 0), (1200, 0)], (200, 200), roi_mask, sx, sy)
    assert windows == [(0, 0)]


def test_original_roi_canvas_still_draws_and_undoes(qt):
    import roi_guidance
    from PySide6.QtCore import Qt, QPointF
    from PySide6.QtTest import QTest
    roi_guidance._ensure_qt_classes()
    window = roi_guidance._QT['ROIDialog'](np.zeros((200, 400, 3), np.uint8), .25, .25)
    window.show()
    qt.processEvents()
    try:
        window._set_tool('rect')
        drag(SimpleNamespace(view=window._view), (40, 40), (160, 140))
        assert len(window._polygons) == 1
        window._undo()
        assert not window._polygons
        window._redo()
        assert len(window._polygons) == 1
        window._on_accept()
        full = window.get_result()['full_res_polygons'][0]
        np.testing.assert_allclose(full[0], [160, 160], atol=4)
    finally:
        window.hide()
        window.deleteLater()
        qt.processEvents()


def test_qt_zoom_pan_and_vertex_order_ids(dialog, qt, scene):
    from PySide6.QtCore import Qt, QPoint, QPointF
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtTest import QTest
    _, _, regions = scene
    dialog.commit(regions)
    dialog.select_region(0)
    dialog.delete_region()
    doc = manual.make_geojson(dialog.regions, dialog.identity, dialog.grid_shape)
    assert [f['id'] for f in doc['features']] == ['T1']
    assert manual.rasterize_regions(dialog.regions, dialog.full_shape, dialog.grid_shape).max() == 1
    view = dialog.view
    scale = view.transform().m11()
    wheel = QWheelEvent(QPointF(200, 200), QPointF(200, 200), QPoint(), QPoint(0, 120),
                       Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
    qt.sendEvent(view.viewport(), wheel)
    assert view.transform().m11() > scale
    view.scale(4, 4)
    view.horizontalScrollBar().setValue(200)
    old = view.horizontalScrollBar().value()
    QTest.mousePress(view.viewport(), Qt.MiddleButton, pos=QPoint(150, 150))
    QTest.mouseMove(view.viewport(), QPoint(190, 150))
    QTest.mouseRelease(view.viewport(), Qt.MiddleButton, pos=QPoint(190, 150))
    assert view.horizontalScrollBar().value() < old
    assert len(dialog.regions) == 1


def test_missing_gui_dependency_has_install_instructions(monkeypatch):
    import tumor_annotation_editor
    monkeypatch.setattr(tumor_annotation_editor, '_CLASSES', None)
    monkeypatch.setitem(sys.modules, 'PySide6', None)
    monkeypatch.setitem(sys.modules, 'PySide6.QtCore', None)
    with pytest.raises(RuntimeError, match='PySide6==6.9.3'):
        tumor_annotation_editor.editor_classes()


def test_qt_real_dialog_sessions_cancel_accept_and_after_roi_quit(qt, scene, monkeypatch):
    """Exercise nested Qt loops across consecutive slides and the existing ROI cleanup."""
    import tumor_annotation_editor as editor
    import roi_guidance
    from PySide6.QtCore import QTimer
    _, identity, regions = scene
    Dialog, View = editor.editor_classes()
    sequence = iter([None, regions, regions])
    class AutoDialog(Dialog):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            result = next(sequence)
            if result:
                self.commit(result)
                QTimer.singleShot(0, self.accept_boundaries)
            else:
                QTimer.singleShot(0, self.close)
    monkeypatch.setattr(editor, 'editor_classes', lambda: (AutoDialog, View))
    # The application is already initialized offscreen by the event-test fixture.
    monkeypatch.delenv('QT_QPA_PLATFORM', raising=False)
    monkeypatch.delenv('SESSIONNAME', raising=False)
    thumbnail = np.zeros((200, 400, 3), np.uint8)
    assert editor.draw_tumor_boundaries(thumbnail, identity, (200, 400)) is None
    assert len(editor.draw_tumor_boundaries(thumbnail, identity, (200, 400))) == 2
    qt.quit()  # select_freehand_roi() performs this cleanup after its own dialog.
    qt.processEvents()
    assert len(editor.draw_tumor_boundaries(thumbnail, identity, (200, 400))) == 2


def test_native_reviewed_loader_preserves_compact_grid(scene, tmp_path, tumor_backend):
    tumor_detection = tumor_backend
    _, identity, regions = scene
    path = tmp_path/'native.geojson'
    manual.atomic_json(path, manual.make_geojson(regions, identity, (200, 400)))
    result = tumor_detection.load_reviewed_tumor_annotations(path, (10, 20), (800, 1600))
    assert result[0].shape == (200, 400)
    assert result[0] is result[1] is result[2]
    assert result[3] == 2


def crossed_boundary():
    # A small, genuinely crossing loop on an otherwise large closed region.
    return [[100, 100], [190, 100], [200, 96], [200, 104], [190, 98],
            [400, 100], [400, 400], [100, 400]]


@pytest.mark.parametrize('scale_xy', [(1., 1.), (40., 25.)])
def test_small_crossing_cleanup_uses_drawing_scale_and_keeps_main_region(scale_xy):
    scale = np.array(scale_xy)
    full_shape = (int(800*scale[1]), int(1600*scale[0]))
    original = (np.array(crossed_boundary())*scale).tolist()
    repaired, changed = manual.repair_small_crossings(original, full_shape, (800, 1600), max_span=12)
    assert changed
    manual.validate_regions([dict(outer=repaired, holes=[])], full_shape)
    # All four large boundary corners survive; the loop's two far tips do not.
    for corner in np.array([[100, 100], [400, 100], [400, 400], [100, 400]])*scale:
        assert any(np.allclose(point, corner) for point in repaired)
    assert not any(np.allclose(point, np.array([200, 96])*scale) for point in repaired)
    labels = manual.rasterize_regions([dict(outer=repaired, holes=[])], full_shape, (800, 1600))
    assert labels[250, 250] == 1 and labels[50, 50] == 0
    assert original == (np.array(crossed_boundary())*scale).tolist()


def test_near_closure_crossing_and_small_retrace_cleanup():
    points = [[100, 100], [400, 100], [400, 400], [100, 400], [100, 98], [102, 102]]
    repaired, changed = manual.repair_small_crossings(points, (800, 1600), (800, 1600), max_span=12)
    assert changed
    assert set(map(tuple, repaired)) == {(100, 100), (400, 100), (400, 400), (100, 400)}
    retrace = [[100, 100], [402, 100], [400, 100], [400, 400], [100, 400]]
    repaired, changed = manual.repair_small_crossings(retrace, (800, 1600), (800, 1600), max_span=12)
    assert changed
    assert set(map(tuple, repaired)) == {(100, 100), (400, 100), (400, 400), (100, 400)}


@pytest.mark.parametrize('points', [
    [[100, 100], [400, 400], [100, 400], [400, 100]],  # Two equally important lobes.
    [[100, 100], [190, 100], [250, 99], [250, 101], [190, 99],
     [400, 100], [400, 400], [100, 400]],  # Very thin but long loop.
    [[100, 100], [110, 100], [120, 96], [120, 104], [110, 98],
     [130, 100], [130, 120], [100, 120]],  # Small span, material fraction of a tiny region.
])
def test_crossing_cleanup_rejects_ambiguous_large_or_long_changes(points):
    with pytest.raises(ValueError, match='too large to clean up'):
        manual.repair_small_crossings(points, (800, 1600), (800, 1600), max_span=12)


def test_valid_concave_boundary_is_not_repaired_or_quantized():
    points = [[100.123, 100.234], [400.345, 100.456], [250.567, 200.678],
              [400.789, 400.891], [100.912, 400.123]]
    repaired, changed = manual.repair_region_crossings(
        [dict(outer=points, holes=[])], (85556, 136935), (2559, 4096))
    assert not changed and repaired[0]['outer'] == points


def test_crossing_cleanup_preserves_unaffected_float_vertices_exactly():
    points = (np.asarray(crossed_boundary())*np.array([37.123, 41.456]) + [.123, .456]).tolist()
    repaired, changed = manual.repair_small_crossings(points, (85556, 136935), (2559, 4096), max_span=12)
    assert changed
    for index in (0, 5, 6, 7):
        assert points[index] in repaired


def test_crossing_cleanup_keeps_holes_and_strict_saved_file_validation(scene, tmp_path):
    _, identity, _ = scene
    points = crossed_boundary()
    regions = [dict(outer=points, holes=[rectangle(220, 220, 60, 60)])]
    # Import/analysis remains strict; the editor explicitly accepts the repair.
    with pytest.raises(ValueError, match='self-intersects'):
        manual.rasterize_regions(regions, (800, 1600), (800, 1600))
    repaired, changed = manual.repair_region_crossings(regions, (800, 1600), (800, 1600), max_span=12)
    assert changed and repaired[0]['holes'] == regions[0]['holes']
    path = tmp_path/'repaired.geojson'
    manual.atomic_json(path, manual.make_geojson(repaired, identity, (800, 1600)))
    restored = manual.read_annotations(path, identity)
    assert restored['labels'][250, 250] == 0
    assert restored['labels'][300, 300] == 1


def test_qt_small_crossing_is_accepted_explained_and_undoable(dialog):
    from PySide6.QtCore import QPointF
    # The crossing is < six visible pixels at the test window's fitted zoom.
    points = [[50, 50], [100, 50], [102, 48], [102, 52], [100, 49],
              [250, 50], [250, 300], [50, 300]]
    drag(dialog, points[0], points[-1], points[1:-1])
    assert dialog.finish_draft()
    assert len(dialog.regions) == 1, dialog.status.text()
    assert 'cleaned up automatically' in dialog.status.text()
    assert not dialog.last_error and dialog.accept_button.isEnabled()
    repaired = copy.deepcopy(dialog.regions)
    dialog.undo()
    assert not dialog.regions
    dialog.redo()
    assert dialog.regions == repaired
    dialog.accept_boundaries()
    assert dialog.accepted_regions == repaired


def test_qt_repaired_crossing_does_not_allow_overlapping_regions(dialog):
    candidate = [dict(outer=crossed_boundary(), holes=[]),
                 dict(outer=rectangle(250, 250, 300, 300), holes=[])]
    assert not dialog.commit(candidate)
    assert not dialog.regions
    assert 'overlap' in dialog.status.text()


def wheel_at(qt, view, position=None, buttons=None, delta=120):
    from PySide6.QtCore import Qt, QPoint, QPointF
    from PySide6.QtGui import QWheelEvent
    if position is None:
        position = view.viewport().rect().center()
    event = QWheelEvent(QPointF(position), QPointF(position), QPoint(), QPoint(0, delta),
                        Qt.NoButton if buttons is None else buttons,
                        Qt.NoModifier, Qt.NoScrollPhase, False)
    qt.sendEvent(view.viewport(), event)


@pytest.mark.parametrize('tool', ['freehand', 'polygon'])
def test_qt_open_draft_survives_zoom_pan_fit_and_tool_changes(dialog, qt, tool):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtTest import QTest
    view = dialog.view
    dialog.set_tool(tool)
    if tool == 'freehand':
        drag(dialog, (80, 80), (250, 80))
    else:
        for point in [(80, 80), (250, 80)]:
            QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(QPointF(*point)))
    points = copy.deepcopy(dialog.draft_points)
    assert len(points) == 2 and not dialog.regions
    scale = view.transform().m11()
    wheel_at(qt, view)
    assert view.transform().m11() > scale
    wheel_at(qt, view, delta=-120)
    assert view.transform().m11() == pytest.approx(scale)
    assert dialog.draft_points == points
    view.scale(3, 3)
    view._zoom = view.transform().m11()
    view.horizontalScrollBar().setValue(200)
    old_scroll = view.horizontalScrollBar().value()
    QTest.mousePress(view.viewport(), Qt.MiddleButton, pos=QPoint(200, 150))
    QTest.mouseMove(view.viewport(), QPoint(240, 150))
    QTest.mouseRelease(view.viewport(), Qt.MiddleButton, pos=QPoint(240, 150))
    assert view.horizontalScrollBar().value() < old_scroll
    old_scroll = view.horizontalScrollBar().value()
    QTest.keyPress(view, Qt.Key_Space)
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=QPoint(200, 150))
    QTest.mouseMove(view.viewport(), QPoint(230, 150))
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=QPoint(230, 150))
    QTest.keyRelease(view, Qt.Key_Space)
    assert view.horizontalScrollBar().value() < old_scroll
    view.fit_in_view_padded()
    dialog.show_fill.setChecked(False)
    dialog.show_fill.setChecked(True)
    dialog.set_tool('select')
    dialog.set_tool(tool)
    assert dialog.draft_points == points and not dialog.regions
    assert dialog._draft_items[0].brush().style() == Qt.NoBrush
    assert dialog._draft_items[0].path().elementCount() == len(points)
    # Continue the same tumor after navigating, then explicitly finish with N.
    if tool == 'freehand':
        drag(dialog, (250, 80), (80, 250), [(250, 250)])
    else:
        for point in [(250, 250), (80, 250)]:
            QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(QPointF(*point)))
    assert dialog.draft_points[:len(points)] == points
    assert not dialog.regions and not dialog.accept_button.isEnabled()
    QTest.keyClick(view, Qt.Key_N)
    assert len(dialog.regions) == 1 and not dialog.has_draft(), dialog.status.text()
    assert dialog.accept_button.isEnabled()


@pytest.mark.parametrize('navigation', ['wheel', 'middle', 'space'])
def test_qt_navigation_while_mouse_is_held_pauses_without_closing_or_jumping(dialog, qt, navigation):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtTest import QTest
    view = dialog.view
    view.scale(2, 2)
    view._zoom = view.transform().m11()
    view.centerOn(QPointF(200, 160))
    start = view.mapFromScene(QPointF(80, 80))
    end = view.mapFromScene(QPointF(200, 80))
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), end)
    points = copy.deepcopy(dialog.draft_points)
    assert len(points) >= 2
    if navigation == 'wheel':
        wheel_at(qt, view, end, Qt.LeftButton)
    elif navigation == 'middle':
        QTest.mousePress(view.viewport(), Qt.MiddleButton, pos=end)
        QTest.mouseMove(view.viewport(), end-QPoint(25, 15))
        QTest.mouseRelease(view.viewport(), Qt.MiddleButton, pos=end-QPoint(25, 15))
    else:
        old_scroll = view.horizontalScrollBar().value()
        QTest.keyPress(view, Qt.Key_Space)
        QTest.mouseMove(view.viewport(), end-QPoint(25, 15))
        assert view.horizontalScrollBar().value() != old_scroll
        QTest.keyRelease(view, Qt.Key_Space)
    QTest.mouseMove(view.viewport(), end+QPoint(40, 20))
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=end+QPoint(40, 20))
    assert dialog.draft_points == points
    assert not dialog.regions and not view._drawing
    view.fit_in_view_padded()
    drag(dialog, (200, 80), (80, 250), [(250, 250)])
    assert dialog.finish_draft(), dialog.status.text()
    assert len(dialog.regions) == 1


def test_qt_clicking_start_double_clicking_and_enter_never_finish_a_draft(dialog):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtTest import QTest
    dialog.set_tool('polygon')
    for point in [(80, 80), (250, 80), (250, 250)]:
        QTest.mouseClick(dialog.view.viewport(), Qt.LeftButton, pos=dialog.view.mapFromScene(QPointF(*point)))
    QTest.mouseDClick(dialog.view.viewport(), Qt.LeftButton,
                     pos=dialog.view.mapFromScene(QPointF(80, 250)))
    QTest.mouseRelease(dialog.view.viewport(), Qt.LeftButton,
                       pos=dialog.view.mapFromScene(QPointF(80, 250)))
    QTest.mouseClick(dialog.view.viewport(), Qt.LeftButton,
                    pos=dialog.view.mapFromScene(QPointF(80, 80)))
    assert not dialog.regions and dialog.has_draft()
    QTest.keyClick(dialog.view, Qt.Key_Return)
    assert not dialog.regions and dialog.has_draft()
    assert dialog.accepted_regions is None
    QTest.keyClick(dialog.view, Qt.Key_N)
    assert len(dialog.regions) == 1 and not dialog.has_draft()


def test_qt_failed_finish_keeps_draft_for_vertex_correction(dialog):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    drag(dialog, (80, 80), (250, 80), [(250, 250), (80, 250)])
    original = copy.deepcopy(dialog.draft_points)
    assert not dialog.finish_draft()
    assert dialog.draft_points == original and not dialog.regions
    assert 'Draft kept' in dialog.status.text()
    dialog.set_tool('select')
    drag(dialog, (250, 80), (40, 300))
    assert dialog.draft_points != original
    QTest.keyClick(dialog.view, Qt.Key_N)
    assert len(dialog.regions) == 1 and not dialog.has_draft(), dialog.status.text()


def test_qt_draft_history_spans_strokes_finish_discard_and_redo(dialog):
    drag(dialog, (80, 80), (250, 80))
    first = copy.deepcopy(dialog.draft_points)
    drag(dialog, (250, 80), (80, 250), [(250, 250)])
    second = copy.deepcopy(dialog.draft_points)
    dialog.undo()
    assert dialog.draft_points == first
    dialog.redo()
    assert dialog.draft_points == second
    dialog.cancel_stroke()
    assert not dialog.has_draft() and not dialog.regions
    dialog.undo()
    assert dialog.draft_points == second
    assert dialog.finish_draft()
    assert len(dialog.regions) == 1 and not dialog.has_draft()
    dialog.undo()
    assert not dialog.regions and dialog.draft_points == second
    dialog.redo()
    assert len(dialog.regions) == 1 and not dialog.has_draft()


def test_qt_unfinished_draft_cannot_be_silently_saved_loaded_or_accepted(dialog, tmp_path):
    dialog.commit([dict(outer=rectangle(1000, 100, 400, 400), holes=[])])
    drag(dialog, (80, 80), (250, 80))
    points = copy.deepcopy(dialog.draft_points)
    with pytest.raises(ValueError, match='Finish the open region'):
        dialog.save_file(tmp_path/'draft.geojson')
    with pytest.raises(ValueError, match='Finish the open region'):
        dialog.load_file(tmp_path/'anything.geojson')
    dialog.accept_boundaries()
    assert dialog.accepted_regions is None
    assert not dialog.accept_button.isEnabled()
    assert dialog.draft_points == points
    assert not dialog.finish_draft()  # Too few points does not erase them either.
    assert dialog.draft_points == points


def test_qt_focus_change_keeps_an_in_progress_freehand_draft(dialog, qt):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtTest import QTest
    view = dialog.view
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(QPointF(80, 80)))
    QTest.mouseMove(view.viewport(), view.mapFromScene(QPointF(250, 80)))
    points = copy.deepcopy(dialog.draft_points)
    QTest.keyPress(view, Qt.Key_Space)
    assert view._space_held and view._panning
    dialog.tool_buttons['polygon'].setFocus()
    qt.processEvents()
    assert not view._drawing
    assert not view._space_held and not view._panning
    assert dialog.draft_points == points and not dialog.regions
    QTest.keyRelease(view, Qt.Key_Space)


def test_qt_dense_draft_vertex_edit_chooses_the_nearest_vertex(dialog):
    drag(dialog, (80, 80), (80, 250), [(85, 80), (250, 80), (250, 250)])
    before = copy.deepcopy(dialog.draft_points)
    dialog.set_tool('select')
    drag(dialog, (85, 80), (85, 90))
    assert dialog.draft_points[0] == before[0]
    assert dialog.draft_points[1] != before[1]
    assert dialog.draft_points[2:] == before[2:]
