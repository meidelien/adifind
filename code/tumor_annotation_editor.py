"""Interactive manual tumor editor, sharing the existing ROI drawing canvas.

Qt is imported only when an editor is constructed. Saved annotations do not
require a display or the optional GUI dependency.
"""
import copy
import os

import numpy as np

from manual_tumor import (atomic_json, make_geojson, rasterize_regions,
                          read_annotations, repair_region_crossings, validate_regions)

_CLASSES = None
_APP = None


def editor_classes():
    global _CLASSES
    if _CLASSES is not None:
        return _CLASSES
    try:
        from PySide6.QtCore import Qt, QPointF, QRectF, QTimer
        from PySide6.QtGui import (QBrush, QColor, QKeySequence, QPainterPath,
                                   QPen, QPixmap, QShortcut)
        from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QDialog,
                                      QFileDialog, QGraphicsItem, QGraphicsScene,
                                      QHBoxLayout, QLabel, QListWidget, QMessageBox,
                                      QPushButton, QToolButton, QVBoxLayout, QWidget)
    except ImportError as exc:
        raise RuntimeError('Manual tumor drawing requires a GUI. Install it with '
                           'python -m pip install "PySide6==6.9.3", or use '
                           '--tumor_annotations with saved GeoJSON on a headless host.') from exc
    import roi_guidance
    roi_guidance._ensure_qt_classes()
    BaseView = roi_guidance._QT['ROIGraphicsView']

    class TumorView(BaseView):
        def __init__(self, scene, owner):
            super().__init__(scene, owner)
            self.owner = owner
            self.drag_vertex = None
            self.drag_before = None
            self.gesture_before = None
            self.gesture_origin = None
            self.last_pointer = QPointF()
            self.setMouseTracking(True)

        def bounded(self, point):
            return QPointF(max(0., min(self.owner.grid_shape[1]-1., point.x())),
                           max(0., min(self.owner.grid_shape[0]-1., point.y())))

        def mousePressEvent(self, event):
            self.last_pointer = event.position()
            if event.button() == Qt.MiddleButton or (event.button() == Qt.LeftButton and self._space_held):
                self.pause_drawing()
                return super().mousePressEvent(event)
            if event.button() != Qt.LeftButton:
                event.accept()
                return
            sp = self.bounded(self.mapToScene(event.position().toPoint()))
            if self.current_tool != 'select':
                before = self.owner.snapshot()
                if not self.owner.start_draft(self.current_tool):
                    event.accept()
                    return
                if self.current_tool == 'polygon':
                    self.owner.append_draft_point(sp)
                    self.owner.push_history(before)
                else:
                    self.gesture_before = before
                    self.gesture_origin = sp
                    self._drawing = True
                    if self.current_tool == 'freehand':
                        self.owner.append_draft_point(sp)
                    else:
                        self.owner.draft_points = [self.owner.to_full(sp)]
                self.owner.draft_message()
                self.owner.redraw_draft()
                event.accept()
                return
            if self.owner.has_draft():
                rings = [('draft', self.owner.draft_points)]
            else:
                rings = []
            selected = self.owner.selected
            if selected is not None and not self.owner.has_draft():
                region = self.owner.regions[selected]
                rings = [(ri, ring) for ri, ring in enumerate([region['outer']]+region['holes'])]
            nearest = None
            for ri, ring in rings:
                for vi, vertex in enumerate(ring):
                    vp = self.mapFromScene(self.owner.to_preview(vertex))
                    distance = (vp-event.position().toPoint()).manhattanLength()
                    if distance <= 10 and (nearest is None or distance < nearest[0]):
                        nearest = (distance, ri, vi)
            if nearest is not None:
                self.drag_vertex = (selected, nearest[1], nearest[2])
                self.drag_before = self.owner.snapshot()
                event.accept()
                return
            if self.owner.has_draft():
                self.owner.draft_message()
                event.accept()
                return
            chosen = None
            for index in reversed(range(len(self.owner.regions))):
                if self.owner.region_path(self.owner.regions[index]).contains(sp):
                    chosen = index
                    break
            self.owner.select_region(chosen)
            event.accept()

        def mouseMoveEvent(self, event):
            self.last_pointer = event.position()
            if self._panning:
                return super().mouseMoveEvent(event)
            if self.drag_vertex is not None:
                index, ri, vi = self.drag_vertex
                if ri == 'draft':
                    ring = self.owner.draft_points
                else:
                    region = self.owner.regions[index]
                    ring = ([region['outer']]+region['holes'])[ri]
                ring[vi] = self.owner.to_full(self.bounded(self.mapToScene(event.position().toPoint())))
                self.owner.redraw()
                event.accept()
                return
            if self._drawing:
                if self._space_held:
                    self.pause_drawing()
                else:
                    self.update_gesture(self.bounded(self.mapToScene(event.position().toPoint())))
            event.accept()

        def update_gesture(self, point):
            if self.current_tool == 'freehand':
                self.owner.append_draft_point(point)
            elif self.current_tool in {'rect', 'ellipse'} and self.gesture_origin is not None:
                rect = QRectF(self.gesture_origin, point).normalized()
                if self.current_tool == 'rect':
                    points = [rect.topLeft(), rect.topRight(), rect.bottomRight(), rect.bottomLeft()]
                else:
                    points = [QPointF(rect.center().x()+rect.width()/2*np.cos(2*np.pi*i/64),
                                     rect.center().y()+rect.height()/2*np.sin(2*np.pi*i/64))
                              for i in range(64)]
                self.owner.draft_points = [self.owner.to_full(p) for p in points]
            self.owner.redraw_draft()

        def finish_vertex_drag(self):
            if self.drag_vertex is None:
                return
            _, ri, _ = self.drag_vertex
            before = self.drag_before
            self.drag_vertex = self.drag_before = None
            if ri == 'draft':
                self.owner.push_history(before)
                self.owner.draft_message()
                self.owner.redraw()
            else:
                candidate = copy.deepcopy(self.owner.regions)
                self.owner.restore_snapshot(before)
                self.owner.commit(candidate)

        def pause_drawing(self):
            """End only the current mouse gesture, never the open boundary."""
            self.finish_vertex_drag()
            self._drawing = False
            if self.gesture_before is not None:
                self.owner.push_history(self.gesture_before)
                self.gesture_before = None
            self.gesture_origin = None
            self.owner.update_controls()

        def mouseReleaseEvent(self, event):
            if self._panning:
                return super().mouseReleaseEvent(event)
            if self.drag_vertex is not None and event.button() == Qt.LeftButton:
                self.finish_vertex_drag()
                event.accept()
                return
            if event.button() == Qt.LeftButton and self._drawing:
                self.update_gesture(self.bounded(self.mapToScene(event.position().toPoint())))
                self.pause_drawing()
                self.owner.draft_message()
            event.accept()

        def mouseDoubleClickEvent(self, event):
            # An accidental double-click must not close or fill a region.
            self.mousePressEvent(event)

        def wheelEvent(self, event):
            self.pause_drawing()
            super().wheelEvent(event)

        def keyPressEvent(self, event):
            if event.key() == Qt.Key_Space:
                was_drawing = self._drawing
                self.pause_drawing()
                if was_drawing:
                    self._panning = True
                    self._pan_start = self.last_pointer
            super().keyPressEvent(event)

        def keyReleaseEvent(self, event):
            if event.key() == Qt.Key_Space:
                self._panning = False
            super().keyReleaseEvent(event)

        def focusOutEvent(self, event):
            self.pause_drawing()
            # Space may be released in another window; do not leave the editor
            # stuck in pan mode when focus returns.
            self._panning = False
            self._space_held = False
            super().focusOutEvent(event)

        def leaveEvent(self, event):
            self.pause_drawing()
            super().leaveEvent(event)

    class TumorBoundaryDialog(QDialog):
        def __init__(self, thumbnail, identity, grid_shape, batch_position=None, parent=None):
            super().__init__(parent)
            self.identity = identity
            self.grid_shape = tuple(grid_shape)
            self.full_shape = (identity['height'], identity['width'])
            self.scale = np.array([grid_shape[1]/identity['width'], grid_shape[0]/identity['height']])
            self.regions = []
            self.selected = None
            self.undo_stack, self.redo_stack = [], []
            self.clean_regions = []
            self.draft_points = []
            self.draft_kind = None
            self.draft_hole_target = None
            self._draft_items = []
            self.accepted_regions = None
            self.last_error = ''
            self.setWindowTitle('AdiFind — Draw tumor boundaries — '+identity['name'])
            self.resize(1280, 840)
            self.setMinimumSize(820, 560)
            root = QVBoxLayout(self)
            position = f' · Slide {batch_position[0]} of {batch_position[1]}' if batch_position else ''
            title = QLabel(identity['name']+position)
            title.setWordWrap(True)
            root.addWidget(title)
            note = QLabel('Draw in several strokes or place polygon vertices. Finish region: N. '
                          'Wheel: zoom · Space + drag / middle button: pan · Select: move vertices.')
            note.setWordWrap(True)
            root.addWidget(note)
            tools = QHBoxLayout()
            self.tool_group = QButtonGroup(self)
            self.tool_buttons = {}
            for key, label in [('freehand', 'Freehand'), ('polygon', 'Polygon'), ('rect', 'Rectangle'),
                               ('ellipse', 'Ellipse'), ('select', 'Select / edit')]:
                button = QToolButton()
                button.setText(label)
                button.setCheckable(True)
                button.clicked.connect(lambda checked=False, tool=key: self.set_tool(tool))
                self.tool_group.addButton(button)
                self.tool_buttons[key] = button
                tools.addWidget(button)
            self.hole_mode = QCheckBox('Draw excluded hole')
            self.hole_mode.setToolTip('Select a tumor region, then draw a hole strictly inside it.')
            tools.addWidget(self.hole_mode)
            self.show_fill = QCheckBox('Show fill')
            self.show_fill.setChecked(True)
            self.show_fill.toggled.connect(self.redraw)
            tools.addWidget(self.show_fill)
            tools.addStretch()
            root.addLayout(tools)
            draft_row = QHBoxLayout()
            self.finish_button = QPushButton('Finish region (N)')
            self.finish_button.clicked.connect(self.finish_draft)
            draft_row.addWidget(self.finish_button)
            self.discard_draft_button = QPushButton('Discard draft (Esc)')
            self.discard_draft_button.clicked.connect(self.cancel_stroke)
            draft_row.addWidget(self.discard_draft_button)
            self.draft_label = QLabel()
            self.draft_label.setWordWrap(True)
            draft_row.addWidget(self.draft_label, 1)
            root.addLayout(draft_row)
            body = QHBoxLayout()
            self.scene = QGraphicsScene(self)
            self.background = self.scene.addPixmap(QPixmap.fromImage(roi_guidance._numpy_to_qimage(thumbnail)))
            self.scene.setSceneRect(QRectF(0, 0, grid_shape[1], grid_shape[0]))
            self.view = TumorView(self.scene, self)
            body.addWidget(self.view, 1)
            sidebar = QWidget()
            sidebar.setMaximumWidth(200)
            side = QVBoxLayout(sidebar)
            side.addWidget(QLabel('Tumor regions'))
            self.region_list = QListWidget()
            self.region_list.currentRowChanged.connect(lambda row: self.select_region(row if row >= 0 else None))
            side.addWidget(self.region_list)
            self.delete_button = QPushButton('Delete region')
            self.delete_button.clicked.connect(self.delete_region)
            side.addWidget(self.delete_button)
            self.delete_hole_button = QPushButton('Delete last hole')
            self.delete_hole_button.clicked.connect(self.delete_hole)
            side.addWidget(self.delete_hole_button)
            fit = QPushButton('Fit image')
            fit.clicked.connect(self.view.fit_in_view_padded)
            side.addWidget(fit)
            body.addWidget(sidebar)
            root.addLayout(body, 1)
            self.status = QLabel('Draw a tumor region to begin.')
            self.status.setWordWrap(True)
            self.status.setMinimumHeight(40)
            root.addWidget(self.status)
            actions = QHBoxLayout()
            self.undo_button, self.redo_button = QPushButton('Undo'), QPushButton('Redo')
            self.undo_button.clicked.connect(self.undo)
            self.redo_button.clicked.connect(self.redo)
            actions.addWidget(self.undo_button)
            actions.addWidget(self.redo_button)
            load, save = QPushButton('Load GeoJSON…'), QPushButton('Save GeoJSON…')
            load.clicked.connect(self.load_dialog)
            save.clicked.connect(self.save_dialog)
            actions.addWidget(load)
            actions.addWidget(save)
            actions.addStretch()
            cancel = QPushButton('Cancel — adipocytes only')
            cancel.clicked.connect(self.reject)
            actions.addWidget(cancel)
            self.accept_button = QPushButton('Accept boundaries')
            self.accept_button.clicked.connect(self.accept_boundaries)
            actions.addWidget(self.accept_button)
            root.addLayout(actions)
            for shortcut, callback in [('Ctrl+Z', self.undo), ('Ctrl+Shift+Z', self.redo),
                                       ('Ctrl+Y', self.redo), ('Delete', self.delete_region),
                                       ('Escape', self.cancel_stroke), ('N', self.finish_draft)]:
                key = QShortcut(QKeySequence(shortcut), self)
                key.activated.connect(callback)
            # Enter on a focused toolbar button must not implicitly finish or
            # accept the annotation. Finishing is the explicit N/button action.
            for button in self.findChildren(QPushButton):
                button.setAutoDefault(False)
                button.setDefault(False)
            self.set_tool('freehand')
            self.redraw()
            QTimer.singleShot(0, self.view.fit_in_view_padded)

        def to_preview(self, vertex):
            x, y = np.asarray(vertex)*self.scale
            return QPointF(float(x), float(y))

        def to_full(self, point):
            p = np.array([point.x(), point.y()])/self.scale
            return np.clip(p, [0, 0], [self.full_shape[1]-1, self.full_shape[0]-1]).tolist()

        def region_path(self, region):
            path = QPainterPath()
            path.setFillRule(Qt.OddEvenFill)
            for ring in [region['outer']]+region['holes']:
                path.moveTo(self.to_preview(ring[0]))
                for vertex in ring[1:]:
                    path.lineTo(self.to_preview(vertex))
                path.closeSubpath()
            return path

        def cancel_stroke(self):
            self.view.pause_drawing()
            if self.has_draft():
                before = self.snapshot()
                self.clear_draft()
                self.push_history(before)
                self.last_error = ''
                self.status.setStyleSheet('')
                self.status.setText('Draft discarded. Undo restores it.')
            self.redraw()

        def set_tool(self, key):
            self.view.pause_drawing()
            self.view.current_tool = key
            self.tool_buttons[key].setChecked(True)
            self.view.setCursor(Qt.ArrowCursor if key == 'select' else Qt.CrossCursor)
            if self.has_draft():
                self.draft_message()
            self.redraw()

        def select_region(self, index):
            if self.has_draft():
                return
            self.selected = index if index is not None and 0 <= index < len(self.regions) else None
            self.redraw()

        def has_draft(self):
            return bool(self.draft_points)

        def clear_draft(self):
            self.draft_points = []
            self.draft_kind = None
            self.draft_hole_target = None

        def snapshot(self):
            return copy.deepcopy(dict(regions=self.regions, selected=self.selected,
                                      draft_points=self.draft_points, draft_kind=self.draft_kind,
                                      draft_hole_target=self.draft_hole_target))

        def restore_snapshot(self, state):
            for key, value in copy.deepcopy(state).items():
                setattr(self, key, value)

        def push_history(self, before):
            if before != self.snapshot():
                self.undo_stack.append(before)
                self.redo_stack.clear()

        def start_draft(self, kind):
            if self.has_draft():
                if kind in {'freehand', 'polygon'} and self.draft_kind in {'freehand', 'polygon'}:
                    return True
                if kind == self.draft_kind:
                    return True
                self.status.setText('Your draft is preserved. Finish it with N or discard it with Esc before drawing another shape.')
                return False
            if self.hole_mode.isChecked() and self.selected is None:
                self.status.setText('Select a tumor region before drawing an excluded hole.')
                return False
            self.draft_kind = kind
            self.draft_hole_target = self.selected if self.hole_mode.isChecked() else None
            self.last_error = ''
            self.status.setStyleSheet('')
            return True

        def append_draft_point(self, point):
            vertex = self.to_full(point)
            if not self.draft_points or vertex != self.draft_points[-1]:
                self.draft_points.append(vertex)

        def draft_message(self):
            self.status.setStyleSheet('')
            self.status.setText('Draft kept open. Continue drawing, zoom or pan; press N / Finish region when ready. '
                                'Select / edit moves draft vertices. Esc discards the draft; Undo restores it.')

        def finish_draft(self):
            self.view.pause_drawing()
            if len(self.draft_points) < 3:
                self.status.setText('Place at least three boundary points before finishing a region.')
                return False
            candidate = copy.deepcopy(self.regions)
            if self.draft_hole_target is not None:
                candidate[self.draft_hole_target]['holes'].append(copy.deepcopy(self.draft_points))
                selected = self.draft_hole_target
            else:
                selected = len(candidate)
                candidate.append(dict(outer=copy.deepcopy(self.draft_points), holes=[]))
            if not self.commit(candidate, finish_draft=True):
                # Retain the entire unfinished outline so it can be edited or
                # continued instead of throwing away a long delineation.
                self.status.setText(self.status.text()+' Draft kept; continue drawing or use Select / edit to fix it.')
                return False
            self.select_region(selected)
            return True

        def commit(self, candidate, finish_draft=False):
            repaired = False
            try:
                if candidate:
                    try:
                        candidate = validate_regions(candidate, self.full_shape)
                    except ValueError as exc:
                        if 'self-intersects' not in str(exc) and 'doubles back' not in str(exc):
                            raise
                        # Allow a six-screen-pixel slip, capped at 24 grid pixels.
                        # Zoomed-in editing therefore gets a tighter tolerance.
                        max_span = min(24., 6./max(self.view.transform().m11(), .01))
                        candidate, repaired = repair_region_crossings(
                            candidate, self.full_shape, self.grid_shape, max_span=max_span)
                        candidate = validate_regions(candidate, self.full_shape)
                    rasterize_regions(candidate, self.full_shape, self.grid_shape)
            except (ValueError, KeyError) as exc:
                self.last_error = str(exc)
                self.status.setText('Cannot use boundary: '+str(exc))
                self.status.setStyleSheet('color: #b42318;')
                self.redraw()
                return False
            if candidate != self.regions or finish_draft:
                before = self.snapshot()
                self.regions = copy.deepcopy(candidate)
                if finish_draft:
                    self.clear_draft()
                self.push_history(before)
            self.last_error = ''
            self.status.setStyleSheet('')
            self.status.setText(
                'Small crossing cleaned up automatically. Check the updated outline; Undo is available.'
                if repaired else
                f'{len(self.regions)} region(s). Select a region to edit its vertices or add holes.')
            if self.selected is not None and self.selected >= len(self.regions):
                self.selected = len(self.regions)-1 if self.regions else None
            self.redraw()
            return True

        def redraw(self, *_):
            if not hasattr(self, 'view'):
                return
            for item in list(self.scene.items()):
                if item is not self.background and item.parentItem() is None:
                    self.scene.removeItem(item)
            for index, region in enumerate(self.regions):
                selected = index == self.selected
                pen = QPen(QColor('#ffce45' if selected else '#e63946'), 2)
                pen.setCosmetic(True)
                brush = QBrush(QColor(230, 57, 70, 55)) if self.show_fill.isChecked() else QBrush(Qt.NoBrush)
                self.scene.addPath(self.region_path(region), pen, brush)
                label = self.scene.addSimpleText(f'T{index+1}')
                label.setBrush(QBrush(QColor('#ffffff')))
                tag = self.scene.addRect(label.boundingRect().adjusted(-3, -1, 3, 1),
                                         QPen(Qt.NoPen), QBrush(QColor(35, 35, 35, 220)))
                tag.setFlag(QGraphicsItem.ItemIgnoresTransformations)
                label.setParentItem(tag)
                tag.setPos(self.to_preview(np.mean(region['outer'], axis=0)))
                if selected and self.view.current_tool == 'select' and not self.has_draft():
                    for ring in [region['outer']]+region['holes']:
                        for vertex in ring:
                            item = self.scene.addRect(-4, -4, 8, 8, pen, QBrush(QColor('#ffffff')))
                            item.setFlag(QGraphicsItem.ItemIgnoresTransformations)
                            item.setPos(self.to_preview(vertex))
            self.region_list.blockSignals(True)
            self.region_list.clear()
            self.region_list.addItems([f'T{i+1} · {len(r["holes"])} hole(s)' for i, r in enumerate(self.regions)])
            self.region_list.setCurrentRow(self.selected if self.selected is not None else -1)
            self.region_list.blockSignals(False)
            self.redraw_draft()

        def redraw_draft(self):
            for item in self._draft_items:
                if item.scene() is self.scene:
                    self.scene.removeItem(item)
            self._draft_items = []
            if self.has_draft():
                path = QPainterPath(self.to_preview(self.draft_points[0]))
                for point in self.draft_points[1:]:
                    path.lineTo(self.to_preview(point))
                if self.draft_kind in {'rect', 'ellipse'}:
                    path.closeSubpath()
                pen = QPen(QColor('#ff9f43' if self.last_error else '#00b8d9'), 2)
                pen.setCosmetic(True)
                self._draft_items.append(self.scene.addPath(path, pen, QBrush(Qt.NoBrush)))
                vertices = (self.draft_points if self.view.current_tool == 'select'
                            else [self.draft_points[0], self.draft_points[-1]])
                for index, vertex in enumerate(vertices):
                    color = QColor('#69db7c' if index == 0 else '#ffffff')
                    item = self.scene.addRect(-4, -4, 8, 8, pen, QBrush(color))
                    item.setFlag(QGraphicsItem.ItemIgnoresTransformations)
                    item.setPos(self.to_preview(vertex))
                    self._draft_items.append(item)
            self.update_controls()

        def update_controls(self):
            if not hasattr(self, 'accept_button'):
                return
            drafting = self.has_draft()
            self.finish_button.setEnabled(len(self.draft_points) >= 3)
            self.discard_draft_button.setEnabled(drafting)
            self.accept_button.setEnabled(bool(self.regions) and not drafting)
            self.hole_mode.setEnabled(not drafting)
            self.region_list.setEnabled(not drafting)
            if drafting:
                target = (f'hole in T{self.draft_hole_target+1}' if self.draft_hole_target is not None
                          else f'T{len(self.regions)+1}')
                self.draft_label.setText(f'Open draft: {target} · {len(self.draft_points)} points · N finishes the region')
            else:
                self.draft_label.setText('No draft. Draw a region, then press N to finish it.')
            self.undo_button.setEnabled(bool(self.undo_stack))
            self.redo_button.setEnabled(bool(self.redo_stack))
            self.delete_button.setEnabled(self.selected is not None and not drafting)
            self.delete_hole_button.setEnabled(self.selected is not None and not drafting and
                                             bool(self.regions[self.selected]['holes']))

        def undo(self):
            self.view.pause_drawing()
            if self.undo_stack:
                self.redo_stack.append(self.snapshot())
                self.restore_snapshot(self.undo_stack.pop())
                self.last_error = ''
                self.status.setText('Undone.')
                self.redraw()

        def redo(self):
            self.view.pause_drawing()
            if self.redo_stack:
                self.undo_stack.append(self.snapshot())
                self.restore_snapshot(self.redo_stack.pop())
                self.last_error = ''
                self.status.setText('Redone.')
                self.redraw()

        def delete_region(self):
            if self.selected is not None and not self.has_draft():
                candidate = copy.deepcopy(self.regions)
                del candidate[self.selected]
                self.commit(candidate)

        def delete_hole(self):
            if self.selected is not None and not self.has_draft() and self.regions[self.selected]['holes']:
                candidate = copy.deepcopy(self.regions)
                candidate[self.selected]['holes'].pop()
                self.commit(candidate)

        def load_file(self, path):
            self.require_finished_draft()
            loaded = read_annotations(path, self.identity, self.grid_shape)
            # Native files keep their analysis resolution for headless reuse;
            # revising on this preview explicitly resamples after validation.
            if self.commit(loaded['regions']):
                self.clean_regions = copy.deepcopy(self.regions)

        def require_finished_draft(self):
            if self.has_draft():
                raise ValueError('Finish the open region with N / Finish region, or discard its draft with Esc first.')

        def save_file(self, path):
            self.require_finished_draft()
            rasterize_regions(self.regions, self.full_shape, self.grid_shape)
            atomic_json(path, make_geojson(self.regions, self.identity, self.grid_shape))
            self.clean_regions = copy.deepcopy(self.regions)

        def load_dialog(self):
            if self.has_draft():
                self.status.setText('Finish the open region with N / Finish region before loading boundaries.')
                return
            path, _ = QFileDialog.getOpenFileName(self, 'Load tumor boundaries for this slide', '', 'GeoJSON (*.geojson *.json)')
            if path:
                try:
                    self.load_file(path)
                except (ValueError, OSError, KeyError) as exc:
                    self.status.setText('Could not load boundaries: '+str(exc))

        def save_dialog(self):
            if self.has_draft():
                self.status.setText('Finish the open region with N / Finish region before saving boundaries.')
                return
            path, _ = QFileDialog.getSaveFileName(self, 'Save tumor boundaries', self.identity['name']+'_manual_tumor.geojson', 'GeoJSON (*.geojson)')
            if path:
                try:
                    self.save_file(path)
                    self.status.setText('Saved boundaries to '+path)
                except (ValueError, OSError) as exc:
                    self.status.setText('Could not save boundaries: '+str(exc))

        def accept_boundaries(self):
            if self.has_draft():
                self.status.setText('Finish the open region with N / Finish region before accepting boundaries.')
                return
            try:
                rasterize_regions(self.regions, self.full_shape, self.grid_shape)
            except ValueError as exc:
                self.status.setText(str(exc))
                return
            self.accepted_regions = copy.deepcopy(self.regions)
            self.accept()

        def confirm_discard(self):
            if self.regions == self.clean_regions and not self.has_draft():
                return True
            return QMessageBox.question(self, 'Discard unsaved boundaries?',
                                        'Discard unsaved edits and continue this slide with adipocyte detection only?',
                                        QMessageBox.Discard | QMessageBox.Cancel,
                                        QMessageBox.Cancel) == QMessageBox.Discard

        def reject(self):
            if self.confirm_discard():
                self.accepted_regions = None
                super().reject()

        def closeEvent(self, event):
            if self.confirm_discard():
                self.accepted_regions = None
                event.accept()
            else:
                event.ignore()

    _CLASSES = TumorBoundaryDialog, TumorView
    return _CLASSES


def draw_tumor_boundaries(thumbnail, identity, grid_shape, batch_position=None):
    global _APP
    platform = os.environ.get('QT_QPA_PLATFORM', '').lower()
    if (platform in {'offscreen', 'minimal'} or os.environ.get('SESSIONNAME', '').lower() == 'services'
            or (os.name != 'nt' and
            not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'))):
        raise RuntimeError('Interactive manual tumor drawing requires a GUI display. '
                           'Use --tumor_annotations with saved GeoJSON for headless analysis.')
    Dialog, _ = editor_classes()
    from PySide6.QtWidgets import QApplication
    _APP = QApplication.instance() or QApplication([])
    dialog = Dialog(thumbnail, identity, grid_shape, batch_position=batch_position)
    dialog.exec()
    result = dialog.accepted_regions
    dialog.deleteLater()
    _APP.processEvents()
    return result
