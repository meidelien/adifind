"""Model-free tumor polygons, bounded rasterization and durable slide decisions.

Coordinates in documents and GeoJSON are level-0 pixels. Arrays are always on
the recorded drawing grid; this module deliberately never creates a level-0 mask.
It has no Qt or prediction-model dependency and can be used on headless hosts.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

VERSION = 'manual_polygon_v1'
METADATA_KEY = 'adifind_manual_tumor'


def slide_identity(image_path, full_shape):
    path = Path(image_path)
    stat = path.stat()
    return dict(name=path.name, width=int(full_shape[1]), height=int(full_shape[0]),
                size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def validate_identity(recorded, current):
    if recorded != current:
        raise ValueError('Manual tumor annotation belongs to a different or changed slide. '
                         'Slide name, dimensions, file size and modification time must match.')


def preview_shape(full_shape, max_dim=4096):
    if not 256 <= max_dim <= 16384:
        raise ValueError('tumor_manual_max_dim must be between 256 and 16384')
    scale = min(1.0, max_dim / max(full_shape))
    return tuple(max(1, int(round(v * scale))) for v in full_shape)


def _ring(points):
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or not np.isfinite(pts).all():
        raise ValueError('A boundary needs at least three finite vertices.')
    if np.array_equal(pts[0], pts[-1]):
        pts = pts[:-1]
    # Remove consecutive repeated points, including freehand mouse samples.
    pts = pts[np.r_[True, np.any(np.diff(pts, axis=0) != 0, axis=1)]]
    if len(pts) < 3 or np.array_equal(pts[0], pts[-1]):
        raise ValueError('A boundary needs three distinct vertices.')
    return pts


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _intersects(a, b, c, d):
    """Inclusive segment intersection; c and d may be arrays of segments."""
    eps = 1e-8
    bbox = np.all(np.maximum(np.minimum(a, b), np.minimum(c, d)) <=
                  np.minimum(np.maximum(a, b), np.maximum(c, d)) + eps, axis=-1)
    ab_c, ab_d = _cross(b-a, c-a), _cross(b-a, d-a)
    cd_a, cd_b = _cross(d-c, a-c), _cross(d-c, b-c)
    return bbox & (ab_c * ab_d <= eps) & (cd_a * cd_b <= eps)


def _first_crossing(pts):
    ends = np.roll(pts, -1, axis=0)
    for i in range(len(pts)):
        indices = np.arange(i+2, len(pts))
        if i == 0:
            indices = indices[indices != len(pts)-1]
        hits = _intersects(pts[i], ends[i], pts[indices], ends[indices])
        if np.any(hits):
            return i, int(indices[np.flatnonzero(hits)[0]])
    return None


def _validate_ring(points, full_shape):
    pts = _ring(points)
    bounds = np.array([full_shape[1]-1, full_shape[0]-1])
    if np.any(pts < 0) or np.any(pts > bounds):
        raise ValueError('Keep all boundary vertices inside the image.')
    ends = np.roll(pts, -1, axis=0)
    # Nonadjacent edges must not cross or touch. Vectorized candidates keep
    # freehand validation practical without an additional geometry dependency.
    if _first_crossing(pts) is not None:
        raise ValueError('Boundary self-intersects. Move or remove the crossing vertices.')
    if abs(float(np.sum(_cross(pts, ends)))) < 1e-8:
        raise ValueError('Boundary has zero area.')
    # Adjacent edges may share their endpoint, but may not double back.
    prev = pts - np.roll(pts, 1, axis=0)
    nxt = ends - pts
    if np.any((np.abs(_cross(prev, nxt)) < 1e-8) & (np.sum(prev*nxt, axis=1) < 0)):
        raise ValueError('Boundary doubles back on itself.')
    return pts


def _intersection_point(a, b, c, d):
    denominator = float(_cross(b-a, d-c))
    if abs(denominator) > 1e-12:
        return a + np.clip(float(_cross(c-a, d-c))/denominator, 0., 1.)*(b-a)
    # A collinear retrace or endpoint touch can also create a tiny loop.
    for point in (a, b, c, d):
        if (_intersects(a, b, point, point) and _intersects(c, d, point, point)):
            return point.copy()
    raise ValueError('Could not resolve the crossing. Move the crossing vertices apart.')


def _loop_points(points):
    pts = np.asarray(points, dtype=np.float64)
    pts = pts[np.r_[True, np.any(np.diff(pts, axis=0) != 0, axis=1)]]
    if len(pts) > 1 and np.array_equal(pts[0], pts[-1]):
        pts = pts[:-1]
    return pts


def _loop_area(pts):
    return abs(float(np.sum(_cross(pts, np.roll(pts, -1, axis=0)))))/2


def repair_small_crossings(points, full_shape, grid_shape, max_span=24.):
    """Trim local accidental loops, preserving all unaffected vertices exactly.

    This is an editor convenience, not relaxed annotation validation. A removed
    loop must fit within max_span drawing-grid pixels and cumulative removed
    area must stay below 1% of the boundary area. No raster contour extraction,
    smoothing, convex hull or third-party geometry dependency is involved.
    """
    pts = _ring(points)
    bounds = np.array([full_shape[1]-1, full_shape[0]-1])
    if np.any(pts < 0) or np.any(pts > bounds):
        raise ValueError('Keep all boundary vertices inside the image.')
    scale = np.array([grid_shape[1]/full_shape[1], grid_shape[0]/full_shape[0]])
    preview = pts*scale
    original_vertices = {tuple(point): original for point, original in zip(preview, pts)}
    area_reference = _loop_area(preview)
    removed_area = 0.
    changed = False
    for _ in range(64):
        crossing = _first_crossing(preview)
        if crossing is None:
            previous = preview - np.roll(preview, 1, axis=0)
            following = np.roll(preview, -1, axis=0) - preview
            retraces = np.flatnonzero((np.abs(_cross(previous, following)) < 1e-8) &
                                     (np.sum(previous*following, axis=1) < 0))
            if not len(retraces):
                # Only the intersection is a new vertex. Avoid a scale/unscale
                # round trip changing the floating-point values of every point.
                restored = [original_vertices[tuple(point)].tolist()
                            if tuple(point) in original_vertices else (point/scale).tolist()
                            for point in preview]
                return _validate_ring(restored, full_shape).tolist(), changed
            index = int(retraces[0])
            if min(np.linalg.norm(previous[index]), np.linalg.norm(following[index])) > max_span:
                break
            preview = np.delete(preview, index, axis=0)
        else:
            i, j = crossing
            point = _intersection_point(preview[i], preview[(i+1) % len(preview)],
                                        preview[j], preview[(j+1) % len(preview)])
            loops = [_loop_points(np.vstack([point, preview[i+1:j+1]])),
                     _loop_points(np.vstack([point, preview[j+1:], preview[:i+1]]))]
            areas = [_loop_area(loop) for loop in loops]
            small, large = sorted(range(2), key=lambda k: (areas[k], len(loops[k])))
            area_reference = max(area_reference, sum(areas)) if not changed else area_reference
            if (len(loops[large]) < 3 or
                    np.max(np.ptp(loops[small], axis=0)) > max_span or
                    removed_area + areas[small] > .01*area_reference):
                break
            removed_area += areas[small]
            preview = loops[large]
        changed = True
    raise ValueError('This crossing is too large to clean up automatically. '
                     'Move the crossing vertices apart or redraw that part of the boundary.')


def repair_region_crossings(regions, full_shape, grid_shape, max_span=24.):
    """Repair only invalid rings; region overlaps and hole checks stay strict."""
    repaired = copy.deepcopy(regions)
    changed = False
    for region in repaired:
        rings = [region['outer']] + region.get('holes', [])
        for index, ring in enumerate(rings):
            try:
                _validate_ring(ring, full_shape)
            except ValueError as exc:
                if 'self-intersects' not in str(exc) and 'doubles back' not in str(exc):
                    raise
                rings[index], did_change = repair_small_crossings(
                    ring, full_shape, grid_shape, max_span=max_span)
                changed = changed or did_change
        region['outer'], region['holes'] = rings[0], rings[1:]
    return repaired, changed


def _rings_touch(a, b):
    b_ends = np.roll(b, -1, axis=0)
    return any(np.any(_intersects(p, q, b, b_ends))
               for p, q in zip(a, np.roll(a, -1, axis=0)))


def _inside(point, ring):
    return cv2.pointPolygonTest(ring.astype(np.float32), tuple(map(float, point)), False) > 0


def validate_regions(regions, full_shape):
    if not regions:
        raise ValueError('Draw at least one closed tumor region before accepting.')
    if len(regions) > 65535:
        raise ValueError('At most 65535 tumor regions are supported.')
    cleaned, outers = [], []
    for i, region in enumerate(regions):
        outer = _validate_ring(region['outer'], full_shape)
        for other in outers:
            if _rings_touch(outer, other) or _inside(outer[0], other) or _inside(other[0], outer):
                raise ValueError('Tumor regions overlap or touch. Draw separate nonoverlapping regions.')
        holes = []
        for points in region.get('holes', []):
            hole = _validate_ring(points, full_shape)
            if _rings_touch(outer, hole) or not all(_inside(p, outer) for p in hole):
                raise ValueError('An excluded hole must be strictly inside its tumor region.')
            for other in holes:
                if _rings_touch(hole, other) or _inside(hole[0], other) or _inside(other[0], hole):
                    raise ValueError('Excluded holes must not overlap or touch.')
            holes.append(hole)
        outers.append(outer)
        cleaned.append(dict(outer=outer.tolist(), holes=[h.tolist() for h in holes]))
    return cleaned


def rasterize_regions(regions, full_shape, grid_shape):
    regions = validate_regions(regions, full_shape)
    h, w = map(int, grid_shape)
    if h <= 0 or w <= 0 or max(h, w) > 16384 or h > full_shape[0] or w > full_shape[1]:
        raise ValueError('Invalid manual tumor analysis grid dimensions.')
    labels = np.zeros((h, w), dtype=np.uint16)
    scale = np.array([w / full_shape[1], h / full_shape[0]])
    def pixels(ring):
        return np.clip(np.rint(np.asarray(ring)*scale), [0, 0], [w-1, h-1]).astype(np.int32)
    for index, region in enumerate(regions, 1):
        outer = pixels(region['outer'])
        if abs(cv2.contourArea(outer)) == 0:
            raise ValueError(f'T{index} disappears at the drawing resolution. Zoom/detail requires a larger preview.')
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [outer], 1)
        hole_interior = (cv2.erode(mask, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT,
                                  borderValue=0) if region['holes'] else None)
        seen_holes = np.zeros((h, w), dtype=np.uint8) if region['holes'] else None
        for hole in region['holes']:
            hole_pixels = pixels(hole)
            if abs(cv2.contourArea(hole_pixels)) == 0:
                raise ValueError(f'A hole in T{index} disappears at the drawing resolution.')
            hole_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(hole_mask, [hole_pixels], 1)
            occupied = hole_mask.astype(bool)
            if np.any(hole_interior[occupied] == 0) or np.any(seen_holes[occupied]):
                raise ValueError(f'A hole in T{index} touches another boundary at the drawing resolution.')
            seen_holes[occupied] = 1
            mask[occupied] = 0
        if not mask.any():
            raise ValueError(f'T{index} disappears at the drawing resolution.')
        if np.any(labels[mask.astype(bool)]):
            raise ValueError('Tumor regions touch at the drawing resolution. Increase separation or preview size.')
        labels[mask.astype(bool)] = index
    return labels


def make_geojson(regions, identity, grid_shape):
    regions = validate_regions(regions, (identity['height'], identity['width']))
    features = []
    for index, region in enumerate(regions, 1):
        rings = [region['outer']] + region['holes']
        # RFC 7946 winding (also understood by QuPath): exterior CCW, holes CW.
        closed = []
        for ri, ring in enumerate(rings):
            pts = np.asarray(ring)
            positive = np.sum(_cross(pts, np.roll(pts, -1, axis=0))) > 0
            if positive != (ri == 0):
                ring = list(reversed(ring))
            closed.append(ring + [ring[0]])
        features.append(dict(type='Feature', id=f'T{index}', geometry=dict(type='Polygon', coordinates=closed),
                             properties=dict(objectType='annotation', name=f'T{index}',
                                             tumor_mask_source='manual_drawn',
                                             classification=dict(name='Tumor', colorRGB=0xFFE63946-(1 << 32)))))
    return dict(type='FeatureCollection', features=features,
                **{METADATA_KEY: dict(algorithm_version=VERSION, source='manual_drawn',
                                      qc_status='user_defined', slide=identity,
                                      grid_shape=list(grid_shape), coordinate_system='level0_pixels')})


def read_annotations(path, identity=None, grid_shape=None):
    with open(path, encoding='utf-8-sig') as stream:
        doc = json.load(stream)
    if doc.get('type') != 'FeatureCollection':
        raise ValueError('Expected a GeoJSON FeatureCollection of tumor polygons.')
    meta = doc.get(METADATA_KEY)
    if identity is None:
        if not meta:
            raise ValueError('Slide identity is required for an external GeoJSON.')
        identity = meta['slide']
    if meta:
        if meta.get('algorithm_version') != VERSION:
            raise ValueError('Unsupported manual tumor annotation version.')
        validate_identity(meta['slide'], identity)
        grid_shape = tuple(meta['grid_shape'])
    if grid_shape is None:
        grid_shape = preview_shape((identity['height'], identity['width']))
    regions = []
    for feature in doc.get('features', []):
        geometry = feature.get('geometry') or {}
        if geometry.get('type') != 'Polygon':
            raise ValueError('Manual tumor imports require Polygon features (one feature per tumor).')
        rings = geometry.get('coordinates', [])
        if not rings:
            raise ValueError('Empty tumor polygon.')
        regions.append(dict(outer=_ring(rings[0]).tolist(), holes=[_ring(r).tolist() for r in rings[1:]]))
    full_shape = (identity['height'], identity['width'])
    labels = rasterize_regions(regions, full_shape, grid_shape)
    return dict(regions=validate_regions(regions, full_shape), labels=labels,
                grid_shape=tuple(grid_shape), identity=identity, outcome='accepted',
                source='manual_drawn', qc_status='user_defined', algorithm_version=VERSION)


def is_native_annotation(path):
    with open(path, encoding='utf-8-sig') as stream:
        return METADATA_KEY in json.load(stream)


def _atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(prefix='.'+path.name+'.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(handle, 'wb') as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_json(path, value):
    _atomic(path, lambda stream: stream.write(json.dumps(value, indent=2, allow_nan=False).encode('utf-8')))


def decision_paths(output_dir, slide_name):
    stem = Path(output_dir) / f'{slide_name}_manual_tumor'
    return dict(annotation=Path(str(stem)+'.geojson'), state=Path(str(stem)+'_state.json'),
                mask=Path(str(stem)+'_labels.npz'), preview=Path(str(stem)+'_preview.png'))


def save_decision(output_dir, slide_name, identity, grid_shape, regions=None, thumbnail=None):
    paths = decision_paths(output_dir, slide_name)
    accepted = regions is not None
    state = dict(algorithm_version=VERSION, slide=identity, grid_shape=list(grid_shape),
                 outcome='accepted' if accepted else 'skipped',
                 source='manual_drawn' if accepted else 'manual_skipped',
                 qc_status='user_defined' if accepted else 'manual_skipped')
    result = dict(state, identity=identity)
    if accepted:
        labels = rasterize_regions(regions, (identity['height'], identity['width']), grid_shape)
        doc = make_geojson(regions, identity, grid_shape)
        atomic_json(paths['annotation'], doc)
        state['annotation_sha256'] = hashlib.sha256(paths['annotation'].read_bytes()).hexdigest()
        _atomic(paths['mask'], lambda stream: np.savez_compressed(stream, labels=labels,
                                                               grid_shape=np.array(grid_shape)))
        if thumbnail is not None:
            preview = boundary_preview(thumbnail, labels)
            ok, data = cv2.imencode('.png', cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
            if not ok:
                raise OSError('Could not encode manual tumor boundary preview.')
            _atomic(paths['preview'], lambda stream: stream.write(data.tobytes()))
        result.update(regions=copy.deepcopy(regions), labels=labels)
    # Commit the decision last. Incomplete exports cannot masquerade as accepted.
    atomic_json(paths['state'], state)
    return result


def load_decision(output_dir, slide_name, identity):
    paths = decision_paths(output_dir, slide_name)
    if not paths['state'].is_file():
        return None
    state = json.loads(paths['state'].read_text(encoding='utf-8'))
    if state.get('algorithm_version') != VERSION:
        raise ValueError('Unsupported manual tumor decision version.')
    validate_identity(state['slide'], identity)
    if state['outcome'] == 'skipped':
        return dict(state, identity=identity)
    if state['outcome'] != 'accepted':
        raise ValueError('Invalid manual tumor annotation decision.')
    if hashlib.sha256(paths['annotation'].read_bytes()).hexdigest() != state.get('annotation_sha256'):
        raise ValueError('Saved manual tumor annotation changed after acceptance. '
                         'Use --tumor_annotations to load a revised file explicitly.')
    return read_annotations(paths['annotation'], identity)


def boundary_preview(thumbnail, labels):
    out = np.asarray(thumbnail, dtype=np.uint8).copy()
    if tuple(out.shape[:2]) != tuple(labels.shape):
        out = cv2.resize(out, (labels.shape[1], labels.shape[0]))
    for index in np.unique(labels):
        if not index:
            continue
        mask = (labels == index).astype(np.uint8)
        out[mask.astype(bool)] = (0.75*out[mask.astype(bool)] + 0.25*np.array([230, 57, 70])).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (230, 57, 70), 2)
        y, x = np.nonzero(mask)
        for color, width in [((0, 0, 0), 3), ((255, 255, 255), 1)]:
            cv2.putText(out, f'T{index}', (int(x.mean()), int(y.mean())), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, color, width, cv2.LINE_AA)
    return out


def analysis_result(decision):
    labels = decision['labels']
    areas, centroids = [], []
    for index in range(1, int(labels.max())+1):
        y, x = np.nonzero(labels == index)
        areas.append(int(len(x)))
        centroids.append((float(x.mean()), float(y.mean())))
    return labels, labels, labels, len(areas), areas, centroids


def prepare_manual_annotation(image_handler, image_path, output_dir, max_dim=4096,
                              batch_position=None, annotation_path=None, editor=None):
    """Reuse a committed decision, or open one slide-local drawing session."""
    full_shape = (image_handler.height, image_handler.width)
    identity = slide_identity(image_path, full_shape)
    slide_name = Path(image_path).stem
    if annotation_path:
        decision = read_annotations(annotation_path, identity)
    else:
        decision = load_decision(output_dir, slide_name, identity)
    if decision and decision['outcome'] == 'skipped':
        return decision, None
    from roi_guidance import _build_thumbnail
    if decision:
        grid_shape = tuple(decision['grid_shape'])
    else:
        grid_shape = preview_shape(full_shape, max_dim)
    thumbnail, _, _ = _build_thumbnail(image_handler, max(grid_shape))
    if thumbnail.shape[:2] != grid_shape:
        thumbnail = cv2.resize(thumbnail, (grid_shape[1], grid_shape[0]))
    if decision:
        if annotation_path:
            decision = save_decision(output_dir, slide_name, identity, grid_shape,
                                     decision['regions'], thumbnail)
        return decision, thumbnail
    if editor is None:
        from tumor_annotation_editor import draw_tumor_boundaries
        editor = draw_tumor_boundaries
    regions = editor(thumbnail, identity, grid_shape, batch_position=batch_position)
    decision = save_decision(output_dir, slide_name, identity, grid_shape, regions, thumbnail)
    return decision, thumbnail
