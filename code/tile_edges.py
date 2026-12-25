"""Internal tile-edge exclusion, one-pass recovery and exact raster measurements.

These are scientific corrections to legacy stitching. No missing cell shape is
invented: only actual complete matching predictions can enter the recovery pass.
"""

import math
import threading
from dataclasses import dataclass, field

import numpy as np

POLICIES = ("recover_internal", "exclude_internal", "legacy")


class TileEdgeRecoveryError(RuntimeError):
    """A recovery failure that must not be swallowed by primary WSI workers."""


def edge_flags(boxes, masks, x, y, slide_shape):
    """Return a Boolean vector on the input's NumPy/Torch device before NMS.

    Boxes within one level-zero pixel, or actual mask pixels on an internal
    border, indicate an incomplete view. Physical slide borders are exempt.
    """
    height, width = masks.shape[-2:]
    slide_height, slide_width = slide_shape
    flags = boxes[:, 0] < 0  # An all-false vector for valid clipped boxes.
    if x > 0:
        flags = flags | (boxes[:, 0] <= 1) | masks[:, :, 0].any(axis=1)
    if y > 0:
        flags = flags | (boxes[:, 1] <= 1) | masks[:, 0, :].any(axis=1)
    if x + width < slide_width:
        flags = flags | (boxes[:, 2] >= width - 1) | masks[:, :, -1].any(axis=1)
    if y + height < slide_height:
        flags = flags | (boxes[:, 3] >= height - 1) | masks[:, -1, :].any(axis=1)
    return flags


def mask_spans(mask, x, y, slide_width):
    """Sorted global row spans, including masks with holes/disconnected parts."""
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return np.empty((0, 2), dtype=np.int64), None
    y1, y2 = int(rows.min()), int(rows.max()) + 1
    x1, x2 = int(cols.min()), int(cols.max()) + 1
    crop = np.pad(np.asarray(mask[y1:y2, x1:x2], dtype=bool), ((0, 0), (1, 1)))
    starts_y, starts_x = np.nonzero(crop[:, 1:] & ~crop[:, :-1])
    _, ends_x = np.nonzero(crop[:, :-1] & ~crop[:, 1:])
    base = (starts_y.astype(np.int64) + y + y1) * slide_width + x + x1
    spans = np.column_stack((base + starts_x, base + ends_x)).astype(np.int64)
    return spans, (y + y1, x + x1, y + y2, x + x2)


def span_intersection(a, b):
    i = j = total = 0
    while i < len(a) and j < len(b):
        total += max(0, min(int(a[i, 1]), int(b[j, 1])) - max(int(a[i, 0]), int(b[j, 0])))
        if a[i, 1] < b[j, 1]:
            i += 1
        else:
            j += 1
    return total


@dataclass
class RecoveryRequest:
    x: int
    y: int
    width: int
    height: int
    anchors: list = field(default_factory=list)

    def select(self, candidates):
        """Candidates are (input_index, global_spans); ties use input order."""
        selected, unmatched = set(), 0
        for spans, area, _bbox in self.anchors:
            best = max(
                ((span_intersection(spans, other), -int(index)) for index, other in candidates),
                default=(0, 0),
            )
            if best[0] * 2 >= area:
                selected.add(-best[1])
            else:
                unmatched += 1
        return sorted(selected), unmatched


class RecoveryPlan:
    """Thread-safe bounded primary-view capture; recovery never recurses."""

    def __init__(self, policy, slide_shape, max_bytes=128 * 1024**2, max_views=100_000):
        if policy not in POLICIES:
            raise ValueError(f"Unknown tile-edge policy: {policy}")
        self.policy = policy
        self.slide_shape = slide_shape
        self.max_bytes, self.max_views = max_bytes, max_views
        self.requests = {}
        self.excluded_views = self.clipped_views = self.bytes = 0
        self._lock = threading.Lock()

    def observe(self, boxes, masks, scores, flags, x, y, confidence):
        """Observe validated CPU arrays from a primary window before NMS/area."""
        if self.policy == "legacy":
            return
        eligible = np.flatnonzero(flags & (scores > confidence))
        with self._lock:
            self.excluded_views += len(eligible)
        if self.policy != "recover_internal":
            return
        height, width = masks.shape[-2:]
        slide_height, slide_width = self.slide_shape
        for index in eligible:
            spans, bbox = mask_spans(masks[index], x, y, slide_width)
            if bbox is None:
                continue
            box = boxes[index]
            rx = min(
                max(0, math.floor(x + (float(box[0]) + float(box[2])) / 2 - width / 2)),
                max(0, slide_width - width),
            )
            ry = min(
                max(0, math.floor(y + (float(box[1]) + float(box[3])) / 2 - height / 2)),
                max(0, slide_height - height),
            )
            with self._lock:
                if (
                    self.bytes + spans.nbytes > self.max_bytes
                    or self.clipped_views + 1 > self.max_views
                ):
                    raise TileEdgeRecoveryError(
                        "Tile-edge recovery exceeds 128 MiB/100000-view bound"
                    )
                self.bytes += spans.nbytes
                self.clipped_views += 1
                request = self.requests.setdefault(
                    (ry, rx, width, height), RecoveryRequest(rx, ry, width, height)
                )
                request.anchors.append((spans, int(np.asarray(masks[index]).sum()), bbox))

    def ordered_requests(self):
        return [self.requests[key] for key in sorted(self.requests)]


def finalize_raster(mask, parent, minimum, maximum, working_mb=64):
    """Resolve roots, measure actual row runs, then filter/remap in bounded chunks.

    Scratch scales with at most one row or working_mb, plus O(assigned labels)
    tables. Bboxes follow the existing dense path: max row/column exclusive.
    Summed overlapping detection properties are deliberately not used.
    """
    if mask.dtype != np.uint32 or mask.ndim != 2:
        raise ValueError("Final labels must be a two-dimensional uint32 raster")
    height, width = mask.shape
    if height * width * max(height, width, 1) > np.iinfo(np.int64).max:
        raise ValueError("Raster coordinate sums exceed int64 bounds")
    maximum_label = max(
        int(mask.max(initial=0)), max(parent, default=0), max(parent.values(), default=0)
    )
    roots = np.arange(maximum_label + 1, dtype=np.uint32)
    for label in range(1, maximum_label + 1):
        current, path = label, []
        while parent.get(current, current) != current:
            path.append(current)
            current = parent[current]
            if len(path) > maximum_label:
                raise ValueError("Invalid cyclic union-find parents")
        roots[label] = current
        for node in path:
            parent[node] = current

    count = len(roots)
    area = np.zeros(count, dtype=np.int64)
    x_sum, y_sum = np.zeros_like(area), np.zeros_like(area)
    min_x = np.full(count, np.iinfo(np.int64).max, dtype=np.int64)
    min_y = min_x.copy()
    max_x, max_y = np.zeros_like(area), np.zeros_like(area)
    pixels = max(1, int(float(working_mb) * 1024**2) // 128)
    rows_per_chunk = max(1, pixels // max(1, width))
    if getattr(mask, 'is_compact', False):
        blocks = mask.iter_tiles()
    else:
        blocks = ((row, 0, mask[row : row + rows_per_chunk])
                  for row in range(0, height, rows_per_chunk))
    for row, column, block in blocks:
        mapped = roots[np.asarray(block)]
        if not mapped.size:
            continue
        starts = np.empty(mapped.shape, dtype=bool)
        starts[:, 0] = True
        starts[:, 1:] = mapped[:, 1:] != mapped[:, :-1]
        offsets = np.flatnonzero(starts)
        labels = mapped.ravel()[offsets]
        ends = np.r_[offsets[1:], mapped.size]
        lengths = ends - offsets
        foreground = labels != 0
        offsets, labels, lengths = offsets[foreground], labels[foreground], lengths[foreground]
        del mapped, starts, ends, foreground
        block_width = block.shape[1]
        x, y = offsets % block_width + column, offsets // block_width + row
        np.add.at(area, labels, lengths)
        np.add.at(x_sum, labels, lengths * (2 * x + lengths - 1) // 2)
        np.add.at(y_sum, labels, lengths * y)
        np.minimum.at(min_x, labels, x)
        np.minimum.at(min_y, labels, y)
        np.maximum.at(max_x, labels, x + lengths)
        np.maximum.at(max_y, labels, y + 1)

    valid = np.flatnonzero((area > 0) & (area >= minimum) & (area <= maximum))
    valid = valid[valid != 0]
    final_ids = np.zeros(count, dtype=np.uint32)
    final_ids[valid] = np.arange(1, len(valid) + 1, dtype=np.uint32)
    remap = final_ids[roots]
    if getattr(mask, 'is_compact', False):
        mask.map_labels(remap)
    else:
        for row in range(0, height, rows_per_chunk):
            mask[row : row + rows_per_chunk] = remap[mask[row : row + rows_per_chunk]]
    areas, properties = {}, {}
    for aid, root in enumerate(valid, 1):
        value = int(area[root])
        areas[aid] = value
        properties[aid] = {
            "area": value,
            "centroid_x": int(x_sum[root]) / value,
            "centroid_y": int(y_sum[root]) / value,
            "bbox": (int(min_y[root]), int(min_x[root]), int(max_y[root]), int(max_x[root])),
        }
    return areas, list(properties), properties
