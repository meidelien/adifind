"""Lossless, bounded-cache uint32 labels for large slides.

Only occupied tiles have a payload. SQLite reuses disk pages as compressed
tiles change; decoded NumPy arrays are bounded by an LRU byte budget. Slices
are copies, so writers must explicitly assign a modified region back.
"""

from collections import OrderedDict
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import zlib

import numpy as np


class CompactLabels:
    is_compact = True
    dtype = np.dtype(np.uint32)
    ndim = 2

    def __init__(self, shape, directory=None, cache_mb=64, tile_size=512):
        self.shape = tuple(map(int, shape))
        if len(self.shape) != 2 or min(self.shape) < 0:
            raise ValueError("Expected a nonnegative two-dimensional shape")
        self.size = self.shape[0] * self.shape[1]
        self.nbytes = self.size * 4  # Logical size, not resident allocation.
        self.tile_size = int(tile_size)
        if self.tile_size < 1:
            raise ValueError("Tile size must be positive")
        self.cache_limit = int(float(cache_mb) * 1024**2)
        if self.cache_limit < self.tile_size**2 * 4:
            raise ValueError("Label cache must accommodate at least one tile")
        handle, self.path = tempfile.mkstemp(
            prefix="adifind_labels_", suffix=".sqlite", dir=directory)
        os.close(handle)
        self._db = sqlite3.connect(self.path, check_same_thread=False,
                                   isolation_level=None)
        # Disposable scratch, not a resumable analysis checkpoint.
        self._db.execute("PRAGMA journal_mode=OFF")
        self._db.execute("PRAGMA synchronous=OFF")
        self._db.execute("PRAGMA cache_size=-8192")
        self._db.execute("CREATE TABLE tiles (y INTEGER, x INTEGER, data BLOB, "
                         "PRIMARY KEY (y,x)) WITHOUT ROWID")
        self._cache = OrderedDict()
        self._dirty = set()
        self._present = set()
        self._cache_bytes = 0
        self._lock = threading.RLock()
        self._closed = False
        self.statistics = dict(backend="compact", logical_bytes=self.nbytes,
                               cache_limit_bytes=self.cache_limit,
                               cache_peak_bytes=0, scratch_peak_bytes=0,
                               tile_size=self.tile_size, scratch_removed=False)

    def __array__(self, dtype=None, copy=None):
        raise TypeError("Compact labels require bounded slices or tile iteration; "
                        "implicit full-slide NumPy conversion is disabled")

    def _check_open(self):
        if self._closed:
            raise ValueError("Label scratch is closed")

    def _tile_shape(self, key):
        y, x = (v * self.tile_size for v in key)
        return (min(self.tile_size, self.shape[0] - y),
                min(self.tile_size, self.shape[1] - x))

    def _store(self, key, tile):
        if key not in self._dirty:
            return
        if np.any(tile):
            payload = zlib.compress(tile.tobytes(order="C"), level=1)
            self._db.execute("INSERT OR REPLACE INTO tiles VALUES (?,?,?)",
                             (*key, payload))
        else:
            self._present.discard(key)
            self._db.execute("DELETE FROM tiles WHERE y=? AND x=?", key)
        self._dirty.discard(key)

    def _tile(self, key):
        self._check_open()
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        shape = self._tile_shape(key)
        needed = shape[0] * shape[1] * 4
        while self._cache and self._cache_bytes + needed > self.cache_limit:
            old, tile = self._cache.popitem(last=False)
            self._store(old, tile)
            self._cache_bytes -= tile.nbytes
        row = self._db.execute("SELECT data FROM tiles WHERE y=? AND x=?", key).fetchone()
        if row is None:
            tile = np.zeros(shape, dtype=np.uint32)
        else:
            payload = zlib.decompress(row[0])
            if len(payload) != needed:
                raise ValueError("Invalid compact label tile length")
            tile = np.frombuffer(payload, dtype=np.uint32).reshape(shape).copy()
        self._cache[key] = tile
        self._cache_bytes += tile.nbytes
        self.statistics['cache_peak_bytes'] = max(
            self.statistics['cache_peak_bytes'], self._cache_bytes)
        return tile

    def _selection(self, selection):
        if selection is Ellipsis:
            selection = (slice(None), slice(None))
        if not isinstance(selection, tuple):
            selection = (selection, slice(None))
        if len(selection) != 2:
            raise IndexError("Expected two-dimensional label indexing")
        bounds, squeeze = [], []
        for axis, (value, size) in enumerate(zip(selection, self.shape)):
            if isinstance(value, (int, np.integer)):
                value = int(value)
                if value < 0:
                    value += size
                if not 0 <= value < size:
                    raise IndexError("Label index outside raster")
                bounds.append((value, value + 1))
                squeeze.append(axis)
            elif isinstance(value, slice):
                start, stop, step = value.indices(size)
                if step != 1:
                    raise IndexError("Compact label slices require a unit step")
                bounds.append((start, max(start, stop)))
            else:
                raise IndexError("Compact labels support integer and slice indexing")
        return bounds, tuple(squeeze)

    def _regions(self, bounds):
        (y0, y1), (x0, x1) = bounds
        if y0 == y1 or x0 == x1:
            return
        side = self.tile_size
        for ty in range(y0 // side, (y1 - 1) // side + 1):
            for tx in range(x0 // side, (x1 - 1) // side + 1):
                top, left = ty * side, tx * side
                ay, by = max(y0, top), min(y1, top + side)
                ax, bx = max(x0, left), min(x1, left + side)
                yield ((ty, tx), (slice(ay-top, by-top), slice(ax-left, bx-left)),
                       (slice(ay-y0, by-y0), slice(ax-x0, bx-x0)))

    def __getitem__(self, selection):
        bounds, squeeze = self._selection(selection)
        shape = tuple(stop-start for start, stop in bounds)
        if shape[0] * shape[1] * 4 > max(self.cache_limit, 64 * 1024**2):
            raise MemoryError("Label slice exceeds the bounded working budget")
        with self._lock:
            self._check_open()
            result = np.zeros(shape, dtype=np.uint32)
            for key, source, target in self._regions(bounds):
                if key in self._present:
                    result[target] = self._tile(key)[source]
        return np.squeeze(result, axis=squeeze) if squeeze else result

    def __setitem__(self, selection, value):
        bounds, squeeze = self._selection(selection)
        shape = tuple(stop-start for start, stop in bounds)
        value = np.asarray(value, dtype=np.uint32)
        target_shape = tuple(n for axis, n in enumerate(shape) if axis not in squeeze)
        value = np.broadcast_to(value, target_shape)
        for axis in squeeze:
            value = np.expand_dims(value, axis=axis)
        with self._lock:
            self._check_open()
            for key, target, source in self._regions(bounds):
                incoming = value[source]
                if key not in self._present and not np.any(incoming):
                    continue
                tile = self._tile(key)
                tile[target] = incoming
                self._present.add(key)
                self._dirty.add(key)

    def iter_tiles(self):
        """Yield occupied tiles as bounded arrays; callers must assign changes back."""
        for key in sorted(self._present):
            with self._lock:
                tile = self._tile(key).copy()
            yield key[0] * self.tile_size, key[1] * self.tile_size, tile

    def map_labels(self, lookup):
        with self._lock:
            for key in sorted(self._present):
                tile = self._tile(key)
                tile[:] = lookup[tile]
                self._dirty.add(key)

    def max(self, initial=0):
        return max((int(tile.max(initial=initial)) for _, _, tile in self.iter_tiles()),
                   default=int(initial))

    def sample_nearest(self, ys, xs):
        result = np.zeros((len(ys), len(xs)), dtype=np.uint32)
        for key in sorted(self._present):
            y, x = (v * self.tile_size for v in key)
            height, width = self._tile_shape(key)
            y0, y1 = np.searchsorted(ys, [y, y + height])
            x0, x1 = np.searchsorted(xs, [x, x + width])
            if y0 == y1 or x0 == x1:
                continue
            with self._lock:
                tile = self._tile(key)
                result[y0:y1, x0:x1] = tile[np.ix_(ys[y0:y1]-y, xs[x0:x1]-x)]
        return result

    def storage_report(self):
        with self._lock:
            self.statistics['scratch_peak_bytes'] = max(
                self.statistics['scratch_peak_bytes'], os.path.getsize(self.path))
            self.statistics['occupied_tiles'] = len(self._present)
            return self.statistics

    def close(self):
        with self._lock:
            if self._closed:
                return
            # Analysis has finished: unflushed cache pages can simply be discarded.
            self.storage_report()
            self._db.close()
            self._cache.clear()
            self._dirty.clear()
            self._present.clear()
            self._cache_bytes = 0
            self._closed = True
            os.unlink(self.path)
            self.statistics['scratch_removed'] = True
            report = Path(self.path).parent / 'label_storage.json'
            report.write_text(json.dumps(self.statistics, indent=2)+'\n', encoding='utf-8')


def resize_labels_nearest(mask, width, height):
    """Match OpenCV INTER_NEAREST coordinates without a full-slide dtype copy."""
    from optimizations.label_projection import nearest_indices
    ys, xs = nearest_indices(mask.shape, width, height)
    if isinstance(mask, CompactLabels):
        return mask.sample_nearest(ys, xs)
    result = np.empty((height, width), dtype=np.uint32)
    rows = max(1, (8 * 1024**2) // (max(1, width) * 4))
    for start in range(0, height, rows):
        result[start:start+rows] = mask[np.ix_(ys[start:start+rows], xs)]
    return result
