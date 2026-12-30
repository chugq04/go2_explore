"""Sparse repeated CAMERA first-hit evidence on a fixed world-zero lattice.

The upstream camera renderer/ray caster MUST supply first visible surface hits,
with camera intrinsics, frustum, self-occlusion and external occlusion already
applied. This class cannot infer visibility from arbitrary XYZ points. It does
not ingest LiDAR evidence, carve free space, infer normals, or estimate actual
surface area. Repeated stamps give at most one vote per cell; different stamps
at the SAME pose are repeated frames, NOT proof of multiple viewpoints.
"""
import json
import math
from pathlib import Path

import numpy as np


class CameraCoverage:
    """Pickle/deepcopy-friendly sparse camera surface-voxel vote ledger.

    ``records`` maps world-zero integer cell triples to positive frame counts.
    Camera-only observation admission happens exclusively in ``observe``.
    ``counts``, ``seen`` and ``predict_gain`` are read-only queries. In particular,
    passing known LiDAR surfaces to predict_gain does NOT turn them into camera
    observations. All coordinates/ranges use metres and Euclidean range.
    """
    def __init__(self, resolution=.1, required_frames=3, min_range=.2, max_range=5.):
        vals = (resolution, min_range, max_range)
        if not all(math.isfinite(float(v)) for v in vals):
            raise ValueError('Resolution and range limits must be finite')
        if resolution <= 0 or min_range < 0 or max_range < min_range:
            raise ValueError('Require positive resolution and ordered nonnegative ranges')
        if isinstance(required_frames, (bool, np.bool_)) or not isinstance(required_frames, (int, np.integer)) or required_frames < 1:
            raise ValueError('required_frames must be a positive integer')
        self.resolution = float(resolution)
        self.required_frames = int(required_frames)
        self.min_range = float(min_range)
        self.max_range = float(max_range)
        self.records = {}
        # A low obstacle and the floor may occupy the very same 10 cm bin.
        # Keep distinct frame votes on either side of the flat-floor gate.
        self.floor_records = {}
        self.nonfloor_records = {}
        self.floor_tolerance = .035
        self.last_hit_stamp = None
        self.fresh_since = None
        # Preserve cells for each stamp so retransmitted/split frames never
        # increment an existing stamp/cell pair, even after intervening frames.
        self._stamp_cells = {}

    def __copy__(self):
        """A shallow copy is an independent snapshot, not a shared ledger."""
        other = type(self)(self.resolution, self.required_frames, self.min_range, self.max_range)
        other.records = dict(self.records)
        other.floor_records = dict(self.floor_records)
        other.nonfloor_records = dict(self.nonfloor_records)
        other.last_hit_stamp = self.last_hit_stamp
        other.fresh_since = self.fresh_since
        other._stamp_cells = {stamp: set(cells) for stamp, cells in self._stamp_cells.items()}
        return other

    def snapshot(self):
        """Return an independent, pickleable read/write ledger snapshot."""
        return self.__copy__()

    @staticmethod
    def _points(points):
        p = np.asarray(points, dtype=float)
        if p.shape == (0,):
            p = p.reshape(0, 3)
        if p.ndim != 2 or p.shape[1] != 3:
            raise ValueError('Expected Nx3 world-coordinate endpoints')
        return p

    def _keys(self, points):
        """Safe integer keys for finite, representable points; invalid -> None."""
        out = []
        for p in points:
            if not np.isfinite(p).all():
                out.append(None)
                continue
            scaled = p / self.resolution
            if not np.isfinite(scaled).all():
                out.append(None)
                continue
            # Python integers avoid int64 wrap for very large finite coordinates.
            out.append(tuple(math.floor(float(v)) for v in scaled))
        return out

    @property
    def frames(self):
        """Number of distinct admitted timestamps, including empty frames."""
        return len(self._stamp_cells)

    def observe(self, points_world, camera_origin, stamp):
        """Record upstream first-hit endpoints; one vote per stamp and cell.

        Range limits include both endpoints. Empty/fully filtered frames still
        count as frames, never as visible cells. Split packets with the same
        stamp may add previously absent cells but never repeat a cell's vote.
        """
        p = self._points(points_world)
        origin = np.asarray(camera_origin, dtype=float)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError('camera_origin must be finite XYZ')
        if isinstance(stamp, (bool, np.bool_)) or not np.isscalar(stamp):
            raise ValueError('stamp must be a finite scalar timestamp')
        stamp = float(stamp)
        if not math.isfinite(stamp):
            raise ValueError('stamp must be a finite scalar timestamp')
        finite = np.isfinite(p).all(axis=1)
        p = p[finite]
        with np.errstate(over='ignore', invalid='ignore'):
            distance = np.linalg.norm(p - origin, axis=1)
        p = p[np.isfinite(distance) & (distance >= self.min_range) & (distance <= self.max_range)]
        with np.errstate(over='ignore'):
            scaled = p / self.resolution
        if np.all(np.abs(scaled) < 2**60):
            keys = map(tuple, np.floor(scaled).astype(np.int64).tolist())
        else:
            keys = self._keys(p)
        typed = {(k, ground) for k, ground in zip(keys, (abs(p[:,2]) <= self.floor_tolerance).tolist())
                 if k is not None}
        cells = {k for k, _ in typed}
        previous = self._stamp_cells.setdefault(stamp, set())
        new = cells - {k for k, _ in previous}
        for cell, ground in typed - previous:
            counts = self.floor_records if ground else self.nonfloor_records
            counts[cell] = counts.get(cell, 0) + 1
        for cell in new:
            self.records[cell] = self.records.get(cell, 0) + 1
        previous.update(typed)
        if cells and (self.last_hit_stamp is None or stamp > self.last_hit_stamp):
            if self.last_hit_stamp is None or stamp - self.last_hit_stamp > .6:
                self.fresh_since = stamp
            self.last_hit_stamp = stamp
        return dict(accepted_surface_cells=len(cells), new_cell_frame_votes=len(new),
                    frames=self.frames, confirmed_surface_voxels=self._confirmed_count())

    def counts(self, points_world):
        """Camera votes at each point; invalid coordinates return zero."""
        keys = self._keys(self._points(points_world))
        return np.asarray([self.records.get(k, 0) if k is not None else 0 for k in keys], dtype=np.int64)

    def seen(self, points_world):
        """True only where camera votes meet required_frames (not merely one hit)."""
        return self.counts(points_world) >= self.required_frames

    def predict_gain(self, points_world, weights=None):
        """Read-only remaining-vote reward over UNIQUE candidate surface cells.

        Unseen cells score required_frames (default 3), one-frame cells score
        one less, confirmed cells score zero. Optional finite nonnegative per-
        point weights scale reward; duplicate-cell weights use their maximum,
        not a sum that could reward oversampling one surface. This prediction
        applies no range/frustum/occlusion test: the caller supplies candidates
        from its own visibility model. It creates no observed/free evidence.
        """
        points = self._points(points_world)
        if weights is None:
            w = np.ones(len(points), dtype=float)
        else:
            w = np.asarray(weights, dtype=float)
            if w.shape != (len(points),) or not np.isfinite(w).all() or (w < 0).any():
                raise ValueError('weights must be a finite nonnegative N-vector')
        cells = {}
        for key, weight in zip(self._keys(points), w):
            if key is not None:
                cells[key] = max(cells.get(key, 0.), float(weight))
        return float(sum(weight * max(0, self.required_frames - self.records.get(key, 0))
                         for key, weight in cells.items()))

    def _confirmed_count(self):
        return sum(count >= self.required_frames for count in self.records.values())

    def report(self):
        confirmed = self._confirmed_count()
        return dict(metric='camera_first_hit_surface_voxel_evidence_v1',
                    resolution_m=self.resolution, required_frames=self.required_frames,
                    min_range_m=self.min_range, max_range_m=self.max_range,
                    lattice_origin_world_m=[0., 0., 0.], frames=self.frames,
                    sampled_surface_voxels=len(self.records),
                    floor_height_tolerance_m=self.floor_tolerance,
                    last_hit_stamp=self.last_hit_stamp,
                    confirmed_surface_voxels=confirmed,
                    sampled_surface_area_proxy_m2=confirmed * self.resolution ** 2,
                    surface_area_measure='confirmed voxel count times resolution squared; PROXY, not true surface area',
                    fraction=None, reference_denominator=None,
                    visibility='upstream camera first-hit/frustum/occlusion required',
                    distinct_viewpoints_claimed=False, normals_used=False,
                    unknown_free_observed_claimed=False, lidar_counts_as_camera=False)

    def export(self):
        """Independent sorted arrays; cells are integer indices, not centres."""
        keys = sorted(self.records)
        # Ordinary simulation coordinates must fit int64 in the portable NPZ.
        cells = np.asarray(keys, dtype=np.int64).reshape(-1, 3)
        votes = np.asarray([self.records[key] for key in keys], dtype=np.int64)
        return dict(cells=cells, counts=votes, origin=np.zeros(3),
                    floor_counts=np.asarray([self.floor_records.get(k,0) for k in keys],dtype=np.int64),
                    nonfloor_counts=np.asarray([self.nonfloor_records.get(k,0) for k in keys],dtype=np.int64),
                    resolution=np.asarray(self.resolution), metadata=self.report())

    def save(self, folder_or_path):
        """Write NPZ arrays plus embedded and sidecar JSON metadata.

        A .npz argument names the archive; otherwise it names a directory and
        the archive is camera_coverage.npz. Export is an evidence summary, not
        a resume/checkpoint format for timestamp deduplication; pickle/deepcopy
        preserves the complete ledger including stamp-cell vote identities.
        """
        path = Path(folder_or_path)
        if path.suffix.lower() != '.npz':
            path = path / 'camera_coverage.npz'
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.export()
        metadata = json.dumps(data.pop('metadata'), indent=2, allow_nan=False)
        np.savez_compressed(str(path), metadata_json=np.asarray(metadata), **data)
        path.with_suffix('.json').write_text(metadata + '\n', encoding='utf-8')
        return path
