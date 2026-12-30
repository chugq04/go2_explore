"""Camera mission on a world-zero lattice. No simulator or reference-map inputs.

Measured laser endpoints propose obligations, never votes. Missing geometry,
weak camera observations and unsupported visibility all remain unresolved.
The online result concerns discrete sensor evidence under the room model only.
"""
from dataclasses import dataclass
import math
import numpy as np
from scipy import ndimage as ndi


def components(mask):
    """Face-connected components. One missing cell still blocks completion."""
    labels, n = ndi.label(mask)
    counts = np.bincount(labels.ravel())[1:]
    largest = int(counts.max()) if n else 0
    return dict(components=int(n), largest_cells=largest)


def summarize(target, confirmed):
    missing = target & ~confirmed
    return dict(targets=int(target.sum()), missing=int(missing.sum()),
                confirmed=int((target & confirmed).sum()), **components(missing))


@dataclass(frozen=True)
class CameraStatus:
    state: str
    reasons: tuple
    observed_at: float
    stable_for_s: float
    audit: dict

    def report(self):
        return dict(state=self.state, reasons=self.reasons, observed_at=self.observed_at,
                    stable_for_s=self.stable_for_s, **self.audit)


class CameraObjective:
    def __init__(self, grid, camera, config):
        self.resolution = camera.resolution
        self.stable_s = float(config['stable_seconds'])
        self.band = tuple(config['view_height_band_m'])
        if (self.band[0] != 0 or self.band[1] > grid.upper[2]+1e-8
                or self.band[1] <= 0 or grid.ground_z != 0
                or camera.floor_tolerance != grid.floor_tolerance):
            raise ValueError('Camera task requires a level floor and a mapped height band')
        self.origin = np.floor(grid.origin[:2]/self.resolution).astype(int)
        shape = np.ceil(grid.upper[:2]/self.resolution).astype(int) - self.origin
        # Layer zero is the floor, layer k+1 the k-th nonfloor XYZ bin.
        self.targets = np.zeros((*shape, 1+math.ceil(self.band[1]/self.resolution)), bool)
        self.floor_tolerance = camera.floor_tolerance
        self.reset()

    def reset(self):
        # Explicit retry keeps all previous obligations and real observations.
        self.result = None
        self.since = None
        self.last_signature = None
        self.gaps = None
        self.last_confirmed = None

    def add_geometry(self, points):
        """Monotone target set, including single returns. No surface deletion."""
        p = points[np.isfinite(points).all(axis=1)]
        p = p[(p[:,2] >= -self.floor_tolerance) & (p[:,2] < self.band[1])]
        ids = np.floor(p/self.resolution).astype(int)
        ids[:,:2] -= self.origin
        ids[:,2] += 1
        ids[abs(p[:,2]) <= self.floor_tolerance,2] = 0
        valid = ((ids >= 0) & (ids < self.targets.shape)).all(axis=1)
        ix = tuple(ids[valid].T)
        self.targets[ix] = True

    def _votes(self, ledger):
        confirmed = np.zeros_like(self.targets)
        for floor, records in ((True, ledger.floor_records), (False, ledger.nonfloor_records)):
            if not records:
                continue
            ids = np.asarray(list(records), dtype=int)
            values = np.fromiter(records.values(), dtype=np.int64)
            ids[:,:2] -= self.origin
            ids[:,2] = 0 if floor else ids[:,2]+1
            valid = ((ids >= 0) & (ids < self.targets.shape)).all(axis=1)
            if not floor:
                valid &= ids[:,2] > 0
            # Additional real camera hits can expose new weak targets.
            # Never merge one or two votes from opposite sides of z=0.
            self.targets[tuple(ids[valid].T)] = True
            confirmed[tuple(ids[valid & (values >= ledger.required_frames)].T)] = True
        return confirmed

    def assess(self, e):
        ledger = e.camera_coverage
        confirmed = self._votes(ledger)
        self.last_confirmed = confirmed
        floor = self.targets[:,:,0]
        surface = self.targets[:,:,1:]
        lower = np.arange(surface.shape[2])*self.resolution
        roof = surface[:,:,(lower < .85) & (lower+self.resolution > .65)].any(axis=2)
        self.gaps = floor & ~confirmed[:,:,0]
        unknown = None
        if e.view_masks is not None and e.view_masks['task'].any():
            # Only geometry bookkeeping. Neither a LiDAR state transition nor
            # an inferred material cell can stand in for a camera observation.
            unknown = int((e.view_masks['task'] & ~e.view_masks['observed']).sum())
        return dict(metric='camera_discrete_targets_v1', fraction=None,
                    reference_denominator=None, resolution_m=self.resolution,
                    required_frames=ledger.required_frames, height_band_m=self.band,
                    boundary_trusted=bool(e.boundary_trusted), unknown_geometry_units=unknown,
                    floor=summarize(floor,confirmed[:,:,0]),
                    low_roof_floor=summarize(floor & roof,confirmed[:,:,0]),
                    nonfloor=summarize(surface,confirmed[:,:,1:]),
                    unobservable_targets_exempted=0)

    def save(self, path):
        """Export exact target and evidence masks for post-run auditing."""
        np.savez_compressed(path, targets=self.targets, confirmed=self.last_confirmed,
                            origin_xy_cells=self.origin, resolution_m=self.resolution,
                            floor_layer=0, nonfloor_z_index_offset=1)

    def update(self, e, now, stop_reason=None):
        audit = self.assess(e)
        last = e.camera_coverage.last_hit_stamp
        reasons = []
        if not e.boundary_trusted:
            reasons.append('boundary_unconfirmed')
        if audit['unknown_geometry_units'] != 0:
            reasons.append('unresolved_geometry')
        for key in ('floor','nonfloor'):
            if not audit[key]['targets']:
                reasons.append(key+'_targets_unavailable')
            if audit[key]['missing']:
                reasons.append(key+'_gaps')
        if last is None or not 0 <= now-last <= .6:
            reasons.append('camera_stale_or_absent')
        if e.manual or e.current_conflict or e.recovery_plan is not None:
            reasons.append('manual_or_unsafe')
        bounds = e.inferred_bounds if e.inferred_bounds is not None else e.cfg.get('task_bounds')
        signature = (tuple(bounds) if bounds is not None else (), audit['floor']['targets'], audit['nonfloor']['targets'],
                     e.camera_coverage.fresh_since)
        if signature != self.last_signature:
            self.since = None
        self.last_signature = signature
        if e.fault or stop_reason or reasons:
            self.since = None
        elif self.since is None:
            self.since = now
        stable = 0. if self.since is None else now-self.since
        if e.fault:
            state = 'ABORTED'
            reasons.insert(0, str(e.fault))
        elif stop_reason:
            state = 'PARTIAL_UNRESOLVED'
            reasons.insert(0, stop_reason)
        elif reasons:
            state = 'EXPLORING'
        elif stable < self.stable_s:
            state = 'STABILIZING'
        else:
            state = 'COVERAGE_COMPLETE'
        self.result = CameraStatus(state,tuple(reasons),now,stable,audit)
        return self.result

    def partial(self, reason):
        r = self.result
        if r.state != 'ABORTED':
            self.result = CameraStatus('PARTIAL_UNRESOLVED',(reason,)+r.reasons,
                                       r.observed_at,0.,r.audit)
            self.since = None


def mission_state(status, home, evaluation, fault):
    """A successful protective return cannot promote a partial attempt."""
    if fault or (evaluation is not None and (evaluation['contacts'] or evaluation['fell'])):
        return 'ABORTED'
    if status is None or status.state != 'COVERAGE_COMPLETE':
        return 'PARTIAL_UNRESOLVED'
    if home is None or home.reason != 'camera_coverage_complete':
        return 'PARTIAL_UNRESOLVED'
    if not home.done:
        return 'RETURNING'
    if not home.success:
        return 'RETURN_FAILED'
    if evaluation is None:
        return 'AWAITING_PHYSICS_EVALUATION'
    return 'MISSION_COMPLETE'


def measured_geometry(grid, task_xy, band, factor):
    """Raw observation mask on the original LiDAR lattice, no material inference.

    Exactly the >=3 distinct-scans rule of ViewCoverage.evaluate_masks, with
    reductions restricted to a block-aligned task crop. No coverage lifecycle.
    """
    from .view_coverage import _aggregate_sum
    shape = tuple((n+factor-1)//factor for n in grid.shape)
    domain = np.zeros(shape,bool)
    observed = np.zeros(shape,bool)
    i,j = np.nonzero(task_xy)
    z = grid.origin[2]+np.arange(grid.shape[2])*grid.resolution
    selected = (z<band[1]-1e-9)&(z+grid.resolution>band[0]+1e-9)
    total = seen = 0
    if len(i):
        xs,ys = [slice(int(q.min()//factor),int(q.max()//factor)+1) for q in (i,j)]
        fine = tuple(slice(s.start*factor,s.stop*factor) for s in (xs,ys))
        task = task_xy[fine][:,:,None]&selected
        returns = grid.raw_hit_history[fine]>=3
        ground = grid.world_to_grid([0.,0.,grid.ground_z])[2]
        if 0<=ground<grid.shape[2]:
            returns[:,:,ground] |= grid.support_hits[fine]>=3
        measured = ((grid.free_scan_counts[fine]>=3) | returns) & task
        weights = _aggregate_sum(task,factor)
        units = _aggregate_sum(measured,factor)>0
        domain[xs,ys] = weights>0
        observed[xs,ys] = units
        total,seen = int(weights.sum()),int(weights[units].sum())
    masks = dict(task=domain, observed=observed, unknown=domain & ~observed,
                 inferred=np.zeros(shape,bool))
    diagnostic = dict(metric='lidar_measured_volume_diagnostic',fraction=seen/total if total else 0.,
                      observation_resolution_m=grid.resolution*factor,
                      task_fine_cells=total,measured_fine_cell_weight=seen)
    return masks,diagnostic
