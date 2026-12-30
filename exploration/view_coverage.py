"""Explicit sensor-view coverage, distinct from collision/free-column coverage.

Task units are a declared physical observation lattice (default 10cm). A unit is
*view-observed* when at least one of its fine 5cm cells has >=3 distinct REAL free
ray or return frames. That does NOT prove its entire volume free and NEVER grants
navigation permission. Votes from eight subcells are not summed into fake frames.

The fixed task's full 3-D volume stays in the denominator. Raw observed free,
observed returns, strictly inferred material interiors and unexplained unknown
are separate accounts. Unreachable space is never deleted. A measured open
surface (e.g. a tabletop) is not an extruded solid column. Interior inference is
only a closed shell of >=3-frame fine occupied voxels, with 26-connected exterior
background, no morphological closing, bounded cavity size, and NO real-free
contradiction anywhere in that cavity. This is a finite-resolution closed-shell
model, not CAD/material knowledge below the fine voxel scale. Inferred material
is separately reported and never relabelled as raw observation.

The module only evaluates observations. It has no MuJoCo, ROS, geometry truth or
planner access. Caller-provided hit/free counters MUST count distinct timestamped
scans, not rays/batches. Unknown never becomes solid because it is inaccessible.
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple
import numpy as np
from scipy import ndimage as ndi

from .coverage import CoverageState


@dataclass(frozen=True)
class ViewCoverageResult:
    state: CoverageState
    observed_fraction: float
    explained_fraction: float
    task_volume_m3: float
    observed_volume_m3: float
    inferred_material_volume_m3: float
    unknown_volume_m3: float
    largest_unknown_component_m3: float
    max_unknown_diameter_m: float
    observed_free_units: int
    observed_return_units: int
    inferred_material_units: int
    unknown_units: int
    meaningful_reachable: int
    meaningful_unreachable: int
    stable_for_s: float
    reasons: Tuple[str, ...]
    observation_resolution_m: float
    fine_resolution_m: float
    raw_surface_diagnostics: dict
    closed_shell_diagnostics: dict
    task_mask: np.ndarray = field(repr=False,compare=False)
    observed_mask: np.ndarray = field(repr=False,compare=False)
    inferred_mask: np.ndarray = field(repr=False,compare=False)
    unknown_mask: np.ndarray = field(repr=False,compare=False)

    @property
    def complete(self):return self.state == CoverageState.COVERAGE_COMPLETE

    def report(self):
        """JSON-safe scalar report; masks are deliberately separate data products."""
        fields = ('state','observed_fraction','explained_fraction','task_volume_m3',
                  'observed_volume_m3','inferred_material_volume_m3','unknown_volume_m3',
                  'largest_unknown_component_m3','max_unknown_diameter_m',
                  'observed_free_units','observed_return_units','inferred_material_units',
                  'unknown_units','meaningful_reachable','meaningful_unreachable',
                  'stable_for_s','reasons','observation_resolution_m','fine_resolution_m',
                  'raw_surface_diagnostics','closed_shell_diagnostics')
        result={k:getattr(self,k) for k in fields}
        result.update(metric='sensor_view_coverage_v1',
            observation_definition='one fine cell has >=required distinct-frame free-or-return votes; coarse unit is seen, NOT proven entirely free',
            inferred_material_counts_as_raw_observation=False,
            navigation_authorized_by_this_metric=False)
        return result


def _bool_mask(value,shape=None):
    a=np.asarray(value)
    if a.ndim != 3 or (shape is not None and a.shape!=shape) or a.dtype!=np.bool_:
        raise ValueError('Expected matching 3-D boolean task/occupancy mask')
    return a


def _aggregate_sum(a,factor):
    """Integer-aligned fixed lattice, origin never shifted or cropped to evidence."""
    if factor==1:return a.copy()
    if factor==2 and a.dtype.kind in 'bui' and all(n%2==0 for n in a.shape):
        # Same eight integer votes, without the large strided reduce temporary.
        out=np.zeros(tuple(n//2 for n in a.shape),np.int64 if a.dtype.kind=='i' else np.uint64)
        for i in (0,1):
            for j in (0,1):
                for k in (0,1):out+=a[i::2,j::2,k::2]
        return out
    padded_shape=tuple(((n+factor-1)//factor)*factor for n in a.shape)
    padded=np.zeros(padded_shape,dtype=a.dtype)
    padded[tuple(slice(0,n) for n in a.shape)]=a
    nx,ny,nz=(n//factor for n in padded_shape)
    return padded.reshape(nx,factor,ny,factor,nz,factor).sum(axis=(1,3,5))


def infer_closed_interiors(occupied,any_free,fine_resolution,max_cavity_m3=2.,max_cavity_extent_m=2.5):
    """Infer only uncontradicted voids fully sealed by measured fine occupied cells.

    Returns a NEW boolean interior mask and diagnostics, never a mutation of any
    occupancy/free evidence. Background uses 26-connectivity: diagonal cracks are
    openings, not silently bridged surfaces. Exterior unknown is NOT material.
    """
    occupied=_bool_mask(occupied)
    free=_bool_mask(any_free,occupied.shape)
    result=np.zeros_like(occupied)
    if not np.isfinite(fine_resolution) or fine_resolution<=0:raise ValueError('Positive fine resolution required')
    if max_cavity_m3<=0 or max_cavity_extent_m<=0:raise ValueError('Invalid closed-shell limits')
    # A measured surface voxel naturally contains both the return and part of
    # the preceding free ray at finite resolution. Confirmed ACTIVE occupancy
    # is authoritative at that boundary (as it is for navigation); this is not
    # evidence that a ray passed through the unknown material interior.
    # Any real-free vote INSIDE a candidate cavity still rejects the whole
    # cavity below. Explicitly cleared active occupancy cannot re-seal it.
    barrier=occupied.copy()
    where=np.argwhere(barrier)
    summary=dict(cavities=0,accepted=0,free_contradiction=0,too_large=0,
                 inferred_fine_voxels=0,connectivity=26,morphological_closing=False,
                 mixed_free_and_return_boundary_voxels=int((occupied&free).sum()),
                 boundary_rule='confirmed active return dominates same-voxel beam sampling; any interior free rejects cavity')
    if not len(where):return result,summary
    lo=where.min(axis=0);hi=where.max(axis=0)+1
    # Include an actual exterior background layer. Padding does not close a hole.
    slices=tuple(slice(max(0,a-1),min(n,b+1)) for a,b,n in zip(lo,hi,occupied.shape))
    local=barrier[slices]
    holes=ndi.binary_fill_holes(local,structure=np.ones((3,3,3),bool)) & ~local
    labels,count=ndi.label(holes,structure=np.ones((3,3,3),bool))
    summary['cavities']=int(count)
    target=result[slices];free_local=free[slices]
    for label,sl in enumerate(ndi.find_objects(labels),1):
        if sl is None:continue
        component=labels[sl]==label
        count_cells=int(component.sum())
        extent=np.array(component.shape)*fine_resolution
        if count_cells*fine_resolution**3>max_cavity_m3+1e-12 or extent.max()>max_cavity_extent_m+1e-12:
            summary['too_large']+=1;continue
        if (free_local[sl] & component).any():
            summary['free_contradiction']+=1;continue
        target[sl] |= component
        summary['accepted']+=1
    summary['inferred_fine_voxels']=int(result.sum())
    return result,summary


def unknown_regions(unknown,weights,resolution):
    """Largest physical clipped volume and conservative inscribed-ball upper bound."""
    labels,count=ndi.label(unknown,structure=np.ones((3,3,3),bool))
    if not count:return 0.,0.
    volumes=np.bincount(labels.ravel(),weights=weights.ravel())[1:]
    largest=float(volumes.max());diameter=0.
    # EDT to outside centres underestimates/overestimates differently at voxel
    # faces. The sample-covering correction below is a conservative upper bound
    # for the largest ball in the union of task unit cubes. No one-cell dust is
    # silently treated as a point. This errs towards unresolved, not false success.
    for label,sl in enumerate(ndi.find_objects(labels),1):
        # A component with a one-cell-thick axis has EDT exactly one cell.
        # Avoid thousands of tiny EDT calls for isolated surface speckles.
        if any(part.stop-part.start==1 for part in sl):radius=resolution
        else:
            component=labels[sl]==label
            radius=ndi.distance_transform_edt(np.pad(component,1)).max()*resolution
        upper=2.*(radius-.5*resolution+np.sqrt(3.)*.5*resolution)
        diameter=max(diameter,float(upper))
    return largest,diameter


class ViewCoverage:
    """Fixed-resolution 3-D view accounting and explicit completion state machine.

    API:
      check(task_mask_3d, free_scan_counts, hit_scan_counts, now,
            boundary_trusted=False, candidates=(), navigation_hold=None,
            timed_out=False, fault=None, occupied=None, task_fixed=False)

    `free_scan_counts` and `hit_scan_counts` are FINE-grid distinct-scan counts.
    Fine cells individually need 3 votes; OR of their qualifying evidence forms
    a coarse observation unit. Eight one-vote cells do not form three frames.
    `occupied`, if supplied, is CURRENT active fine occupancy for shell inference;
    historical returns are not allowed to re-seal an explicitly cleared outlier.

    Candidate accepts the old Candidate(reachable,gain_m2,meaningful) or a mapping
    with reachable, gain_m3 and optional meaningful. Native view gains should use
    m³; compatibility gain_m2 is only a monotone positive-score gate. Do not mix
    its numeric thresholds into report labels without declaring the gain units.
    """
    def __init__(self,fine_resolution=.05,observation_resolution=.10,required_frames=3,
                 min_explained_fraction=.97,max_unknown_diameter=.30,
                 max_unknown_component_volume=.03,min_gain_m3=.005,
                 stable_seconds=5.,boundary_stable_seconds=5.,timeout_seconds=None,
                 unresolved_seconds=25.,infer_material=True,max_cavity_m3=2.,
                 max_cavity_extent_m=2.5):
        vals=np.array([fine_resolution,observation_resolution,required_frames,min_explained_fraction,
                       max_unknown_diameter,max_unknown_component_volume,min_gain_m3,
                       stable_seconds,boundary_stable_seconds,unresolved_seconds,
                       max_cavity_m3,max_cavity_extent_m],float)
        if not np.isfinite(vals).all() or min(vals[:3])<=0 or not 0<min_explained_fraction<=1:
            raise ValueError('Invalid view coverage parameters')
        factor=observation_resolution/fine_resolution
        if abs(factor-round(factor))>1e-8 or factor<1:
            raise ValueError('Observation lattice must be an integer multiple of fine lattice')
        if (vals[4:]<0).any() or int(required_frames)!=required_frames:raise ValueError('Invalid limits/frame requirement')
        if timeout_seconds is not None and (not np.isfinite(timeout_seconds) or timeout_seconds<=0):
            raise ValueError('Invalid time budget')
        self.fine_resolution=float(fine_resolution);self.observation_resolution=float(observation_resolution)
        self.factor=int(round(factor));self.required_frames=int(required_frames)
        self.min_fraction=float(min_explained_fraction);self.max_unknown_diameter=float(max_unknown_diameter)
        self.max_unknown_volume=float(max_unknown_component_volume);self.min_gain=float(min_gain_m3)
        self.stable_seconds=float(stable_seconds);self.boundary_stable=float(boundary_stable_seconds)
        self.timeout_seconds=timeout_seconds;self.unresolved_seconds=float(unresolved_seconds)
        self.infer_material=bool(infer_material);self.max_cavity_m3=float(max_cavity_m3)
        self.max_cavity_extent_m=float(max_cavity_extent_m)
        self.reset()

    def reset(self):
        self._task=None;self._started=None;self._last_now=None;self._stable_since=None
        self._boundary_since=None;self._last_task=None;self._last_explained=None
        self._blocked_since=None;self._result=None

    def evaluate_masks(self,task,free_scan_counts,hit_scan_counts,occupied=None):
        """Read-only view accounts; does not change lifecycle or task history."""
        task=_bool_mask(task)
        free=np.asarray(free_scan_counts);hits=np.asarray(hit_scan_counts)
        if free.shape!=task.shape or hits.shape!=task.shape or free.dtype.kind not in 'ui' or hits.dtype.kind not in 'ui':
            raise ValueError('Expected matching unsigned/integer distinct-frame counters')
        if (free<0).any() or (hits<0).any():raise ValueError('Negative frame count')
        current=(hits>0) if occupied is None else _bool_mask(occupied,task.shape)
        confirmed_free=free>=self.required_frames
        confirmed_return=hits>=self.required_frames
        # Always use *fine* active/confirmed barriers. Coarsening can falsely
        # close a door or a shelf gap, so it never supplies material inference.
        if self.infer_material:
            inferred,diag=infer_closed_interiors(current & confirmed_return,free>0,
                self.fine_resolution,self.max_cavity_m3,self.max_cavity_extent_m)
        else:
            inferred=np.zeros_like(task);diag=dict(disabled=True,inferred_fine_voxels=0)
        count=_aggregate_sum(task.astype(np.uint16),self.factor)
        domain=count>0
        free_units=_aggregate_sum((task & confirmed_free).astype(np.uint8),self.factor)>0
        return_units=_aggregate_sum((task & confirmed_return).astype(np.uint8),self.factor)>0
        observed=(free_units|return_units)&domain
        material_count=_aggregate_sum((task & (inferred|confirmed_return)).astype(np.uint16),self.factor)
        # A coarse unit is material-only only if its ENTIRE task portion is
        # explained by fine material/confirmed return, not one occupied face.
        inferred_units=domain & (material_count==count) & ~observed
        explained=observed|inferred_units
        unknown=domain & ~explained
        weights=count.astype(float)*self.fine_resolution**3
        exposed_faces=0
        barrier=current & confirmed_return
        for axis in range(3):
            for direction in (-1,1):
                adjacent=np.roll(confirmed_free,direction,axis=axis)
                sl=[slice(None)]*3;sl[axis]=0 if direction==1 else -1;adjacent[tuple(sl)]=False
                exposed_faces+=int((barrier & adjacent & task).sum())
        surface_diag=dict(confirmed_fine_return_voxels=int((task&confirmed_return).sum()),
            confirmed_return_units=int((domain&return_units).sum()),
            measured_faces_adjacent_to_confirmed_free=exposed_faces,
            measured_interface_area_m2=exposed_faces*self.fine_resolution**2,
            surface_fraction=None,
            note='no self-normalized discovered-surface 100%; total unseen surfaces remain in unknown task volume')
        return dict(task=domain,observed=observed,inferred=inferred_units,unknown=unknown,
            free_units=free_units,return_units=return_units,weights=weights,
            inferred_fine=inferred,closed_shell=diag,surface=surface_diag)

    def check(self,task_mask,free_scan_counts,hit_scan_counts,now,
              boundary_trusted=False,candidates=(),navigation_hold=None,
              timed_out=False,fault=None,occupied=None,task_fixed=False):
        task=_bool_mask(task_mask)
        if not np.isfinite(now) or (self._last_now is not None and now<self._last_now):
            raise ValueError('Simulation clock must be finite and monotone')
        self._last_now=float(now)
        if self._result is not None and self._result.state in (CoverageState.COVERAGE_COMPLETE,
                CoverageState.PARTIAL_UNRESOLVED,CoverageState.ABORTED):return self._result
        if self._task is not None and self._task.shape!=task.shape:raise ValueError('Task lattice changed')
        if self._started is None:self._started=float(now)
        previous=self._task
        self._task=task.copy() if previous is None else previous|task
        task_changed=previous is None or not np.array_equal(previous,self._task)
        shrink=not np.array_equal(task,self._task)
        if not boundary_trusted:self._boundary_since=None
        elif task_changed or self._boundary_since is None:self._boundary_since=float(now)
        masks=self.evaluate_masks(self._task,free_scan_counts,hit_scan_counts,occupied)
        weights=masks['weights'];denom=float(weights.sum())
        observed=float(weights[masks['observed']].sum());inferred=float(weights[masks['inferred']].sum())
        fraction=observed/denom if denom else 0.;explained=(observed+inferred)/denom if denom else 0.
        largest,diameter=unknown_regions(masks['unknown'],weights,self.observation_resolution)
        important_reachable=important_unreachable=0
        for view in candidates:
            if isinstance(view,dict):
                reachable=bool(view['reachable']);gain=view.get('gain_m3',view.get('gain_m2',0.));meaningful=view.get('meaningful')
            else:
                reachable=bool(view.reachable);gain=getattr(view,'gain_m3',getattr(view,'gain_m2',0.));meaningful=getattr(view,'meaningful',None)
            if not np.isfinite(gain) or gain<0:raise ValueError('Invalid candidate gain')
            useful=gain>=self.min_gain if meaningful is None else bool(meaningful)
            important_reachable+=int(reachable and useful);important_unreachable+=int(not reachable and useful)
        reasons=[]
        if not boundary_trusted:reasons.append('view_boundary_untrusted')
        elif not task_fixed and now-self._boundary_since<self.boundary_stable:reasons.append('view_boundary_unstable')
        if shrink:reasons.append('view_task_shrink_rejected')
        if not denom:reasons.append('empty_view_task')
        if explained<self.min_fraction:reasons.append('view_explained_fraction_below_threshold')
        if largest>self.max_unknown_volume:reasons.append('view_unknown_component_too_large')
        if masks['unknown'].any() and diameter>=self.max_unknown_diameter:reasons.append('view_unknown_can_hide_important_object')
        if important_reachable:reasons.append('view_meaningful_reachable_candidate')
        if important_unreachable:reasons.append('view_meaningful_candidate_unreachable')
        if navigation_hold:reasons.append('view_navigation_hold:'+str(navigation_hold))
        # A changed material explanation can increase apparent progress; require
        # a new stability window rather than finishing on a one-frame new shell.
        explanation_changed=(self._last_explained is None or not np.array_equal(self._last_explained,masks['inferred']))
        if task_changed or explanation_changed:self._stable_since=None
        self._last_explained=masks['inferred'].copy()
        blocked=not important_reachable and not navigation_hold and bool(masks['unknown'].any() or important_unreachable)
        if blocked:
            if self._blocked_since is None:self._blocked_since=float(now)
        else:self._blocked_since=None
        expired=timed_out or (self.timeout_seconds is not None and now-self._started>=self.timeout_seconds)
        if fault:state=CoverageState.ABORTED;reasons.append('view_fault:'+str(fault))
        elif expired:state=CoverageState.PARTIAL_UNRESOLVED;reasons.append('view_time_budget')
        elif blocked and reasons and now-self._blocked_since>=self.unresolved_seconds:
            state=CoverageState.PARTIAL_UNRESOLVED;reasons.append('view_unresolved_no_useful_safe_candidate')
        elif reasons:state=CoverageState.EXPLORING
        else:
            if self._stable_since is None:self._stable_since=float(now)
            state=CoverageState.COVERAGE_COMPLETE if now-self._stable_since>=self.stable_seconds else CoverageState.STABILIZING
        if reasons:self._stable_since=None
        stable=0. if self._stable_since is None else float(now-self._stable_since)
        self._result=ViewCoverageResult(state,float(fraction),float(explained),denom,observed,inferred,
            float(weights[masks['unknown']].sum()),largest,diameter,
            int(masks['free_units'].sum()),int(masks['return_units'].sum()),int(masks['inferred'].sum()),
            int(masks['unknown'].sum()),important_reachable,important_unreachable,stable,tuple(reasons),
            self.observation_resolution,self.fine_resolution,masks['surface'],masks['closed_shell'],
            masks['task'],masks['observed'],masks['inferred'],masks['unknown'])
        return self._result
