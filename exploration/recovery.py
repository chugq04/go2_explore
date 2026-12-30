"""Simulation-only retreat from an isolated FRONT tracking-margin map conflict.

This is not obstacle clearing or a general collision escape controller. It NEVER
changes hits/free/support, never moves forwards, and never removes localization,
model, yaw or vertical margins. It can only retract along the current heading
through a recently physically visited, supported corridor. A caller must first
stop and explicitly supply zero-command/no-contact/velocity evidence. Every
initial occupied source voxel must have exactly one hit and its ENTIRE cube must
be ahead of the body envelope with tracking margin removed. Confirmed hits,
side/rear/raw-body conflicts, unknowns, missing support and new occupied cells
reject. The full envelope must be clear again at the end of a bounded retreat.

The checks remain conservative voxel queries. Their validity is limited to the
existing measured gait profile and its assumptions, not a real-robot guarantee.
Use only with simulation's independent contact/fall monitor still enabled.
"""
from dataclasses import dataclass,field,replace
import copy
import math
import numpy as np

from .body_envelope import BodyEnvelope


@dataclass(frozen=True)
class StopEvidence:
    """Explicit initial evidence, supplied by caller, NEVER presumed by helper.

    velocity_body: (vx,vy,wz), metres/s and rad/s; measured/estimated, not request.
    hold_seconds: continuously zero requested commands while slow and no contact.
    """
    hold_seconds: float
    velocity_body: tuple
    no_contact_confirmed: bool
    command_zero_confirmed: bool


@dataclass
class RecoveryCheck:
    allowed: bool
    reason: str
    overlap_voxels: tuple=()
    penetration_m: float=0.
    diagnostics: dict=field(default_factory=dict)

    def __bool__(self):return self.allowed


@dataclass
class RecoveryPlan:
    allowed: bool
    reason: str
    start: object=None
    goal: object=None
    source_voxels: tuple=()
    samples: tuple=()
    speed_mps: float=-.08
    diagnostics: dict=field(default_factory=dict)

    def __bool__(self):return self.allowed


def _wrap(a):return (a+math.pi)%(2*math.pi)-math.pi


def _pose(value):
    p=np.asarray(value,float)
    if p.shape!=(3,) or not np.isfinite(p).all():raise ValueError('Expected finite (x,y,yaw)')
    return p


def _stop_reason(evidence):
    if not isinstance(evidence,StopEvidence):return 'missing_explicit_stop_evidence'
    v=np.asarray(evidence.velocity_body,float)
    if (not math.isfinite(evidence.hold_seconds) or evidence.hold_seconds<.5
            or v.shape!=(3,) or not np.isfinite(v).all()):return 'not_stopped'
    if max(abs(v[:2]))>.025 or abs(v[2])>.05:return 'not_stopped'
    if evidence.no_contact_confirmed is not True:return 'contact_not_excluded'
    if evidence.command_zero_confirmed is not True:return 'zero_command_hold_not_confirmed'
    return None


def _history(value):
    h=np.asarray(value,float)
    if h.ndim!=2 or h.shape[1] not in (3,4) or len(h)<2 or not np.isfinite(h).all():
        raise ValueError('Expected >=2 actual historical poses: Nx3 x/y/yaw or Nx4 time/x/y/yaw')
    if h.shape[1]==4:
        if (np.diff(h[:,0])<0).any():raise ValueError('History clock moved backwards')
        h=h[:,1:]
    return h


def _history_supported(p,history):
    delta=history[:,:2]-p[:2]
    # Previous orientation is not a safety exemption: the current 3-D shape,
    # occupied voxels, unknowns and support are checked independently below.
    return bool((np.linalg.norm(delta,axis=1)<=.08+1e-10).any())


def _cell_set(indices):return {tuple(map(int,row)) for row in np.asarray(indices,dtype=int).reshape(-1,3)}


def _occupied(grid,pose):
    cells=grid.envelope_cells(*pose,ground_z=grid.ground_z)
    return cells[grid.hits[tuple(cells.T)]>0]


def _front_limits(grid,pose,cells,reduced):
    """Entire axis-aligned voxel cube projected on actual heading X, not centre."""
    if not len(cells):return np.empty(0),0.
    c,s=math.cos(pose[2]),math.sin(pose[2]);r=grid.resolution/2
    world=grid.grid_to_world(cells)-[pose[0],pose[1],grid.ground_z]
    xmin=c*world[:,0]+s*world[:,1]-r*(abs(c)+abs(s))
    reduced_front=float(reduced.envelope.primitives[:,1,0].max())
    full_front=float(grid.envelope.primitives[:,1,0].max())
    penetration=float(np.maximum(0.,full_front-xmin).max())
    return xmin-reduced_front,penetration


def _reduced_grid(grid):
    reduced=copy.copy(grid)
    margins=replace(grid.envelope.margins,tracking_xy=0.)
    reduced.envelope=BodyEnvelope(grid.profile,margins=margins)
    b=np.array(reduced.envelope.summary()['bounds_m'])
    reduced.half_extents=np.max(abs(b[:,:2]),axis=0)
    reduced.robot_height=np.array([.06,b[1,2]])
    return reduced


def _view(grid,sources):
    """Local QUERY copies only. No original arrays are modified, even temporarily.

    Source cubes are explicitly authorized solely as front-halo conflict cells
    during this bounded retraction. Their exemption is not a FREE observation.
    All other unknown, occupied and support evidence is queried unchanged.
    """
    query=copy.copy(grid)
    query.hits=grid.hits.copy();query.free=grid.free.copy()
    ix=np.array(sorted(sources),dtype=int)
    if len(ix):
        query.hits[tuple(ix.T)]=0
        query.free[tuple(ix.T)]=1
    return query


def _samples(start,end,step):
    distance=np.linalg.norm(end[:2]-start[:2]);n=max(1,int(math.ceil(distance/step)))
    return [np.r_[start[:2]+a*(end[:2]-start[:2]),start[2]] for a in np.linspace(0,1,n+1)]


def _check_path(grid,start,end,sources,history,initial_pose,previous_voxels=None):
    reduced=_reduced_grid(grid);query=_view(grid,sources)
    previous=sources if previous_voxels is None else set(map(tuple,previous_voxels))
    if not previous.issubset(sources):return RecoveryCheck(False,'invalid_previous_overlap')
    initial_cells=np.array(sorted(sources),int)
    _,last_penetration=_front_limits(grid,start,initial_cells,reduced)
    snapshots=[]
    for p in _samples(start,end,min(.01,grid.resolution*.35)):
        if not _history_supported(p,history):return RecoveryCheck(False,'retreat_not_in_driven_history',diagnostics={'pose':p.tolist()})
        try:
            cells=_occupied(grid,p);overlap=_cell_set(cells)
            if not overlap.issubset(previous):
                return RecoveryCheck(False,'new_or_reappearing_occupied_voxel',diagnostics={'pose':p.tolist(),'new':sorted(overlap-previous)})
            if len(cells):
                gap,penetration=_front_limits(grid,p,cells,reduced)
                if (gap<=1e-9).any():return RecoveryCheck(False,'source_not_wholly_ahead_of_retained_margin_body')
                if penetration>last_penetration+1e-9:return RecoveryCheck(False,'front_penetration_increases')
            else:penetration=0.
            # Retained raw + loc/model/yaw/vertical budget cannot touch ANY hit,
            # including initial sources. Only tracking_xy is reset after stop.
            raw_cells=reduced.envelope_cells(*p,ground_z=grid.ground_z)
            if (grid.hits[tuple(raw_cells.T)]>0).any():
                return RecoveryCheck(False,'retained_margin_body_collision',diagnostics={'pose':p.tolist()})
            normal=query.check_pose(*p,current_pose=initial_pose)
            if not normal:
                return RecoveryCheck(False,'normal_'+normal.reason,diagnostics={'pose':p.tolist(),'check':normal.details})
        except (ValueError,IndexError):return RecoveryCheck(False,'outside_map')
        snapshots.append({'pose':p.tolist(),'overlap_voxels':sorted(overlap),'penetration_m':penetration})
        previous=overlap;last_penetration=penetration
    # Restore the FULL original envelope at endpoint; no exemption allowed.
    endpoint=grid.check_pose(*end,current_pose=initial_pose)
    if not endpoint:return RecoveryCheck(False,'endpoint_not_full_clear',diagnostics={'check':endpoint.reason,'details':endpoint.details})
    initial=snapshots[0]
    return RecoveryCheck(True,'front_margin_retreat_clear',tuple(map(tuple,initial['overlap_voxels'])),
                         initial['penetration_m'],{'samples':snapshots})


def plan_front_margin_retreat(grid,pose,history,evidence=None,max_distance=.35):
    """Authorize only a stationary, one-hit, strictly-front tracking-halo escape.

    `grid` must be EnvelopeVoxelMap. `history` is actually travelled estimated
    poses, not planned waypoints; caller is responsible for truthful provenance.
    The plan has no side/turn commands and cannot erase map evidence. On refusal
    caller must hold/diagnose; do not repeatedly reduce margins or expand prior.
    """
    reason=_stop_reason(evidence)
    if reason:return RecoveryPlan(False,reason)
    if not hasattr(grid,'envelope_cells') or not hasattr(grid,'envelope'):
        return RecoveryPlan(False,'measured_shape_grid_required')
    if not math.isfinite(max_distance) or not .15<=max_distance<=.35:
        return RecoveryPlan(False,'invalid_distance_limit')
    try:start=_pose(pose);past=_history(history)
    except ValueError as exc:return RecoveryPlan(False,'invalid_input',diagnostics={'error':str(exc)})
    if not _history_supported(start,past):return RecoveryPlan(False,'current_pose_not_in_history')
    try:cells=_occupied(grid,start)
    except ValueError:return RecoveryPlan(False,'outside_map')
    if not len(cells):return RecoveryPlan(False,'no_current_occupied_conflict')
    sources=_cell_set(cells)
    if not (grid.hits[tuple(cells.T)]==1).all():return RecoveryPlan(False,'confirmed_hit_not_eligible')
    reduced=_reduced_grid(grid)
    gap,_=_front_limits(grid,start,cells,reduced)
    if (gap<=1e-9).any():return RecoveryPlan(False,'not_exclusively_front_tracking_margin')
    heading=np.array([math.cos(start[2]),math.sin(start[2])])
    # Prefer enough retreat to re-observe a near-field low point. Try the
    # longest fully checked history-supported path first, never beyond .35m.
    distances=np.arange(max_distance,.15-1e-9,-.05)
    if not len(distances) or distances[-1]>.15+1e-9:distances=np.r_[distances,.15]
    last=None
    for distance in distances:
        goal=np.r_[start[:2]-distance*heading,start[2]]
        check=_check_path(grid,start,goal,sources,past,start)
        if check:
            return RecoveryPlan(True,check.reason,tuple(start),tuple(goal),tuple(sorted(sources)),
                                tuple(p['pose'] for p in check.diagnostics['samples']),-.08,
                                {'validation':check.diagnostics,'max_distance_m':max_distance,
                                 'only_tracking_margin_reset':True,'other_margins_retained':vars(reduced.envelope.margins),
                                 'source_evidence':'one hit, entire voxel strictly ahead of retained-margin body',
                                 'counts_as_coverage':False})
        last=check
        # A longer route may enter a new obstacle/unknown or exceed actual
        # history. A shorter, still >=.15m route can remain fully valid; try it
        # independently rather than mistaking one distance failure for all.
    return RecoveryPlan(False,'no_safe_bounded_retreat',tuple(start),source_voxels=tuple(sorted(sources)),
                        diagnostics={'last_reason':None if last is None else last.reason,
                                     'details':{} if last is None else last.diagnostics})


def validate_front_margin_retreat(grid,current,goal,source_voxels,history,evidence=None,
                                  start_pose=None,previous_voxels=None,current_velocity=None,
                                  previous_penetration=None):
    """Revalidate before every execution slice; failures always request a stop.

    Initial StopEvidence stays required. Actual current velocity additionally
    must be slow reverse (vx[-.10,.025], |vy|<=.025, |wz|<=.05). This function
    checks the remaining reverse path to the declared goal. No yaw or lateral
    command is authorized. Measured drift is limited to the retained 1deg yaw
    budget and 15mm centreline tracking strip, then rechecked at actual heading;
    larger drift rejects. Do not replan a heading to turn this into a maneuver.
    Feed the previous successful result's overlap_voxels and penetration_m back
    on the next call to enforce monotonicity across execution slices as well as
    across each projected remaining path.
    """
    reason=_stop_reason(evidence)
    if reason:return RecoveryCheck(False,reason)
    if start_pose is None:return RecoveryCheck(False,'missing_initial_pose')
    try:a=_pose(start_pose);p=_pose(current);b=_pose(goal);past=_history(history)
    except ValueError:return RecoveryCheck(False,'invalid_input')
    if current_velocity is None:return RecoveryCheck(False,'missing_current_velocity')
    v=np.asarray(current_velocity,float)
    if v.shape!=(3,) or not np.isfinite(v).all() or not (-.10<=v[0]<=.025) or abs(v[1])>.025 or abs(v[2])>.05:
        return RecoveryCheck(False,'recovery_velocity_out_of_bounds')
    # No yaw is requested. Small measured tracking error is bounded by the
    # still-retained 1-degree yaw budget and rechecked at the ACTUAL heading.
    yaw_budget=min(float(grid.envelope.margins.yaw_radians),math.radians(1.))
    if abs(_wrap(p[2]-a[2]))>yaw_budget+1e-9 or abs(_wrap(b[2]-a[2]))>1e-6:
        return RecoveryCheck(False,'recovery_heading_changed')
    forward=np.array([math.cos(a[2]),math.sin(a[2])]);side=np.array([-forward[1],forward[0]])
    if abs((p[:2]-a[:2])@side)>.015+1e-9 or abs((b[:2]-a[:2])@side)>1e-6:
        return RecoveryCheck(False,'recovery_side_motion')
    travelled=float((a[:2]-p[:2])@forward);total=float((a[:2]-b[:2])@forward)
    if total<=0 or total>.35+1e-9 or travelled< -1e-9 or travelled>total+1e-9:
        return RecoveryCheck(False,'recovery_not_bounded_reverse')
    sources=set(map(tuple,source_voxels))
    if not sources:return RecoveryCheck(False,'missing_initial_source_voxels')
    cells=np.array(sorted(sources),dtype=int)
    if cells.ndim!=2 or cells.shape[1]!=3 or not grid._valid(cells).all():
        return RecoveryCheck(False,'invalid_initial_source_voxels')
    if (grid.hits[tuple(cells.T)]>1).any():return RecoveryCheck(False,'source_became_confirmed')
    reduced=_reduced_grid(grid);gap,_=_front_limits(grid,a,cells,reduced)
    if (gap<=1e-9).any():return RecoveryCheck(False,'invalid_initial_front_sources')
    try:
        current_cells=_occupied(grid,p)
        current_overlap=_cell_set(current_cells)
    except ValueError:return RecoveryCheck(False,'outside_map')
    if previous_voxels is not None and not current_overlap.issubset(set(map(tuple,previous_voxels))):
        return RecoveryCheck(False,'new_or_reappearing_occupied_voxel')
    _,penetration=_front_limits(grid,p,current_cells,reduced)
    _,initial_penetration=_front_limits(grid,a,cells,reduced)
    limit=initial_penetration if previous_penetration is None else float(previous_penetration)
    if not math.isfinite(limit) or limit<0 or penetration>limit+1e-9:
        return RecoveryCheck(False,'front_penetration_increases')
    # A reverse-only controller follows actual heading, never a sideways line
    # back to the ideal centre. Check that physically executable remaining ray.
    heading=np.array([math.cos(p[2]),math.sin(p[2])])
    remaining=max(0.,float((p[:2]-b[:2])@heading))
    actual_end=np.r_[p[:2]-remaining*heading,p[2]]
    if np.linalg.norm(actual_end[:2]-b[:2])>.02:return RecoveryCheck(False,'retreat_target_tracking_error')
    check=_check_path(grid,p,actual_end,sources,past,a,previous_voxels)
    check.diagnostics['actual_reverse_endpoint']=actual_end.tolist()
    return check
