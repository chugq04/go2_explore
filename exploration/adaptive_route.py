"""Body-relative camera survey on the current measurement snapshot only."""
import math
import numpy as np
from scipy import ndimage as ndi

from . import aisle
from .glide import bypass_reserve, finish_exit
from .search import wrap
from .sweep import _leg
from .visual_route import choose_route


def headings(yaw):
    # Preserve the exact angle of the incoming leg for collinear handoff.
    return [yaw] + [wrap(yaw+k*math.pi/12) for k in range(1,24)]


def _novelty(e):
    """Penalize the measured trail and the rest of the current command."""
    mask = np.zeros(e.map.shape[:2], bool)
    points = [p[1:3] for p in e.history] or [e.pose[:2]]
    if getattr(e, '_prefetch_anchor', None) is not None:
        rest = [e._physical_pose] + e.follower.path[e.follower.index:]
        for a,b in zip(rest,rest[1:]):
            n = 2 + int(math.dist(a[:2],b[:2])/e.map.resolution)
            points.extend(np.linspace(a[:2],b[:2],n))
    ids = e.map.world_to_grid(np.asarray(points))
    mask[tuple(ids[e.map._valid(ids)].T)] = True
    return ndi.distance_transform_edt(~mask)*e.map.resolution


def _floor_deficit(e):
    """Project measured floor targets with insufficient D435i evidence."""
    obj = e.camera_objective
    targets,origin = e._route_targets if obj is None else (obj.targets,obj.origin)
    xy = np.argwhere(targets[:,:,0]) + origin
    ledger = e.camera_coverage
    fc = ledger.floor_records
    need = [max(fc.get((i,j,-1),0),fc.get((i,j,0),0)) < ledger.required_frames
            for i,j in xy.tolist()]
    mask = np.zeros(e.map.shape[:2],float)
    ids = e.map.world_to_grid((xy[need]+.5)*ledger.resolution)
    mask[tuple(ids[e.map._valid(ids)].T)] = (ledger.resolution/e.map.resolution)**2
    return ndi.uniform_filter(mask,size=round(2./e.map.resolution)).clip(0.,1.)


def reserve(e,path):
    """Keep a checked braking tail and a way back to the last observation.

    Turning around and walking forward over the approach is only a contingency.
    It is never scheduled here and cannot certify the remaining trip home.
    """
    a,b = path[-2:]
    if not aisle.open_leg(e,path) or not finish_exit(e,path):
        return False
    yaw = wrap(b[2]+math.pi)
    return e.valid((*b[:2],yaw),(*a[:2],yaw))


def choose_verified(e, ranked, checks):
    """Prefer a smooth, useful exit over a dead end. Commit only the first leg."""
    from .closing_views import arc_available
    memory = aisle.trail(e)
    home = getattr(e,'_home_field',None)
    left = aisle.budget_left(e)
    speed = min(.30,e.cfg['speed_mps'])
    rate = e.cfg['yaw_speed_rps']
    feasible = []
    exits = []
    for merit,path,gain,info in sorted(ranked,key=lambda row:-row[0])[:28]:
        q = path[-1]
        length,overlap,turn,_ = aisle.path_stats(path,memory)
        eta = 2.+length/speed+turn/rate
        remaining = home.estimate(q[:2]) if home else math.dist(q[:2],e.start[:2])
        added = max(0.,length+remaining-getattr(e,'_home_cost',remaining))
        if eta > left or (left < eta+remaining/speed+math.pi/rate
                          and remaining > getattr(e,'_home_cost',remaining)+.3):
            continue
        for a,b in zip(path,path[1:]):
            if (a,b) not in checks:
                checks[a,b] = e.valid(a,b)
            if not checks[a,b]:
                break
        else:
            if not reserve(e,path):
                continue
            # Time pressure increases the cost of opening another branch.
            pressure = min(1.,(eta+remaining/speed+math.pi/rate)/max(left,1.))
            merit /= 1.+overlap+pressure**2*added/max(length,.5)
            feasible.append((merit,path,gain,info,remaining))
            # Sample continuation through the same pivot, with both signs.
            # All of these remain hypotheses until a new selection is made.
            for angle in (0.,-math.pi/4,math.pi/4,-math.pi/2,math.pi/2):
                yaw = wrap(q[2]+angle)
                d = 2.5*e.map.radius
                b = (q[0]+d*math.cos(yaw),q[1]+d*math.sin(yaw),yaw)
                cell = e.map.world_to_grid(b[:2])
                if (not e.map._valid(cell) or not e.grid['supported'][tuple(cell)]
                        or memory.query(b[:2])[0]<.55 or not aisle.open_leg(e,[q,b])
                        or not bypass_reserve(e,q,b)):
                    continue
                exits.append((len(feasible)-1,[*path,(*q[:2],yaw),b]))
            if len(feasible)>=4:
                break
    if not feasible:
        return None
    # Compare marginal visible targets after the first leg, excluding pending
    # views. Only validated continuations can improve a candidate's rank.
    from .residual_views import route_gains
    routes = [row[1] for row in feasible]+[p for _,p in exits]
    counts = list(route_gains(e,tuple(e.pose),routes))
    best = {}
    for (idx,path),after in zip(exits,counts[len(feasible):]):
        extra = sum((x-y)*w for x,y,w in zip(after,counts[idx],(1,2,2,1)))
        turn = abs(wrap(path[-1][2]-path[-3][2]))
        score = extra/(2.+2.5*e.map.radius/speed+turn/rate)
        if score>0.:
            best.setdefault(idx,[]).append((score,path,extra))
    choices = []
    for idx,(merit,path,gain,info,remaining) in enumerate(feasible):
        preview = None
        for score,route,extra in sorted(best.get(idx,[]),key=lambda q:-q[0])[:3]:
            end = route[-1][:2]
            if aisle.pair_clear(e,path,dict(end=end)):
                preview = dict(end=end,weighted_extra=extra,rate=score)
                merit *= 1.+.85*score/(8.+score)
                break
        # A safe nominal fillet can save a stop. Execution still needs
        # the live pose, approach speed, timing and full swept checks.
        guarded=arc_available(e,path)
        if guarded:
            merit *= 1.30
        info.update(adaptive=True,rank=merit,estimated_home_m=remaining,guarded_preview=guarded,
                    exit_prediction=preview,braking_and_turnaround_checked=True)
        choices.append((merit,path,gain,info))
    _,path,gain,info = max(choices,key=lambda q:q[0])
    e.selection_stats.update(status='SELECTED_ADAPTIVE_ROUTE',adaptive_feasible=len(feasible),
                             adaptive_exits=len(exits),sweep_checked=len(checks))
    return path,float(gain),info


def _candidates(e, angles, clear, novelty, gap, support, task):
    items = []
    for yaw in angles:
        legs = _leg(e,yaw,clear,novelty,gap,support,task)
        # Spread candidates over range as well as direction. Keep short
        # alternatives if the longest centreline lacks 3-D braking space.
        selected = []
        for leg in sorted(legs,key=lambda q:-q[0]):
            if all(abs(leg[1]-other[1])>=.85 for other in selected):
                selected.append(leg)
            if len(selected)==3:
                break
        items.extend(selected)
    items.sort(key=lambda q:-q[0])
    return items


def propose(e, clear):
    support = e.grid['supported']
    if e.start_region is not None:
        support = support | e.start_region.support
    task,novelty,gap = e.task(),_novelty(e),_floor_deficit(e)
    yaw = float(e.pose[2])
    args = clear,novelty,gap,support,task
    items = _candidates(e,headings(yaw),*args)
    e.selection_stats.update(adaptive_candidates=len(items),adaptive_headings=len({v[3] for v in items}))
    coarse = choose_route(e,items,novelty)
    if (not e.cfg.get('local_navigation') or aisle.budget_left(e)<=35.
            or (coarse and abs(wrap(coarse[0][-1][2]-yaw))<=math.pi/2)):
        return coarse
    # A narrow forward opening may lie between two 15-degree rays. Sample
    # intermediate bearings before committing to a reversal. Apply the same
    # novelty, camera gain, swept body, stopping and return checks to both.
    angles = [wrap(yaw+sign*math.radians(k)) for k in range(5,46,5)
              if k%15 for sign in (-1,1)]
    extra = _candidates(e,angles,*args)
    refined = choose_route(e,extra,novelty)
    e.selection_stats.update(refine_candidates=len(extra),refine_selected=bool(refined))
    if refined:
        refined[2]['refined_heading']=True
        return refined
    return coarse


def initial_view(e, proposal):
    """If motion has almost no alternatives, survey before leaving a safe pivot.

    Do this once from rest. A later choice must use a new measurement snapshot.
    Both directions compete for extra first hits per second of turning.
    """
    if (e.boundary_trusted or e.last_plan_info or e.goal is not None
            or getattr(e,'_prefetch_anchor',None) is not None
            or e.selection_stats.get('adaptive_feasible',0)>1
            or math.dist(e.start[:2],e.pose[:2])>e.map.resolution):
        return proposal
    from .residual_views import gains
    a=tuple(e.pose)
    # A sparse first map can truncate every camera ray at an unknown voxel.
    # Count measured support in the side sector as a geometric reason to
    # look. Never convert this prior into a predicted or measured camera hit.
    cells=np.argwhere(e.grid['supported'] & ~e.grid['obstacle'])
    xy=e.map.grid_to_world(cells)-e.pose[:2]
    distance=np.linalg.norm(xy,axis=1)
    xy=xy[(distance>e.map.radius)&(distance<e.camera_coverage.max_range)]
    angles=np.arctan2(xy[:,1],xy[:,0])
    fov=math.atan(e.camera_fov_max[0])-math.atan(e.camera_fov_min[0])
    ends=[(*a[:2],wrap(a[2]+sign*k*fov)) for k in (1.,1.5,2.) for sign in (-1,1)]
    options=[]
    for q,counts in zip(ends,gains(e,a,ends)):
        n,floor,low,weak=counts
        angle=abs(wrap(q[2]-a[2]))
        cost=2.+angle/e.cfg['yaw_speed_rps']
        side=abs((angles-q[2]+math.pi)%(2*math.pi)-math.pi)<fov*.5
        area=side.sum()*e.map.resolution**2
        if (n or area>e.map.radius**2) and cost<aisle.budget_left(e):
            score=(n+floor*2+low*2+weak+area/e.camera_coverage.resolution**2*.1)/cost
            options.append((score,n,q,area))
    for score,n,q,area in sorted(options,key=lambda row:-row[0]):
        if e.valid(a,q) and e.valid(q,a):
            e.selection_stats.update(status='SELECTED_INITIAL_VIEW')
            return [a,q],float(n),dict(search_space='initial_camera_view',
                    predicted_targets=n,sector_support_m2=area,rank=score,reason='few_safe_departures')
    return proposal
