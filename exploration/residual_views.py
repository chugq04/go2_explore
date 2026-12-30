"""Pick a measured-camera sweep before repeating a corridor or waiting.

The worker can propose a yaw change only. No visibility prediction writes
evidence, grants a translation, or changes the map or termination policy.
"""
import math
import numpy as np

from . import aisle
from .search import wrap
from .visual_route import deficits, path_samples, predict, target_keys


def gains(e, start, ends):
    return route_gains(e,start,[[start,end] for end in ends])


def route_gains(e, start, routes):
    """Additional incomplete targets, excluding the view already in flight."""
    groups=[path_samples(route) for route in routes]
    base=[start]
    if getattr(e,'_prefetch_anchor',None) is not None:
        base+=path_samples([e._physical_pose]+e.follower.path[e.follower.index:])
    poses=list(dict.fromkeys(base+[p for group in groups for p in group]))
    views=dict(zip(poses,predict(e,poses,stride=2)))
    seen=set().union(*(views[p] for p in base))
    missing=deficits(e.camera_coverage,target_keys(e,set().union(*views.values())-seen))
    floors={k for k in missing if k[2]==-1}
    low=set()
    if floors:
        keys=list(floors)
        xy=(np.asarray(keys)[:,:2]+.5)*e.camera_coverage.resolution
        ids=e.map.world_to_grid(xy)
        for k,cell,inside in zip(keys,ids,e.map._valid(ids)):
            if inside and e.grid['overhead'][tuple(cell)]:
                low.add(k)
    for group in groups:
        hits=set().union(*(views[p] for p in group)) & missing.keys()
        yield len(hits),len(hits & floors),len(hits & low),sum(missing[k]==1 for k in hits)


def useful(counts):
    n,floor,low,weak=counts
    return n>=30 and (floor>=8 or low>=5 or weak>=10 or n>=90)


def pivot_room(e, a, b):
    """Avoid losing an inward exit to stance drift on a large outward sweep."""
    if not e.cfg.get('local_navigation') or abs(wrap(b[2]-a[2])) <= math.pi/2:
        return True
    dx,dy = e.start[:2]-a[:2]
    if math.hypot(dx,dy) > 2*e.map.radius:
        return True
    home = math.atan2(dy,dx)
    if abs(wrap(home-b[2])) <= abs(wrap(home-a[2])):
        return True
    from .local_route import clear_pivot_disk
    return clear_pivot_disk(e,a)


def fresh(e, path):
    """Validate the actual pivot and its new views on the live map."""
    if len(path)!=2 or not e.boundary_trusted or math.dist(path[0][:2],path[1][:2])>1.e-8:
        return False
    a=tuple(e.pose)
    b=(*a[:2],path[1][2])
    turn=wrap(b[2]-a[2])
    if turn*wrap(path[1][2]-path[0][2])<=0. or abs(turn)<.40:
        return False
    if abs(turn)/e.cfg['yaw_speed_rps']+1.>aisle.budget_left(e):
        return False
    return pivot_room(e,a,b) and e.valid(a,b) and useful(next(gains(e,a,[b])))


def offer(e, reason):
    """Choose a single continuous sweep. Don't shuttle between the same views."""
    left=aisle.budget_left(e)
    if (not e.boundary_trusted or left<5. or e.now-e.last_residual<24.
            or e.last_plan_info.get('residual_view') or e.last_plan_info.get('survey_exit')):
        return None
    start=tuple(e.pose)
    delta=e.start[:2]-e.pose[:2]
    distance=float(np.linalg.norm(delta))
    home=wrap(math.atan2(delta[1],delta[0])-start[2])
    choices=[]
    for sign in (-1,1):
        angles=[.80,1.25,1.70,2.15,2.60,2.96]
        if distance>.35 and .6<sign*home<2.98:
            angles.append(abs(home))
        for angle in angles:
            eta=1.5+angle/e.cfg['yaw_speed_rps']
            if eta>left:
                continue
            q=(*start[:2],wrap(start[2]+sign*angle))
            # Suppress views already visited from this location. This only
            # affects ranking and cannot turn an unconfirmed target into a hit.
            if any(math.dist(q[:2],p[1:3])<.30 and abs(wrap(q[2]-p[3]))<.24
                   for p in e.history[-900::3]):
                continue
            back=abs(wrap(home-sign*angle)) if distance>.35 else 0.
            choices.append((q,eta,back))
    if not choices:
        return None
    ranked=[]
    for (q,eta,back),counts in zip(choices,gains(e,start,[c[0] for c in choices])):
        if not useful(counts):
            continue
        n,floor,low,weak=counts
        score=(n+floor*2+low*3+weak)/(3.+eta+back/e.cfg['yaw_speed_rps']*.55)
        ranked.append((score,q,counts,eta))
    for score,q,(n,floor,low,weak),eta in sorted(ranked,reverse=True):
        if not pivot_room(e,start,q) or not e.valid(start,q):
            continue
        info=dict(search_space='residual_camera_sweep',reason='clear',
                  residual_view=dict(trigger=reason,extra_targets=n,floor=floor,low=low,
                                     one_frame_short=weak,estimated_s=eta,score=score))
        e.selection_stats.update(status='SELECTED_RESIDUAL_SWEEP')
        return [start,q],float(n),info
    return None


def waiting(e):
    if (getattr(e,'_prefetch_anchor',None) is None and e.last_active_motion is not None
            and not e.manual and not e.fault and not e.navigation_hold
            and e.now-e.last_active_motion>=1.8 and e.now-e.began>=30.):
        return offer(e,'waiting')
    return None


def costly_departure(e,path,info,*,arrival=None,elapsed=0.):
    """Avoid starting a late, long outward leg with no time to turn back.

    This estimate only ranks exploration. The return controller always plans
    independently and never treats these durations as a reachability proof.
    """
    if (not e.boundary_trusted or info.get('search_space')!='forward_corridor'
            or any(info.get(k) for k in ('portal','survey_exit','survey_followup','earlier_bend_m'))):
        return False
    left=aisle.budget_left(e)-elapsed
    if left>35.:return False
    goal=path[-1]
    delta=e.start[:2]-goal[:2]
    home=math.hypot(*delta)
    origin=e.pose if arrival is None else arrival
    if home-math.dist(origin[:2],e.start[:2])<1.:return False
    length,_,turn,_=aisle.path_stats(path,aisle.trail(e))
    back=abs(wrap(math.atan2(delta[1],delta[0])-goal[2]))
    return (length+home)/.30+(turn+back)/e.cfg['yaw_speed_rps']>left


def before_revisit(e, proposal):
    """Prefer a useful view from here to re-entering an old outbound lane."""
    path,_,info=proposal
    if (not e.boundary_trusted or not 12.<aisle.budget_left(e)<85.
            or any(info.get(k) for k in ('portal','survey_exit','survey_followup','side_observation','earlier_bend_m'))
            or info.get('search_space') not in ('forward_corridor','interior_camera_gap',
                                                'sensor_grid_guidance_full_3d_verified')
            or math.dist(e.pose[:2],e.start[:2])>2.5):
        return None
    length,overlap,_,_=aisle.path_stats(path,aisle.trail(e))
    if (length<.9 or overlap<.4 or
            math.dist(path[-1][:2],e.start[:2])<=math.dist(e.pose[:2],e.start[:2])+.3):
        return None
    alternate=offer(e,'revisit')
    if alternate:
        alternate[2]['residual_view'].update(deferred_m=length,overlap_m=overlap,
            deferred_goal=list(path[-1]),deferred_space=info.get('search_space'))
    return alternate

def face_home(e):
    """Use an impending return turn for sensing after the last inspection."""
    left=aisle.budget_left(e)
    if (not e.boundary_trusted or not 5.<left<=22. or e.now-e.last_residual<24.
            or getattr(e,'_prefetch_anchor',None) is not None
            or any(e.last_plan_info.get(k) for k in ('portal','survey_exit','residual_view'))):
        return None
    a=tuple(e.pose)
    delta=e.start[:2]-e.pose[:2]
    if not .18<np.linalg.norm(delta)<.60:
        return None
    desired=wrap(math.atan2(delta[1],delta[0])-a[2])
    rate=e.cfg['yaw_speed_rps']
    angle=math.copysign(min(abs(desired),2.96,(left-1.8)*rate),desired)
    b=(*a[:2],wrap(a[2]+angle))
    if abs(angle)<.65 or not e.valid(a,b):
        return None
    counts=next(gains(e,a,[b]))
    if not useful(counts):
        return None
    n,floor,low,weak=counts
    e.selection_stats.update(status='SELECTED_RESIDUAL_SWEEP')
    return [a,b],float(n),dict(search_space='residual_camera_sweep',reason='clear',
        residual_view=dict(trigger='face_home',extra_targets=n,floor=floor,low=low,
                           one_frame_short=weak,estimated_s=1.8+abs(angle)/rate))

