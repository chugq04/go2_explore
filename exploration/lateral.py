"""Short camera translations with fixed body heading, on measured free space."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from . import aisle
from .home_field import pivot_safe
from .residual_views import gains
from .search import wrap

PROFILE = '7fa60c84e3f6d672b6a887ece1ebb0764e4f766e0f4b2f1647d9e5a5a52634d3'
SPEED = .15
SETTLE = .8
MAX_TIME = 4.5
TAIL = .18
ZERO = (0.,0.,0.)


def qualify(e):
    from .cruise import _digest
    data=Path(__file__).with_name('lateral_profile.json').read_bytes()
    record=json.loads(data)
    if (hashlib.sha256(data).hexdigest()!=PROFILE or not record['validated']
            or not e.cfg.get('local_navigation') or e.cfg.get('camera_route')!='adaptive'
            or not e.cfg.get('async_selection') or e.cfg.get('planning_interpolation_m')!=0.
            or e.map.profile!='general_fast' or e.cfg.get('allow_reverse')
            or _digest(e.map.envelope.primitives)!=record['expanded_sha256']
            or (record['speed_mps'],record['settling_s'],record['max_command_s'])!=(SPEED,SETTLE,MAX_TIME)):
        raise ValueError('Unqualified lateral observation profile')
    root=Path(__file__).resolve().parents[1]
    for name,value in record['source_sha256'].items():
        if not name.startswith('tests/') and hashlib.sha256((root/name).read_bytes()).hexdigest()!=value:
            raise ValueError('Recalibrate lateral motion after changing '+name)


def offset(p,d):
    x,y,yaw=p
    return x-d*math.sin(yaw),y+d*math.cos(yaw),yaw


def safe(e,a,d):
    """Continuous bounding rectangle including full slow stop and tracking.

    Independent of the start prior. All intersecting columns must be measured,
    supported, roof-free and clear. Recheck the multilayer body both ways.
    """
    if not d or not np.isfinite([*a,d]).all() or not e.boundary_trusted or e.inferred_bounds is None:
        return False
    m=e.map
    b=offset(a,d)
    q=offset(a,d+math.copysign(TAIL,d))
    pad=.08+2*m.radius*math.sin(.10/2)+1.e-8
    radius=m.radius+pad
    lo=m.world_to_grid(np.minimum(a[:2],q[:2])-radius)
    hi=m.world_to_grid(np.maximum(a[:2],q[:2])+radius)
    if not m._valid(lo) or not m._valid(hi):
        return False
    section=tuple(slice(i,j+1) for i,j in zip(lo,hi))
    g=e.grid
    bad=(~g['known_free'][section] | g['obstacle'][section] |
         g['overhead'][section] | ~g['supported'][section])
    xy=m.grid_to_world(np.argwhere(bad)+lo)-a[:2]
    c,s=math.cos(a[2]),math.sin(a[2])
    hx,hy=m.half_extents
    extra=pad+.5*m.resolution*(abs(c)+abs(s))
    along=xy@[c,s]
    side=(xy@[-s,c])*np.sign(d)
    if ((abs(along)<=hx+extra)&(side>=-hy-extra)&(side<=abs(d)+TAIL+hy+extra)).any():
        return False
    return e.valid(a,q) and e.valid(q,a) and pivot_safe(e,b)


def eligible(e):
    if not e.cfg.get('lateral_observation') or not e.boundary_trusted:
        return False
    launch=e.start_region.radius if e.start_region else 0.
    return (math.dist(e.pose[:2],e.start[:2])>launch+e.map.radius
            and aisle.budget_left(e)>35. and e.now-e.last_lateral>24.
            and e.now>=getattr(e,'_moving_until',-math.inf))


def offer(e,proposal):
    """Use parallax before a large turn or a probe, never interrupt a portal."""
    if not eligible(e):
        return proposal
    a=tuple(e.pose)
    if proposal:
        info=proposal[2]
        if (info.get('search_space')!='forward_corridor' or not info.get('adaptive')
                or info.get('closing_view') or abs(wrap(proposal[0][-1][2]-a[2]))<1.1):
            return proposal
    memory=aisle.trail(e)
    choices=[d for d in (.56,-.56,.40,-.40) if memory.query(offset(a,d)[:2])[0]>.30]
    ranked=[]
    for d,counts in zip(choices,gains(e,a,[offset(a,d) for d in choices])):
        n,floor,low,weak=counts
        if n>=8:
            ranked.append(((n+floor+2*low+weak)/(2*SETTLE+abs(d)/SPEED),d,counts))
    e.selection_stats['lateral_ranked']=len(ranked)
    for score,d,counts in sorted(ranked,reverse=True):
        if safe(e,a,d):
            e.selection_stats.update(status='SELECTED_LATERAL_OBSERVATION')
            return [a,offset(a,d)],float(counts[0]),dict(search_space='lateral_observation',
                reason='clear',lateral=dict(distance_m=d,additional_targets=counts[0],score=score))
    return proposal


def recheck(e,info):
    """Re-anchor on the measured pose, never steer to a stale side endpoint."""
    d=info['distance_m']
    a=tuple(e.pose)
    if not eligible(e) or d not in (-.56,-.40,.40,.56) or not safe(e,a,d):
        return None
    b=offset(a,d)
    if aisle.trail(e).query(b[:2])[0]<=.30 or next(gains(e,a,[b]))[0]<8:
        return None
    return [a,b]


def command(e):
    """A lateral primitive must never be passed to the forward path follower."""
    info=e.last_plan_info['lateral']
    f=e.follower
    if 'end_s' in info:
        if e.now-info['end_s']>=SETTLE:
            f.reason='arrived' if info['result']=='reached' else 'unsafe_swept_horizon'
            if f.reason=='arrived':
                f.index=len(f.path)
        return ZERO
    if e.now-e.goal_since<SETTLE:
        return ZERO
    a,b=f.path
    d=info['distance_m']
    p=tuple(e.pose)
    c,s=math.cos(a[2]),math.sin(a[2])
    delta=np.subtract(b[:2],p[:2])
    left=float(delta@[-s,c])*np.sign(d)
    elapsed=e.now-info.get('start_s',e.now)
    if abs(wrap(p[2]-a[2]))>.10 or abs(delta@[c,s])>.08 or left<-.04:
        reason='drift'
    elif left<=.045:
        reason='reached'
    elif elapsed>=MAX_TIME-.35 or e.now<getattr(e,'_moving_until',-math.inf):
        reason='interrupted'
    elif not safe(e,p,math.copysign(left,d)):
        reason='sweep_changed'
    else:
        info.setdefault('start_s',e.now)
        return (0.,math.copysign(SPEED,d),0.)
    info.update(end_s=e.now,result=reason,remaining_m=left)
    return ZERO
