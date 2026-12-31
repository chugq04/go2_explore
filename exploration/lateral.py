"""Short camera translations with fixed body heading, on measured free space."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from . import aisle
from .home_field import pivot_safe
from .residual_views import gains, route_gains, useful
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


LENGTHS = (2.2,1.5,1.)
TURNS = tuple(math.radians(deg) for deg in range(-90,91,15))


def exit_path(b,turn,length):
    yaw=wrap(b[2]+turn)
    q=(b[0]+length*math.cos(yaw),b[1]+length*math.sin(yaw),yaw)
    return [b,(*b[:2],yaw),q] if turn else [b,q]


def exit_clear(e,path):
    from .adaptive_route import reserve
    from .local_route import reserve as local_reserve
    from .mission_progress import corridor_retrace
    return (not corridor_retrace(e,path) and local_reserve(e,path) and reserve(e,path))


def weight(counts):
    n,floor,low,weak=counts
    return n+2*floor+3*low+weak


def offer(e,proposal):
    """Compare side + pivot + departure with the original forward route.

    Only the lateral segment goes to the side controller. The exit is a
    relative preview, never a queued command or evidence of observed space.
    """
    from .glide import bypass_reserve
    if not eligible(e):
        return proposal
    a=tuple(e.pose)
    if proposal:
        info=proposal[2]
        if (info.get('search_space')!='forward_corridor' or not info.get('adaptive')
                or info.get('closing_view') or info.get('portal')
                or abs(wrap(proposal[0][-1][2]-a[2]))<math.pi/6-1.e-8):
            return proposal
    memory=aisle.trail(e)
    choices=[d for d in (.56,-.56,.40,-.40) if memory.query(offset(a,d)[:2])[0]>.30]
    sides=[(d,g) for d,g in zip(choices,gains(e,a,[offset(a,d) for d in choices])) if g[0]>=8]
    e.selection_stats['lateral_ranked']=len(sides)
    if not sides:
        return proposal
    left=aisle.budget_left(e)
    rate=e.cfg['yaw_speed_rps']
    speed=min(.24,e.cfg['speed_mps'])
    field=getattr(e,'_home_field',None)
    home=field.estimate if field else lambda xy:math.dist(xy,e.start[:2])
    origin=home(a[:2])
    task=e.task()
    candidates=[]
    stats=dict(safe_sides=0,qualified_pairs=0,verified_checks=0)
    e.selection_stats['lateral_screen']=stats
    for d,side in sides:
        if not safe(e,a,d):
            continue
        stats['safe_sides']+=1
        b=offset(a,d)
        for turn in TURNS:
            for length in LENGTHS:
                path=exit_path(b,turn,length)
                q=path[-1]
                cell=e.map.world_to_grid(q[:2])
                if (not e.map._valid(cell) or not task[tuple(cell)]
                        or not e.grid['supported'][tuple(cell)] or memory.query(q[:2])[0]<.48
                        or any(e.now-t<15. and math.dist(q[:2],(x,y))<.45 for x,y,_,t in e.failed)
                        or not aisle.open_leg(e,path) or not bypass_reserve(e,*path[-2:])):
                    continue
                _,overlap,_,_=aisle.path_stats([a]+path,memory)
                eta=2*SETTLE+abs(d)/SPEED+1.5+abs(turn)/rate+length/speed
                remaining=home(q[:2])
                if (overlap>.35*length or eta>left
                        or (remaining>origin and eta+remaining/speed>left)):
                    continue
                cost=eta+1.6*overlap/speed+max(0.,abs(d)+length+remaining-origin)/speed*min(1.,25./left)
                candidates.append((d,side,turn,length,path,cost))
    e.selection_stats['lateral_exits']=len(candidates)
    if not candidates:
        return proposal
    routes=[[a]+row[4] for row in candidates]
    counts=list(route_gains(e,a,routes+[p[:-1] for p in routes]+([proposal[0]] if proposal else [])))
    reference=0.
    if proposal:
        length,repeat,angle,_=aisle.path_stats(proposal[0],memory)
        reference=weight(counts[-1])/(1.5+(length+1.6*repeat)/speed+angle/rate)
    ranked=[]
    for i,(d,side,turn,length,path,cost) in enumerate(candidates):
        full=counts[i]
        moving=full[0]-counts[len(candidates)+i][0]
        if moving<8 or not useful(full):
            continue
        score=weight(full)/cost/(1.+(turn/(math.pi/2))**2)
        if score>=reference:
            ranked.append((score,i,moving))
    stats.update(qualified_pairs=len(ranked),direct_rate=reference)
    for score,i,moving in sorted(ranked,reverse=True)[:16]:
        stats['verified_checks']+=1
        d,side,turn,length,path,_=candidates[i]
        if not exit_clear(e,path):
            continue
        e.selection_stats.update(status='SELECTED_LATERAL_OBSERVATION')
        preview=dict(turn_rad=turn,length_m=length,motion_targets=moving,
                     joint_targets=counts[i][0],direct_rate=reference)
        return [a,path[0]],float(side[0]),dict(search_space='lateral_observation',
            reason='clear',lateral=dict(distance_m=d,additional_targets=side[0],
                                        score=score,exit_preview=preview))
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
    preview=info.get('exit_preview',{})
    turn,length=preview.get('turn_rad'),preview.get('length_m')
    if turn not in TURNS or length not in LENGTHS:
        return None
    path=exit_path(b,turn,length)
    if not exit_clear(e,path):
        return None
    full,prefix=route_gains(e,a,[[a]+path,[a]+path[:-1]])
    if not useful(full) or full[0]-prefix[0]<8:
        return None
    return [a,b]


def handoff(e):
    """Rebuild once after physical settling. Use the normal live acceptance
    chain (incl. traffic, camera freshness, return sweep and first command).
    If anything changed, start normal selection from the measured posture.
    """
    info=e.last_plan_info['lateral']
    if (e.goal is None or e.follower.reason!='arrived' or info.get('result')!='reached'
            or e.now-info['end_s']<SETTLE or 'exit_status' in info
            or e.manual or e.fault or e.navigation_hold):
        return False
    preview=info.get('exit_preview',{})
    turn,length=preview.get('turn_rad'),preview.get('length_m')
    if (turn not in TURNS or length not in LENGTHS or e.now-info['end_s']>SETTLE+.5
            or e.now<getattr(e,'_moving_until',-math.inf) or not e.boundary_trusted
            or math.dist(e.pose[:2],e.goal[:2])>.10 or abs(wrap(e.pose[2]-e.goal[2]))>.10):
        info['exit_status']='EXPIRED_OR_BLOCKED'
        return False
    path=exit_path(tuple(e.pose),turn,length)
    meta=dict(reason='clear',search_space='forward_corridor',length_m=length,
              travel_yaw=path[-1][2],adaptive=True,local_bypass=True,
              observation_exit=dict(after_side=True,turn_rad=turn,from_preview=True))
    result=dict(epoch=e._route_epoch,mode='lateral_exit',path=path,goal=path[-1],
                pose=path[0],selection=dict(status='SELECTED_LATERAL_EXIT'),
                cursor=e._candidate_cursor,patrol_cursor=e._patrol_cursor,wall_s=0.,
                map_revision=e.map.revision,gain=preview['motion_targets'],info=meta)
    accepted=e._apply_selection_result(result)
    info.update(exit_status=e.selection_stats['status'],exit_checked_s=e.now)
    return accepted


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
