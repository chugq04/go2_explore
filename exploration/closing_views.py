"""Rank camera opportunities on a feasible route back through measured space.

No lifecycle transition here. The exploration controller receives at most
one survey leg. The return controller is independent of this prediction.
"""
import math

from . import aisle
from .mission_progress import corridor_retrace
from .residual_views import route_gains
from .return_route import plan_return
from .search import wrap


def closing_lengths(e, length, cap, to_home):
    """Try measured stopping distances before a coarse fractional cut.

    A 20% cut on a long straight can put the next camera pivot much
    farther from the intended refuge than the braking tail requires.
    """
    sizes = [length, .8*length, .6*length]
    if to_home and e.cfg.get('local_navigation'):
        stop = .15*e.follower.horizon
        sizes.extend(length-k*stop for k in (1, 2))
    return sorted({min(d, cap) for d in sizes if min(d, cap) >= e.map.radius}, reverse=True)


def pivot_margin(e, a, b):
    """Also check where the follower may declare arrival before the goal."""
    from .local_route import clear_pivot_disk
    dx,dy = b[0]-a[0],b[1]-a[1]
    length = math.hypot(dx,dy)
    if length <= .12:
        return False
    early = (b[0]-.12*dx/length,b[1]-.12*dy/length,b[2])
    return clear_pivot_disk(e,early) and clear_pivot_disk(e,b)


def arc_available(e,path):
    """Score only the nominal fillet. Live guards still own all arc commands."""
    from .curve import RADIUS,RATE,guard
    if (getattr(e,'_prefetch_anchor',None) is None or len(path)!=3
            or e.last_plan_info.get('search_space')!='forward_corridor'
            or not e.boundary_trusted):
        return False
    a,p,q=path
    angle=wrap(q[2]-a[2])
    if not .22<=abs(angle)<=1.75 or math.dist(a[:2],p[:2])>1.e-7:
        return False
    trim=RADIUS*math.tan(abs(angle)/2)
    if (math.dist(a[:2],q[:2])<trim+.65
            or math.dist(a[:2],e._physical_pose[:2])<trim+.25):
        return False
    entry=(a[0]-trim*math.cos(a[2]),a[1]-trim*math.sin(a[2]),a[2])
    return guard(e,entry,math.copysign(RATE,angle),abs(angle)/RATE)


def closing_view(e):
    """Use a gain-bearing leg towards home when remaining time is tight.

    Distance field and timing are prioritization heuristics only. A low
    predicted area or short remaining time cannot finish camera exploration.
    """
    from .adaptive_route import reserve
    if not e.boundary_trusted or not hasattr(e,'_home_field'):
        return None
    left=aisle.budget_left(e)
    speed=min(.24,e.cfg['speed_mps'])
    rate=e.cfg['yaw_speed_rps']
    if (left<3. or math.dist(e.pose[:2],e.start[:2])<2*e.map.radius
            or left>2.*e._home_cost/speed+2.*math.pi/rate):
        return None
    path,meta=plan_return(e,max_wall_s=1.1)
    e.selection_stats['closing_plan']=meta.get('reason')
    if len(path)<2 or not aisle.open_leg(e,path):
        return None
    # Only take the first forward edge with an optional pivot. Validate
    # the extra braking tail and escape corridor for this shorter survey.
    a=tuple(e.pose)
    k=next((i for i,q in enumerate(path) if math.dist(q[:2],a[:2])>1.e-6),None)
    if k is None or k>2:
        return None
    q=path[k]
    length=math.dist(q[:2],a[:2])
    yaw=math.atan2(q[1]-a[1],q[0]-a[0])
    if abs(wrap(q[2]-yaw))>1.e-6:
        return None
    turn=abs(wrap(yaw-a[2]))
    pivot=(*a[:2],yaw)
    prefix=[a,pivot] if turn>1.e-8 else [a]
    d,overlap,total_turn,_=aisle.path_stats(path,aisle.trail(e))
    estimated=d/speed+total_turn/rate
    # When a smaller branch remains affordable prefer the ordinary selector.
    if estimated+math.pi/rate+2*e.camera_coverage.max_range/speed<left:
        return None
    to_home = math.dist(q[:2],e.start[:2]) <= .15
    if to_home:
        alternative=linked_view(e,path)
        if alternative:
            return alternative
    for size in closing_lengths(e,length,(left-turn/rate-1.)*speed,to_home):
        b=(a[0]+size*math.cos(yaw),a[1]+size*math.sin(yaw),yaw)
        leg=prefix+[b]
        check_pivot = (to_home and e.cfg.get('local_navigation',False)
                       and math.dist(b[:2],e.start[:2]) <= 2*e.map.radius)
        if (corridor_retrace(e,leg)
                or any(e.now-t<15. and math.dist(b[:2],(x,y))<.45 for x,y,_,t in e.failed)
                or not all(e.valid(u,v) for u,v in zip(leg,leg[1:]))
                or (check_pivot and not pivot_margin(e,a,b))
                or not reserve(e,leg)):
            continue
        local,full=route_gains(e,a,[leg,path])
        if local[0]==0:
            continue
        info=dict(reason='clear',search_space='forward_corridor',adaptive=True,
                  braking_and_turnaround_checked=True,length_m=size,travel_yaw=yaw,
                  guarded_preview=arc_available(e,leg),
                  closing_view=dict(method=meta['method'],estimated_path_m=d,
                    estimated_path_s=estimated,estimated_repeat_m=overlap,
                    leg_targets=local[0],path_targets=full[0],pending_budget_s=left))
        if check_pivot:
            info['closing_view']['arrival_pivot_checked']=True
        e.selection_stats.update(status='SELECTED_CLOSING_VIEW')
        return leg,float(local[0]),info
    return None


def linked_view(e,reference=None):
    """Compare sensing via one intermediate pivot with direct return.

    No completion transition. The via pose must generate marginal camera views
    during translation and have a verified forward connection to home including
    the final stopping sweep. Only the first survey leg may be dispatched.
    """
    from .adaptive_route import reserve as adaptive_reserve
    from .glide import bypass_reserve,near_home_detour
    from .local_route import reserve,home_link_valid
    from .return_route import approach_tail
    from .residual_views import useful
    import numpy as np

    if (not e.cfg.get('local_navigation') or e.cfg.get('camera_route')!='adaptive'
            or not e.cfg.get('return_home') or not e.boundary_trusted
            or e.now<getattr(e,'_moving_until',-math.inf)
            or e.last_plan_info.get('linked_view')):
        return None
    a=tuple(e.pose)
    left=aisle.budget_left(e)
    speed=min(.24,e.cfg['speed_mps'])
    rate=e.cfg['yaw_speed_rps']
    radius=e.map.radius
    distance=math.dist(a[:2],e.start[:2])
    if distance<2*radius or left<distance/speed+3.:
        return None
    memory=aisle.trail(e)
    home=e.start[:2]
    heading=math.atan2(home[1]-a[1],home[0]-a[0])
    axis=np.array([math.cos(heading),math.sin(heading)])
    normal=np.array([-axis[1],axis[0]])
    stats=dict(screened=0,ranked=0,checked=0)
    e.selection_stats['linked_views']=stats

    def cost(path):
        length,repeat,turn,counter=aisle.path_stats(path,memory)
        eta=3.+length/speed+turn/rate
        return eta,eta+1.6*repeat/speed+counter/rate,repeat

    # The direct route is a comparison only when it has passed plan_return.
    # An invalid straight chord cannot suppress an actually safe detour.
    choices=[]
    # Coarse offsets can lie entirely outside a measured aisle even when
    # a smaller baseline inside it exposes new surfaces. Sample down to
    # one camera target cell without changing any obstacle margins.
    step=e.camera_coverage.resolution
    offsets=(step,2*step,3*step,.8*radius,1.6*radius,2.4*radius)
    for share in (.33,.5,.67):
        for offset in (sign*r for r in offsets for sign in (-1,1)):
            q=np.asarray(a[:2])+share*distance*axis+offset*normal
            yaw=math.atan2(q[1]-a[1],q[0]-a[0])
            back=math.atan2(home[1]-q[1],home[0]-q[0])
            if (abs(wrap(yaw-a[2]))>2.25 or abs(wrap(back-yaw))>1.95
                    or min(math.dist(q,a[:2]),math.dist(q,home))<1.55*radius
                    or any(e.now-t<15. and math.dist(q,(x,y))<.45 for x,y,_,t in e.failed)):
                continue
            pivot=(*q,yaw)
            leg=[a,(*a[:2],yaw),pivot]
            link=[pivot,(*q,back),(*home,back)]
            path=leg+link[1:]
            eta,penalty,repeat=cost(path)
            if (eta>left or near_home_detour(e,leg) or corridor_retrace(e,leg)
                    or not aisle.open_leg(e,path) or not bypass_reserve(e,*leg[-2:])
                    or not bypass_reserve(e,*link[-2:])):
                continue
            choices.append((leg,link,path,eta,penalty,repeat))
    stats['screened']=len(choices)
    if not choices:
        return None
    routes=[p for leg,_,path,*_ in choices for p in (leg[:-1],leg,path)]
    if reference:
        routes.append(reference)
    gains=list(route_gains(e,a,routes))

    def reward(counts):
        n,floor,low,weak=counts
        return n+2*floor+3*low+weak

    base=reward(gains[-1])/cost(reference)[1] if reference else 0.
    ranked=[]
    for i,(_,_,_,_,penalty,_) in enumerate(choices):
        turn,leg,full=gains[3*i:3*i+3]
        extra=leg[0]-turn[0]
        score=reward(full)/penalty
        if (useful(leg) and extra>=8 and score>base and full[0]>leg[0]
                and (not reference or reward(full)>reward(gains[-1]))):
            ranked.append((score,i,extra))
    stats['ranked']=len(ranked)
    for score,i,extra in sorted(ranked,reverse=True)[:4]:
        leg,link,_,eta,_,repeat=choices[i]
        stats['checked']+=1
        if (not reserve(e,leg) or not adaptive_reserve(e,leg)
                or not home_link_valid(e,leg[-1],link) or not approach_tail(e,link)):
            continue
        leg_count,full_count=gains[3*i+1][0],gains[3*i+2][0]
        info=dict(reason='clear',search_space='linked_camera_view',local_bypass=True,adaptive=True,
                  observation_exit=dict(motion_targets=extra,targets=leg_count),
                  linked_view=dict(estimated_s=eta,estimated_repeat_m=repeat,full_targets=full_count,
                                   rate=score,reference_rate=base),
                  home_link=dict(method='verified_forward',path=link,braking_tail=True))
        e.selection_stats['status']='SELECTED_LINKED_VIEW'
        return leg,float(leg_count),info
