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
    for fraction in (1.,.8,.6):
        size=min(length*fraction,(left-turn/rate-1.)*speed)
        if size<e.map.radius:
            break
        b=(a[0]+size*math.cos(yaw),a[1]+size*math.sin(yaw),yaw)
        leg=prefix+[b]
        if (corridor_retrace(e,leg)
                or any(e.now-t<15. and math.dist(b[:2],(x,y))<.45 for x,y,_,t in e.failed)
                or not all(e.valid(u,v) for u,v in zip(leg,leg[1:]))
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
        e.selection_stats.update(status='SELECTED_CLOSING_VIEW')
        return leg,float(local[0]),info
    return None
