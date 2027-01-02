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


def recent_dwell(e):
    """Time spent near the current measured position, for ranking only.

    A future endpoint is never a visited pose. Discontinuities in LIO
    history terminate the estimate instead of being counted as residence.
    """
    if getattr(e,'_prefetch_anchor',None) is not None:
        return 0.
    since=e.now
    for t,x,y,*_ in reversed(e.history):
        if not 0.<=since-t<=.35 or math.hypot(x-e.pose[0],y-e.pose[1])>.50:
            break
        since=t
        if e.now-since>=25.:
            break
    return e.now-since


def observation_exit(e, clear, sweep):
    """Compare a stationary view with observing during a turn AND an exit.

    The normal corridor generator can miss usable short links at a shoulder.
    Require new views on the translating part itself. A useful turn followed
    by a pointless translation must not earn a moving observation.
    """
    from .local_route import reserve as local_reserve
    from .mission_progress import corridor_retrace
    from .residual_views import route_gains, useful, costly_departure
    left=aisle.budget_left(e)
    if (not e.cfg.get('local_navigation') or not e.boundary_trusted or left<12.
            or e.now<getattr(e,'_moving_until',-math.inf)
            or (sweep and sweep[2].get('residual_view',{}).get('trigger')!='no_fresh_leg')):
        return sweep
    a=tuple(e.pose)
    previous=e.last_plan_info.get('lateral',{})
    after_side=previous.get('result')=='reached'
    dwell=recent_dwell(e)
    if (not after_side and dwell<6.
            and (not sweep or abs(wrap(sweep[0][-1][2]-a[2]))<1.1)):
        return sweep
    rate=e.cfg['yaw_speed_rps']
    speed=min(.24,e.cfg['speed_mps'])
    trail=aisle.trail(e)
    field=getattr(e,'_home_field',None)
    remaining=field.estimate if field else lambda q:math.dist(q,e.start[:2])
    home=remaining(a[:2])
    choices=[]
    task=e.task()
    for deg in range(-130,131,10):
        angle=math.radians(deg)
        yaw=wrap(a[2]+angle)
        pivot=(*a[:2],yaw)
        u=np.array([math.cos(yaw),math.sin(yaw)])
        for length in (2.4,1.65,1.1):
            eta=1.5+abs(angle)/rate+length/speed
            if eta>left:
                continue
            xy=np.asarray(a[:2])+length*u
            cell=e.map.world_to_grid(xy)
            if (not e.map._valid(cell) or not task[tuple(cell)]
                    or clear[tuple(cell)]<e.map.radius+.08
                    or not e.grid['supported'][tuple(cell)] or trail.query(xy)[0]<.48
                    or any(e.now-t<15. and math.dist(xy,(x,y))<.45 for x,y,_,t in e.failed)):
                continue
            q=(*xy,yaw)
            path=[a,pivot,q] if deg else [a,q]
            if (corridor_retrace(e,path) or not aisle.open_leg(e,path)
                    or not bypass_reserve(e,pivot,q)):
                continue
            _,overlap,_,_=aisle.path_stats(path,trail)
            extra=max(0.,length+remaining(xy)-home)
            if overlap>.35*length or (left<eta+remaining(xy)/speed and remaining(xy)>home):
                continue
            cost=eta+1.6*overlap/speed+extra/speed*min(1.,25./left)
            choices.append((path,cost,eta,length,angle))
    if not choices:
        return sweep
    routes=[path for path,*_ in choices]
    turns=[path[:-1] for path in routes]
    counts=list(route_gains(e,a,routes+turns+([sweep[0]] if sweep else [])))
    def weight(g):
        n,floor,low,weak=g
        return n+2*floor+3*low+weak
    reference=0.
    if sweep:
        # A stationary scan still has to leave the same footprint afterwards.
        reference=weight(counts[-1])/(sweep[2]['residual_view']['estimated_s']+e.map.radius/speed)
    ranked=[]
    for i,(path,cost,eta,length,angle) in enumerate(choices):
        full=counts[i]
        extra=full[0]-counts[i+len(choices)][0]
        if extra<8 or not useful(full):
            continue
        # Prefer parallax and a smaller turn when most of the score can be
        # obtained without moving. Each target remains a single prediction.
        score=weight(full)/cost*(1.+extra/full[0])/(1.+(angle/(math.pi/2))**2*.35)
        if score<.65*reference:
            continue
        ranked.append((score,i,extra))
    e.selection_stats['observation_exits']=len(ranked)
    for score,i,extra in sorted(ranked,reverse=True)[:12]:
        path,cost,eta,length,angle=choices[i]
        info=dict(reason='clear',search_space='forward_corridor',length_m=length,
                  travel_yaw=path[-1][2],adaptive=True,local_bypass=True,
                  observation_exit=dict(after_side=after_side,dwell_s=dwell,turn_rad=angle,
                      motion_targets=extra,targets=counts[i][0],estimated_s=eta,
                      rate=score,stationary_rate=reference))
        if (not costly_departure(e,path,info) and local_reserve(e,path)
                and reserve(e,path)):
            e.selection_stats['status']='SELECTED_OBSERVATION_EXIT'
            return path,float(counts[i][0]),info
    return sweep


def lane_samples(e):
    """Sample exact approach chords as well as a body-relative angular fan.

    A few degrees can separate a padded exit from a clipped corner. Sample
    sparse points on the *measured* incoming trace, including slight normal
    offsets. History does not supply free space or an executable reverse.
    """
    start=tuple(e.pose)
    previous=None
    sampled=0
    for _,x,y,*_ in reversed(e.history):
        length=math.dist((x,y),start[:2])
        if length>3.6 or sampled>=12:
            break
        if length<1.05 or (previous and math.dist((x,y),previous)<.24):
            continue
        previous=(x,y)
        sampled+=1
        yaw=math.atan2(y-start[1],x-start[0])
        for shift in (0.,e.map.resolution,-e.map.resolution):
            turn=wrap(yaw+math.atan2(shift,length)-start[2])
            if abs(turn)<=math.radians(130):
                yield turn,math.hypot(length,shift),'approach'
    for deg in range(-130,131,10):
        for length in (1.1,1.55,2.1,2.65):
            yield math.radians(deg),length,'fan'


def revisit_exit(e,sweep):
    """After measured dwell, look for missing surfaces along a known lane.

    Invoked only if no fresh departure was found. Use the same inspection
    retrace policy as targeted gap views. An immediate about-face into the
    previous aisle remains disallowed. Only translating gain can justify a
    repeat, and a large scan alone never earns a departure.
    """
    from .local_route import reserve as local_reserve
    from .mission_progress import corridor_retrace
    from .residual_views import route_gains, useful, costly_departure
    left=aisle.budget_left(e)
    if (not e.cfg.get('local_navigation') or not e.boundary_trusted or left<=35.
            or e.now<getattr(e,'_moving_until',-math.inf)
            or (sweep and sweep[2].get('residual_view',{}).get('trigger')!='no_fresh_leg')):
        return sweep
    dwell=recent_dwell(e)
    if dwell<6. or e.now-getattr(e,'last_lane_view',-math.inf)<24.:
        return sweep
    start=tuple(e.pose)
    memory=aisle.trail(e)
    field=getattr(e,'_home_field',None)
    remaining=field.estimate if field else lambda xy:math.dist(xy,e.start[:2])
    speed=min(.24,e.cfg['speed_mps'])
    rate=e.cfg['yaw_speed_rps']
    info=dict(search_space='observed_lane_view',adaptive=True,local_bypass=True,reason='clear')
    candidates=[]
    for turn,length,source in lane_samples(e):
        yaw=wrap(start[2]+turn)
        pivot=(*start[:2],yaw)
        q=(start[0]+length*math.cos(yaw),start[1]+length*math.sin(yaw),yaw)
        cell=e.map.world_to_grid(q[:2])
        if (not e.map._valid(cell) or not e.grid['supported'][tuple(cell)]
                or e.grid['overhead'][tuple(cell)] or not bypass_reserve(e,pivot,q)
                or any(e.now-t<15. and math.dist(q[:2],(x,y))<.45 for x,y,_,t in e.failed)):
            continue
        path=[start,pivot,q] if abs(turn)>1.e-8 else [start,q]
        if (not aisle.open_leg(e,path) or corridor_retrace(e,path,info)
                or aisle.inspection_cost(e,path,memory) is None):
            continue
        _,repeat,_,_=aisle.path_stats(path,memory)
        eta=1.5+abs(turn)/rate+length/speed
        extra=max(0.,remaining(q[:2])-remaining(start[:2]))
        if (not repeat or (extra>0 and eta+remaining(q[:2])/speed>left)
                or costly_departure(e,path,dict(search_space='forward_corridor'))):
            continue
        cost=eta+(1.6*repeat+extra)/speed
        candidates.append((path,turn,length,repeat,cost,source))
    e.selection_stats['lane_views']=len(candidates)
    e.selection_stats['approach_chords']=sum(q[-1]=='approach' for q in candidates)
    if not candidates:
        return sweep
    routes=[row[0] for row in candidates]
    counts=list(route_gains(e,start,routes+[p[:-1] for p in routes]))
    ranked=[]
    for i,(_,turn,_,_,cost,_) in enumerate(candidates):
        full=counts[i]
        n,floor,low,weak=[v-u for v,u in zip(full,counts[i+len(routes)])]
        if n<8 or not useful(full):
            continue
        score=(n+2*floor+3*low+weak)/cost
        ranked.append((score,i,n))
    # Keep the original fan's validation budget. Nearby samples from one
    # approach must not crowd out all the other directions.
    quota={'fan':12,'approach':6}
    for score,i,n in sorted(ranked,reverse=True):
        path,turn,length,repeat,_,source=candidates[i]
        if not quota[source]:
            continue
        quota[source]-=1
        if not local_reserve(e,path) or not reserve(e,path):
            continue
        info.update(length_m=length,travel_yaw=path[-1][2],observation_exit=dict(
            source=source,dwell_s=dwell,turn_rad=turn,overlap_m=repeat,targets=counts[i][0],
            motion_targets=n,rate=score))
        e.selection_stats.update(status='SELECTED_OBSERVED_LANE_VIEW')
        return path,float(counts[i][0]),info
    return sweep


def exit_still_useful(e,path):
    """The latest camera measurements may have resolved a planned view."""
    from .residual_views import route_gains, useful
    if (not e.boundary_trusted or e.now<getattr(e,'_moving_until',-math.inf)
            or len(path)<2 or math.dist(path[-2][:2],path[-1][:2])<.45):
        return False
    full,turn=route_gains(e,tuple(e.pose),[path,path[:-1]])
    return useful(full) and full[0]-turn[0]>=8


def pivot_preview(e,path,delta):
    """Check the braking tail, both directions and the signed future sweep."""
    from .local_route import reserve as local_reserve
    from .residual_views import pivot_room
    b=path[-1]
    target=(*b[:2],wrap(b[2]+delta))
    return (reserve(e,path) and local_reserve(e,path) and pivot_room(e,b,target)
            and e.valid(b,target) and e.valid(target,b))


def move_pivot(e,clear,sweep):
    """Compare observing here with a new view on a forward baseline.

    Travel can have little instantaneous gain facing a blank surface even
    when a turn from a new baseline exposes useful surfaces. Predict that
    turn explicitly but commit only the approach, never its future yaw.
    """
    from .mission_progress import corridor_retrace
    from .residual_views import route_gains, useful, costly_departure
    if not sweep or sweep[2].get('residual_view',{}).get('trigger')!='no_fresh_leg':
        return sweep
    a=tuple(e.pose)
    turn=wrap(sweep[0][-1][2]-a[2])
    left=aisle.budget_left(e)
    if (not e.cfg.get('local_navigation') or not e.boundary_trusted or abs(turn)<1.35
            or left<18. or e.last_plan_info.get('pivot_preview')
            or e.now<getattr(e,'_moving_until',-math.inf)):
        return sweep
    memory=aisle.trail(e)
    task=e.task()
    rate=e.cfg['yaw_speed_rps']
    speed=min(.24,e.cfg['speed_mps'])
    field=getattr(e,'_home_field',None)
    home=field.estimate if field else lambda p: math.dist(p,e.start[:2])
    options=[]
    for deg in (0,-7,7,-15,15,-25,25,-40,40):
        angle=math.radians(deg)
        yaw=wrap(a[2]+angle)
        p=(*a[:2],yaw)
        for length in (2.8,2.15,1.55,1.1):
            q=(a[0]+length*math.cos(yaw),a[1]+length*math.sin(yaw),yaw)
            cell=e.map.world_to_grid(q[:2])
            if (not e.map._valid(cell) or not task[tuple(cell)] or not e.grid['supported'][tuple(cell)]
                    or clear[tuple(cell)]<e.map.radius+.12 or memory.query(q[:2])[0]<.6
                    or any(e.now-t<15. and math.dist(q[:2],(x,y))<.45 for x,y,_,t in e.failed)):
                continue
            path=[a,p,q] if deg else [a,q]
            if (corridor_retrace(e,path) or not aisle.open_leg(e,path)
                    or not bypass_reserve(e,p,q)):
                continue
            _,overlap,_,_=aisle.path_stats(path,memory)
            if overlap>.3*length:
                continue
            extra=max(0.,length+home(q[:2])-home(a[:2]))
            for delta in (math.copysign(math.pi/2,turn),math.copysign(2.15,turn),
                          -math.copysign(math.pi/2,turn)):
                eta=1.5+length/speed+(abs(angle)+abs(delta))/rate
                if eta>left or (eta+home(q[:2])/speed>left and home(q[:2])>home(a[:2])):
                    continue
                cost=eta+(1.6*overlap+min(1.,25./left)*extra)/speed
                options.append((path,delta,cost,length))
    if not options:
        return sweep
    routes=[path+[(*path[-1][:2],wrap(path[-1][2]+delta))] for path,delta,_,_ in options]
    counts=list(route_gains(e,a,[sweep[0]]+routes))
    def weight(g):
        n,floor,low,weak=g
        return n+2*floor+3*low+weak
    # A sweep before continuing along the incoming heading incurs two
    # rotations. Discount the second one as a possible change of plan.
    reference=weight(counts[0])/(1.5+1.5*abs(turn)/rate)
    ranked=[]
    for (path,delta,cost,length),g in zip(options,counts[1:]):
        score=weight(g)/cost
        if useful(g) and score>=reference*.65:
            ranked.append((score,path,delta,length,g))
    e.selection_stats['pivot_candidates']=len(ranked)
    for score,path,delta,length,g in sorted(ranked,key=lambda r:-r[0])[:18]:
        preview=dict(delta_rad=delta,estimated_targets=g[0],score=score,
                     stationary_rate=reference,original_turn_rad=turn)
        info=dict(reason='clear',search_space='forward_corridor',length_m=length,
                  travel_yaw=path[-1][2],adaptive=True,local_bypass=True,pivot_preview=preview)
        if not costly_departure(e,path,info) and pivot_preview(e,path,delta):
            e.selection_stats['status']='SELECTED_PIVOT_APPROACH'
            return path,float(g[0]),info
    return sweep


def preview_still_useful(e,path,preview):
    from .residual_views import route_gains, useful
    delta=preview['delta_rad']
    if (not e.boundary_trusted or e.now<getattr(e,'_moving_until',-math.inf)
            or not pivot_preview(e,path,delta)):
        return False
    q=path[-1]
    trial=path+[(*q[:2],wrap(q[2]+delta))]
    return useful(next(route_gains(e,tuple(e.pose),[trial])))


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
    if not e.cfg.get('local_navigation') or aisle.budget_left(e)<=35.:
        return coarse
    turn=abs(wrap(coarse[0][-1][2]-yaw)) if coarse else math.pi
    if turn>math.pi/2:
        # Try to preserve a forward departure before considering a reversal.
        angles = [wrap(yaw+sign*math.radians(k)) for k in range(5,46,5)
                  if k%15 for sign in (-1,1)]
        extra = _candidates(e,angles,*args)
        refined = choose_route(e,extra,novelty)
        e.selection_stats.update(refine_candidates=len(extra),refine_selected=bool(refined))
        if refined:
            refined[2]['refined_heading']=True
            coarse=refined
    if coarse is None:
        return None
    path,_,info=coarse
    turn=abs(wrap(path[-1][2]-yaw))
    if turn<math.pi/4 or info['length_m']>=2*e.map.radius:
        return coarse
    # A short cross-aisle step can be followed by another large pivot.
    # Test both shoulders between the coarse rays. Keep the original when
    # no longer, higher-ranked and fully reversible observation is available.
    angles=[wrap(yaw+sign*math.radians(k)) for k in range(50,106,5)
            if k%15 for sign in (-1,1)]
    extra=[item for item in _candidates(e,angles,*args)
           if item[1]>=info['length_m']+e.map.radius]
    previous=dict(e.selection_stats)
    longer=choose_route(e,extra,novelty)
    keep=bool(longer and longer[2]['rank']>info['rank'])
    if not keep:
        e.selection_stats.clear()
        e.selection_stats.update(previous)
    detail=dict(original_length_m=info['length_m'],original_turn_rad=turn,
                original_rank=info['rank'],candidates=len(extra),
                alternate_rank=longer[2]['rank'] if longer else None,selected=keep)
    e.selection_stats['short_bend']=detail
    choice=longer if keep else coarse
    choice[2]['short_bend']=detail
    return choice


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
