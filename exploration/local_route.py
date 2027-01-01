"""Short verified reconnections to a committed forward observation.

The worker looks for a short path around a new blockage. A projected A*
guide and cubic spline can only propose pivots. Every translation,
pivot, braking tail and return edge is checked with the live 3-D validator.
"""
import math
import time
import numpy as np
from scipy import ndimage as ndi

from . import aisle
from .glide import bypass_reserve, near_home_detour
from .guidance import guide_path, verify_guide
from .home_field import pivot_safe
from .search import wrap


def straight_refuge(e,path,info):
    """A straight, fully checked exit may avoid two stationary flank scans.

    Unknown flanks remain forbidden. Before changing the survey plan, prove a
    return edge, a braking tail and a complete pivot past the launch patch.
    During execution guard_departure still requires a fresh reachable refuge
    from every slow stop and vetoes the command if that proof disappears.
    """
    if (not e.start_region or e.max_displacement>.10 or len(path)!=2
            or not info.get('adaptive') or info.get('search_space')!='forward_corridor'
            or info.get('portal') or info.get('closing_view')
            or e.now<getattr(e,'_moving_until',-math.inf)):
        return False
    a,b=path
    length=math.dist(a[:2],b[:2])
    delta=np.subtract(b[:2],a[:2])
    if (length<e.start_region.radius+e.map.radius or abs(wrap(a[2]-b[2]))>1.e-8
            or delta@[math.cos(a[2]),math.sin(a[2])]<length-1.e-8):
        return False
    # The edge of the 3-radius lookahead can coincide with an obstacle.
    # Require a complete turning refuge on the same measured line.
    r=e.map.radius
    for distance in (1.5*r,2*r,2.5*r,3*r,length):
        if distance>length:
            continue
        q=(*np.add(a[:2],distance*delta/length),a[2])
        if (clear_pivot_disk(e,q) and pivot_safe(e,q)
                and reserve(e,[a,q]) and reserve(e,path)):
            info.update(departure_refuge=list(q),straight_refuge=True,escape_checks=0)
            return True
    return False


def survey_departure(e,path,info):
    """Point the tilted LiDAR at unseen low cells before leaving a safe pivot.

    Only propose pure turns. This does not make unmeasured cells free or
    authorize entry. The caller checks all legs on the current map, and the
    ordinary follower checks the braking horizon at each scan.
    """
    if (len(path) not in (2,3) or info.get('search_space')!='forward_corridor'
            or any(info.get(k) for k in ('portal','side_observation','survey_exit','component_inspection'))
            or not e.start_region or e.max_displacement>.10):
        return path
    start=path[0]
    a,b=path[-2:]
    if math.dist(start[:2],a[:2])>1.e-8:
        return path
    m=e.map
    if math.dist(a[:2],b[:2])<2*m.radius or abs(wrap(b[2]-a[2]))>.01:
        return path
    # The outer flanks of the turning footprint are not covered by a
    # straight sweep. Look at them while they are still in sensor range.
    centre=m.world_to_grid(a[:2])
    win=math.ceil(2*m.radius/m.resolution)
    lo=np.maximum(0,centre-win)
    hi=np.minimum(m.shape[:2],centre+win+1)
    z=m.world_to_grid([0.,0.,m.ground_z+.061])[2]
    slab=np.s_[lo[0]:hi[0],lo[1]:hi[1],z:z+2]
    ij=np.argwhere(((e._planning()[slab]==0)&(m.hits[slab]==0)).any(axis=2))+lo
    xy=m.grid_to_world(ij)-a[:2]
    c,s=math.cos(a[2]),math.sin(a[2])
    along,side=xy@[c,s],xy@[-s,c]
    # Include partially intersecting cells at the outer edge and allow for
    # motion during the turn. The yaw controller releases within tolerance.
    need=((along>m.radius*.8)&(along<1.65*m.radius)
          &(abs(side)>m.half_extents[1])&(abs(side)<=m.radius+m.resolution))
    angles=np.arctan2(side[need],along[need])
    offsets=[]
    groups=[]
    # On an existing pivot sweep through the near side first. When aligned,
    # prioritize the larger group while the original standoff is available.
    initial=wrap(start[2]-a[2])
    for sign in sorted((-1.,1.),key=lambda s:(initial*s<0.,-int((angles*s>0.).sum()))):
        group=angles[angles*sign>0.]
        if len(group):
            groups.append(ij[need][angles*sign>0.].tolist())
            offsets.append(sign*(float(abs(group).max())+e.follower.heading_tolerance))
    if not offsets:
        return path
    prefix=[(*a[:2],wrap(a[2]+d)) for d in offsets]
    info['departure_survey']=dict(unknown_columns=len(angles),offsets=offsets,
                                  revision=m.revision,groups=groups,early_exits=[])
    return [start,*prefix,a,b]


def survey_remaining(e,group):
    i,j=np.asarray(group).T
    m=e.map
    z=m.world_to_grid([0.,0.,m.ground_z+.061])[2]
    slab=(i,j,slice(z,z+2))
    return int(((e._planning()[slab]==0)|(m.hits[slab]>0)).any(axis=1).sum())


def advance_survey(e):
    """End a sweep early only on new free evidence, recheck the next pivot."""
    survey=e.last_plan_info.get('departure_survey')
    f=e.follower
    if (not survey or f.reason!='tracking' or not 1<=f.index<=len(survey['groups'])
            or e.map.revision<=survey['revision']):
        return
    if f.index>1 and 'refuge_retry' not in survey:
        survey['refuge_retry']=e.now
        target=(*e.pose[:2],f.path[-2][2])
        if e.valid(e.pose,target) and straight_refuge(e,f.path[-2:],e.last_plan_info):
            f.index=len(f.path)-2
            f.turning=False
            return
    if survey_remaining(e,survey['groups'][f.index-1]):
        return
    target=(*e.pose[:2],f.path[f.index+1][2])
    if e.valid(e.pose,target):
        survey['early_exits'].append(dict(t=e.now,index=f.index,yaw=e.pose[2]))
        f.index+=1
        f.turning=False


def clear_pivot_disk(e,q):
    """Sufficient full-height circular enclosure of every yaw, including feet.

    Disk failure is inconclusive. Use the exact 3-D yaw sweep in that case.
    This is an additional veto after the follower, never a motion permit.
    """
    m=e.map
    r=m.radius+m.resolution/math.sqrt(2)+1.e-8
    centre=np.asarray(q[:2])
    lo,hi=m.world_to_grid([centre-r,centre+r])
    if not (m._valid(lo) and m._valid(hi)):
        return False
    area=np.s_[lo[0]:hi[0]+1,lo[1]:hi[1]+1]
    zlo,zhi=m.world_to_grid([[0.,0.,m.ground_z+h] for h in m.robot_height])[:,2]
    if zlo<0 or zhi>=m.shape[2]:
        return False
    slab=area+(slice(zlo,zhi+1),)
    unsafe=((e._planning()[slab]==0)|(m.hits[slab]>0)).any(axis=2)
    feet=m._supported()[area]
    if e.start_region is not None:
        feet=feet|e.start_region.support[area]
    for mask,limit in ((unsafe,r),(~feet,math.hypot(*m.foot_offsets)+m.resolution/math.sqrt(2))):
        if mask.any():
            xy=m.grid_to_world(np.argwhere(mask)+lo)
            if (np.linalg.norm(xy-centre,axis=1)<=limit).any():
                return False
    return True


def guard_corridor(e,cmd):
    """Veto straight exploration motion that would consume the last pivot.

    Called after the follower and traffic checks. Use the measured bearing
    rather than the planned centreline after a turn. A narrow interval may
    be bridged only on a checked continuation to a measured turning site.
    """
    info=e.last_plan_info
    if (cmd[0]<=0. or cmd[1] or cmd[2] or not e.cfg.get('local_navigation') or info.get('portal')
            or not (info.get('adaptive') or info.get('fallback_reserve')
                    or info.get('search_space')=='local_reconnection')):
        return cmd
    f=e.follower
    if not 0 < f.index < len(f.path):
        return cmd
    a=tuple(e.pose)
    v=cmd[0]
    stop=.80 if v>.25 else v*(max(1.2,f.horizon) if v>.15 else f.horizon)
    c,s=math.cos(a[2]),math.sin(a[2])
    def at(d):
        return (a[0]+d*c,a[1]+d*s,a[2])
    q=at(stop)
    padded=bypass_reserve(e,a,q)
    if padded and (clear_pivot_disk(e,q) or pivot_safe(e,q)):
        return cmd
    if padded and e.now>=getattr(e,'_moving_until',-math.inf):
        end=f.path[f.index]
        remaining=(end[0]-a[0])*c+(end[1]-a[1])*s
        for gap in (e.map.radius*.5,e.map.radius,1.5*e.map.radius,2*e.map.radius):
            d=min(remaining,stop+gap)
            if d<=stop:
                break
            pivot=at(d)
            tail=at(d+.15*f.horizon)
            back=wrap(a[2]+math.pi)
            if (clear_pivot_disk(e,pivot) and bypass_reserve(e,a,tail)
                    and aisle.open_leg(e,[a,tail]) and e.valid(a,tail)
                    and e.valid((*pivot[:2],back),(*a[:2],back))):
                info['corridor_escape_checks']=info.get('corridor_escape_checks',0)+1
                return cmd
            if d>=remaining:
                break
    reason='tracking_margin_lost' if not padded else 'corridor_turn_unverified'
    info['corridor_veto']=reason
    e.local_repairs.append(dict(t=e.now,reason=reason,pivot=list(q),revision=e.map.revision,
                                pose=list(a),target=list(f.path[f.index])))
    f.reason='unsafe_swept_horizon'
    return (0.,0.,0.)


def guard_departure(e,cmd):
    """Keep a turnaround at the current braking endpoint across route changes."""
    m=e.map
    v,vy,w=cmd
    if v<=0. or vy or w or e.start_region is None:
        return cmd
    if e.max_displacement>e.start_region.radius+m.radius:
        return guard_corridor(e,cmd)
    survey=e.last_plan_info.get('departure_survey')
    fresh=not survey or m.revision>survey['revision']
    x,y,yaw=e.pose
    distance=.80 if v>.25 else v*(max(1.2,e.follower.horizon) if v>.15 else e.follower.horizon)
    q=(x+distance*math.cos(yaw),y+distance*math.sin(yaw),yaw)
    disk=fresh and clear_pivot_disk(e,q)
    ok=disk or (fresh and pivot_safe(e,q))
    if (not ok and fresh and v<=.15 and e.last_plan_info.get('departure_refuge')
            and e.now>=getattr(e,'_moving_until',-math.inf)):
        # A measured forward escape can bridge a gap in TURNING space.
        # It must be on this leg, before its endpoint, and remain entirely
        # traversable both ways. No predicted pivot grants a turn in place.
        u=np.array([math.cos(yaw),math.sin(yaw)])
        back=wrap(yaw+math.pi)
        remaining=float(np.subtract(e.follower.path[e.follower.index][:2],q[:2])@u)
        for gap in dict.fromkeys((m.radius*.5,m.radius,min(remaining,1.5*m.radius),
                                  min(remaining,3*m.radius))):
            if gap>remaining or gap<=0.:
                continue
            end=(*np.add(q[:2],gap*u),yaw)
            brake=(*np.add(end[:2],distance*u),yaw)
            if ((clear_pivot_disk(e,end) or (gap==remaining and pivot_safe(e,end)))
                    and bypass_reserve(e,q,brake)
                    and aisle.open_leg(e,[q,brake]) and e.valid(q,brake)
                    and e.valid((*end[:2],back),(*e.pose[:2],back))):
                ok=True
                e.last_plan_info['escape_checks']+=1
                break
        if not ok and remaining>=2*m.radius and not e.last_plan_info.get('realigned'):
            # Stop before switching headings. The next command must pass
            # the follower, traffic guard and braking checks all over again.
            for offset in (2*e.follower.heading_tolerance,-2*e.follower.heading_tolerance):
                angle=wrap(yaw+offset)
                pivot=(x,y,angle)
                d=min(remaining+distance,3*m.radius)
                end=(x+d*math.cos(angle),y+d*math.sin(angle),angle)
                path=[tuple(e.pose),pivot,end]
                if not (clear_pivot_disk(e,end) and bypass_reserve(e,pivot,end)
                        and reserve(e,path)):
                    continue
                e.last_plan_info['realigned']=dict(t=e.now,goal=list(end),previous=e.goal.tolist())
                e.follower.set_path(path)
                e.goal=np.asarray(end)
                e.goal_since=e.now
                e.goal_timeout=e._path_timeout(path)
                e._route_epoch+=1
                e._prefetched_result=None
                return (0.,0.,0.)
    if survey and ('verified' not in survey or not ok):
        survey.update(verified=bool(ok),check_revision=m.revision,check_time=e.now,
                      remaining_columns=sum(survey_remaining(e,g) for g in survey['groups']),
                      pivot=list(q))
    if ok:
        return cmd
    # During a confirmed encounter the forward escape check above is
    # deliberately disabled. Stop and keep the goal for the next full check
    # instead of turning a temporary hold into a permanently rejected leg.
    if (fresh and v<=.15 and e.last_plan_info.get('departure_refuge')
            and e.now<getattr(e,'_moving_until',-math.inf)):
        return (0.,0.,0.)
    e.last_plan_info['turnaround_veto']=True
    rejection=e.last_rejection if fresh else None
    voxel=(rejection or {}).get('details',{}).get('voxel')
    evidence=m.conflict_evidence([voxel])[0] if voxel is not None else None
    e.local_repairs.append(dict(t=e.now,reason='turnaround_unverified',pivot=list(q),
                                revision=m.revision,rejection=rejection if fresh else 'stale',
                                evidence=evidence))
    e.follower.reason='unsafe_swept_horizon'
    return (0.,0.,0.)


def departure_pivot(e,target,budget=2.):
    """Find a nearby observation with turning space away from unseen flanks."""
    deadline=time.perf_counter()+budget
    m=e.map
    a=tuple(e.pose)
    delta=np.subtract(target[:2],a[:2])
    heading=math.atan2(delta[1],delta[0])
    length=min(1.5*m.radius,float(np.linalg.norm(delta)))
    span=math.ceil((length+m.radius)/m.resolution)+1
    centre=m.world_to_grid(a[:2])
    lo=np.maximum(0,centre-span)
    hi=np.minimum(m.shape[:2],centre+span+1)
    z=m.world_to_grid([0.,0.,m.ground_z+.061])[2]
    slab=np.s_[lo[0]:hi[0],lo[1]:hi[1],z:z+2]
    bad=((e._planning()[slab]==0)|(m.hits[slab]>0)).any(axis=2)
    points=m.grid_to_world(np.argwhere(bad)+lo)-a[:2]
    if not len(points):
        return [],dict(reason='no_flank_constraint')
    choices=[]
    for offset in np.linspace(-.52,.52,27):
        yaw=wrap(heading+offset)
        unit=np.array([math.cos(yaw),math.sin(yaw)])
        along=(points@unit).clip(0.,length)
        gap=np.linalg.norm(points-along[:,None]*unit,axis=1).min()
        pivot=(*a[:2],yaw)
        end=(*np.add(a[:2],length*unit),yaw)
        # A narrow interval between flanks may only admit forward escape.
        # Rank by its width, then require an actual turn AND a checked way
        # back. No intermediate turn is authorized by the ranking.
        if clear_pivot_disk(e,end):
            choices.append((gap-.035*abs(offset),[a,pivot,end]))
    ranked=sorted(choices,reverse=True)[:5]
    # Rejoin the original viewing leg as soon as a full turn is possible.
    # Force the intermediate vertex: a straight shortcut loses its reserve.
    # A single ring can fall between two turning regions. Sample either
    # side of it along each measured lane. Reserve time for a safe fallback.
    for scale in (1.,.85,1.15,1.3,1.5):
        distance=scale*m.radius
        if distance>length or time.perf_counter()>=deadline-.2*budget:
            continue
        for merit,(a,pivot,_) in ranked:
            if time.perf_counter()>=deadline-.2*budget:
                break
            yaw=pivot[2]
            q=(*np.add(a[:2],distance*np.array([math.cos(yaw),math.sin(yaw)])),yaw)
            if not pivot_safe(e,q):
                continue
            tail,_=verify_guide(q,target,[q[:2],target[:2]],e.valid,allow_reverse=False)
            if tail and reserve(e,[a,pivot,*tail]) and time.perf_counter()<deadline:
                return [a,pivot,*tail],dict(search_space='local_reconnection',reason='clear',
                                            departure_refuge=list(q),escape_checks=0,merit=merit,
                                            refuge_distance_m=distance)
    for merit,path in ranked:
        if time.perf_counter()>=deadline:
            return [],dict(reason='departure_search_budget')
        if reserve(e,path):
            return path,dict(search_space='departure_pivot',reason='clear',
                             departure_refuge=list(path[-1]),postponed_target=list(target),
                             escape_checks=0,merit=merit)
    return [],dict(reason='no_verified_departure_pivot')


def regularize(points):
    """Least squares guide with second and third differences, fixed endpoints."""
    p = np.asarray(points,dtype=float)
    if len(p)<3:
        return p.tolist()
    # Resample at common arc length. Keep these as proposals only: the
    # unconstrained solution may cut corners and cross unknown space.
    s = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    n = min(36,max(4,math.ceil(s[-1]/.20)+1))
    u = np.linspace(0.,s[-1],n)
    y = np.column_stack([np.interp(u,s,a) for a in p.T])
    I = np.eye(n)
    D2,D3 = np.diff(I,n=2,axis=0),np.diff(I,n=3,axis=0)
    A = I+4*D2.T@D2+2*D3.T@D3
    y[1:-1] = np.linalg.solve(A[1:-1,1:-1],y[1:-1]-A[1:-1][:,[0,-1]]@y[[0,-1]])
    return y.tolist()


def reserve(e,path):
    if len(path)<2 or not aisle.open_leg(e,path) or not pivot_safe(e,path[-1]):
        return False
    for a,b in zip(path,path[1:]):
        if not e.valid(a,b):
            return False
        length = math.dist(a[:2],b[:2])
        if length < 1.e-7:
            continue
        if length < .28 or not bypass_reserve(e,a,b):
            return False
        c,s = math.cos(b[2]),math.sin(b[2])
        if ((b[0]-a[0])*c+(b[1]-a[1])*s < length-1.e-6
                or abs(wrap(a[2]-b[2])) > 1.e-7):
            return False
        stop = .15*e.follower.horizon
        q = (b[0]+stop*c,b[1]+stop*s,b[2])
        if not aisle.open_leg(e,[b,q]) or not e.valid(b,q):
            return False
    # Reversing the order of vertices still means walking forward with
    # heading + pi. No planned point may bootstrap unobserved space.
    back = [(p[0],p[1],wrap(p[2]+math.pi)) for p in reversed(path)]
    return all(e.valid(a,b) for a,b in zip(back,back[1:]))


def home_link_valid(e,goal,path):
    """Check the predicted endpoint and the entire connection on this map."""
    from .return_route import return_valid
    return bool(path and np.allclose(goal,path[0],rtol=0.,atol=1.e-8)
                and math.dist(path[-1][:2],e.start[:2])<=.12+1.e-9
                and e.valid(goal,goal)
                and all((b[0]-a[0])*math.cos(b[2])+(b[1]-a[1])*math.sin(b[2])>=-1.e-8
                        and return_valid(e,a,b) for a,b in zip(path,path[1:])))


def home_link_budget(e,goal):
    if not e.cfg.get('return_home') or not e.boundary_trusted:
        return None
    distance=math.dist(goal[:2],e.start[:2])
    field=getattr(e,'_home_field',None)
    remaining=field.estimate(goal[:2]) if field else distance
    reserve_s=remaining/min(.24,e.cfg['speed_mps'])+math.pi/e.cfg['yaw_speed_rps']
    if distance<=2*e.map.radius or aisle.budget_left(e)>max(22.,reserve_s):
        return None
    return reserve_s


def late_home_link(e,goal,info):
    """Late fallback observations must retain a full forward route home.

    Run only in selection. The live controller rechecks the returned edges
    before accepting the observation. Return itself always plans afresh.
    """
    from copy import copy
    from .return_route import plan_return
    reserve_s=home_link_budget(e,goal)
    if reserve_s is None:
        return True
    # Bound cumulative search time across candidates within one snapshot.
    stats=e.selection_stats
    budget=1.1-stats.get('home_link_wall_s',0.)
    if budget<=0.:
        stats['home_link_rejections']=stats.get('home_link_rejections',0)+1
        return False
    trial=copy(e)
    trial._physical_pose=getattr(e,'_physical_pose',e.pose).copy()
    trial.pose=np.asarray(goal,float).copy()
    began=time.perf_counter()
    path,meta=plan_return(trial,max_wall_s=budget)
    stats['home_link_wall_s']=stats.get('home_link_wall_s',0.)+time.perf_counter()-began
    if not home_link_valid(e,goal,path):
        stats['home_link_rejections']=stats.get('home_link_rejections',0)+1
        return False
    info['home_link']=dict(method=meta['method'],path=path,estimated_s=reserve_s)
    return True


def reserved_approach(e,path,info):
    """Apply the local route contract to exploration fallback motion.

    Lattice paths often split one straight into 10 cm cells. Only join
    consecutive forward steps on exactly the same heading and line. Keep
    every pivot, including its sign, and verify the full joined sweeps.
    An unverified approach is not a finding about the target's visibility.
    """
    if not path or not e.cfg.get('local_navigation') or e.cfg.get('camera_route')!='adaptive':
        return path
    # The controller will veto a late outward detour even on a clear map.
    # Try another candidate in this search instead of repeatedly handing
    # back the same unusable goal. Never apply this to the return planner.
    if near_home_detour(e,path):
        stats=e.selection_stats
        stats['home_detours_filtered']=stats.get('home_detours_filtered',0)+1
        return []
    joined=[path[0]]
    last_straight=False
    for a,b in zip(path,path[1:]):
        dx,dy=b[0]-a[0],b[1]-a[1]
        c,s=math.cos(a[2]),math.sin(a[2])
        straight=(abs(wrap(b[2]-a[2]))<1.e-10 and abs(dx*s-dy*c)<1.e-10
                  and dx*c+dy*s>1.e-7)
        if straight and last_straight:
            joined[-1]=b
        else:
            joined.append(b)
        last_straight=straight
    if not reserve(e,joined):
        stats=e.selection_stats
        stats['reserve_rejections']=stats.get('reserve_rejections',0)+1
        return []
    if not late_home_link(e,joined[-1],info):
        return []
    info.update(fallback_reserve=True,joined_steps=len(path)-len(joined))
    return joined


def reconnect(e,target,budget=2.):
    if not math.isfinite(budget) or budget<=0.:
        return [],dict(reason='invalid_repair_budget')
    start = tuple(e.pose)
    delta = np.subtract(target[:2],start[:2])
    length = np.linalg.norm(delta)
    if not (.65 <= length <= 6.) or not e.valid(start,start):
        return [],dict(reason='outside_local_range')
    deadline = time.perf_counter()+budget
    unit = delta/length
    lateral = np.array([-unit[1],unit[0]])
    m = e.map
    g = e.grid
    # Restrict the search guide to measured columns. This is deliberately
    # stricter than a final multilayer test, never authorizes a shortcut.
    free = g['known_free'] & g['supported'] & ~g['overhead']
    clearance = ndi.distance_transform_edt(free)*m.resolution
    from .spline import detour
    proposals = [('direct',[start[:2],target[:2]],None)]
    fallback=[]
    refinements=[]
    # Reserve most of the worker deadline for verified motion and fallback.
    fit_deadline=min(deadline,time.perf_counter()+min(.25,.20*budget))
    for r in (m.radius+.08,min(m.half_extents)+.10):
        guide = guide_path(m,g,start,target,clearance,clearance_radius=r,max_expansions=2400)
        if len(guide)>2:
            curve,attempt=detour(e,guide,fit_deadline)
            refinements.append(attempt)
            if curve:
                proposals.append(('spline',curve,attempt))
            fallback.extend([('regularized',regularize(guide),None),('astar',guide,None)])
    proposals.extend(fallback)
    # An almost occluded departure can have no circular guide even though
    # the oriented 3-D body can leave. Propose both sides in body coordinates.
    for offset in (.18,.36,.60,.86):
        if offset > .52*length:
            break
        for sign in (-1.,1.):
            mid = start[:2]+.5*delta+sign*offset*lateral
            proposals.append(('offset',[start[:2],mid,target[:2]],None))
    cache = {}
    def valid(a,b):
        key=(tuple(a),tuple(b))
        if key not in cache:
            cache[key] = (bypass_reserve(e,a,b) and aisle.open_leg(e,[a,b]) and e.valid(a,b))
        return cache[key]
    choices = []
    for method,proposal,attempt in proposals:
        left = deadline-time.perf_counter()
        if left <= 0:
            break
        path,check = verify_guide(start,target,proposal,valid,max_wall_s=left,allow_reverse=False)
        if attempt is not None:
            attempt.update(connection=check['reason'],verified=False)
        if not path or len(path)>10 or math.dist(path[-1][:2],target[:2])>1.e-6:
            continue
        length_m,repeat,turn,counter = aisle.path_stats(path,aisle.trail(e))
        if (length_m > 1.7*length+.25 or turn > math.pi*1.4
                or any(abs(wrap(b[2]-a[2]))>math.pi*.6 for a,b in zip(path,path[1:]))):
            continue
        cost = length_m/.30+turn/e.cfg['yaw_speed_rps']+counter+repeat/.3
        if cost > aisle.budget_left(e) or not reserve(e,path):
            continue
        if time.perf_counter()>=deadline:
            break
        if attempt is not None:
            attempt.update(verified=True,cost_s=cost)
        choices.append((cost,path,method,attempt))
        if len(path)<=3 or len(choices)>=3:
            break
    if not choices:
        return [],dict(reason='no_verified_local_repair',checks=len(cache),spline_attempts=refinements)
    cost,path,method,chosen = min(choices,key=lambda item:item[0])
    if chosen is not None:
        chosen['selected']=True
    return path,dict(reason='clear',search_space='local_reconnection',
                     estimated_cost_s=cost,checks=len(cache),alternatives=len(choices),
                     guide_method=method,spline_attempts=refinements)


def schedule(e):
    """Preserve a routine viewing goal once. Portal and scan actions are atomic."""
    f = e.follower
    info = e.last_plan_info
    if (not e.cfg.get('local_navigation') or not e.cfg.get('async_selection')
            or e.goal is None or e.corners is None or e.corners.active is not None
            or info.get('search_space') not in ('forward_corridor','sensor_grid_guidance_full_3d_verified')
            # A lost escape is a veto on this goal. Let the planner put
            # it on cooldown instead of immediately repairing to itself.
            or any(info.get(k) for k in ('portal','side_observation','survey_exit','component_inspection','corridor_veto'))
            or f.index >= len(f.path) or f.reason not in ('tracking','unsafe_swept_horizon')
            or not .65 <= math.dist(e.pose[:2],e.goal[:2]) <= 6.):
        return False
    if f.reason=='tracking':
        # Before reaching a new obstruction retain enough space to turn.
        # A broad-phase alert alone is insufficient to abandon a valid leg.
        if (f.index!=len(f.path)-1 or e.now-e._local_check < .35
                or e.now < getattr(e,'_moving_until',-math.inf)):
            return False
        e._local_check = e.now
        x,y,yaw = e.pose
        d = min(1.45,math.dist(e.pose[:2],e.goal[:2]))
        if abs(wrap(yaw-e.goal[2])) > .10:
            return False
        q = (x+d*math.cos(yaw),y+d*math.sin(yaw),yaw)
        if bypass_reserve(e,e.pose,q) or e.valid(e.pose,q):
            return False
    goal = tuple(e.goal)
    e.local_repairs.append(dict(t=e.now,target=goal,reason=f.reason))
    e._clear_active_path()
    e._repair_goal = goal
    e.reobserve_until = e.now+1.2
    e._handoff_counts['blocked']+=1
    return True


def worker(e):
    if (e.last_plan_info.get('turnaround_veto')
            and e.start_region is not None and e.max_displacement<e.start_region.radius):
        path,info=departure_pivot(e,e._repair_goal)
    else:
        path,info = reconnect(e,e._repair_goal)
    e.follower.set_path(path)
    e.goal = np.asarray(path[-1]) if path else None
    e.last_plan_info = info
    status='DEPARTURE_PIVOT' if info.get('search_space')=='departure_pivot' else 'LOCAL_REPAIRED'
    e.selection_stats = dict(status=status if path else 'LOCAL_RESELECT',
                             reason=info['reason'],searched_all=False)
    return 0.
