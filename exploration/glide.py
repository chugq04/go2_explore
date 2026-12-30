"""Optional in-aisle camera observations, using only the current sensor map."""
import math
import numpy as np

from . import aisle
from .search import wrap
from .visual_route import deficits,path_samples,predict,target_keys


BYPASS_RESERVE_M=.08


def bypass_reserve(e,a,b):
    """Extra lateral tracking room along a forward bypass, never a motion permit.

    Reject occupied cell squares in a padded corridor along the nominal
    straight. Pivot and full 3D swept-volume checks remain independent.
    """
    m=e.map
    delta=np.subtract(b[:2],a[:2])
    length=float(np.linalg.norm(delta))
    if length<1.e-8:
        return True
    axis=delta/length
    normal=np.array([-axis[1],axis[0]])
    projection=.5*m.resolution*np.abs(axis).sum()
    hx,hy=m.half_extents
    pad=m.radius+BYPASS_RESERVE_M+projection
    lo=np.maximum(0,m.world_to_grid(np.minimum(a[:2],b[:2])-pad))
    hi=np.minimum(m.shape[:2],m.world_to_grid(np.maximum(a[:2],b[:2])+pad)+1)
    if (lo>=hi).any():
        return False
    ids=np.argwhere(e.grid['obstacle'][lo[0]:hi[0],lo[1]:hi[1]])+lo
    relative=m.grid_to_world(ids)-a[:2]
    along=relative@axis
    return not ((along>=-hx-projection)&(along<=length+hx+projection)&
                (np.abs(relative@normal)<=hy+BYPASS_RESERVE_M+projection)).any()


def finish_exit(e,path):
    """Reserve slow braking and a complete turnaround at a late view."""
    from .home_field import pivot_safe
    a,q=path[-2:]
    if math.dist(a[:2],q[:2])<1.e-8:
        return True  # A pure turn keeps the existing position.
    stop=.15*e.follower.horizon
    b=(q[0]+stop*math.cos(q[2]),q[1]+stop*math.sin(q[2]),q[2])
    return (aisle.open_leg(e,[q,b]) and bypass_reserve(e,a,b)
            and e.valid(q,b) and pivot_safe(e,q))


def additional_floor(e,straight,turns):
    """Subtract everything predicted along the current and next straight."""
    base=[straight[0]]+path_samples(straight)
    if getattr(e,'_prefetch_anchor',None) is not None:
        base.extend(path_samples([e._physical_pose]+e.follower.path[e.follower.index:]))
    samples=[path_samples([straight[0],q]) for q in turns]
    poses=list(dict.fromkeys(base+[p for group in samples for p in group]))
    views=dict(zip(poses,predict(e,poses)))
    skip=set().union(*(views[p] for p in base))
    keys={k for group in views.values() for k in group if k[2]==-1 and k not in skip}
    missing=deficits(e.camera_coverage,target_keys(e,keys))
    roof=set()
    for k in missing:
        xy=(np.asarray(k[:2])+.5)*e.camera_coverage.resolution
        cell=e.map.world_to_grid(xy)
        if e.map._valid(cell) and e.grid['overhead'][tuple(cell)]:
            roof.add(k)
    return [len(set().union(*(views[p] for p in group)) & roof) for group in samples]


def lateral_gaps(e,turns):
    """Unconfirmed measured ground beneath low returns in each side sector.

    This is a bearing of interest only. It has no visibility or free-space
    semantics and is never used in the predicted hit count or ledger.
    """
    obj=e.camera_objective
    targets,origin=e._route_targets if obj is None else (obj.targets,obj.origin)
    cells=np.argwhere(targets[:,:,0] & targets[:,:,7:10].any(axis=2))+origin
    ledger=e.camera_coverage
    missing=deficits(ledger,((x,y,-1) for x,y in cells.tolist()))
    if not missing:
        return [0]*len(turns)
    points=(np.asarray(list(missing))[:,:2]+.5)*ledger.resolution
    result=[]
    for x,y,yaw in turns:
        u=np.array([math.cos(yaw),math.sin(yaw)])
        delta=points-(x,y)
        depth=delta@u
        result.append(int(((depth>.70)&(depth<3.25)&
                           (abs(delta@np.array([-u[1],u[0]]))<.60*depth)).sum()))
    return result


def side_look(e,proposal,clear):
    """One observed stop on a through leg, with both turns planned together."""
    path,gain,info=proposal
    if (info.get('search_space')!='forward_corridor' or len(path) not in (2,3)
            or any(k in info for k in ('survey_followup','earlier_bend_m'))
            or ('survey_exit' in info and not info.get('home_lane'))
            or e.now-e.began<9. or e.now-e.last_side_look<56. or e.side_looks>=2
            or aisle.budget_left(e)<75. or math.dist(path[0][:2],path[-1][:2])<(.8 if e.side_looks else 1.25)
            or not e.grid['overhead'].any()):
        return proposal
    a,b=path[0],path[-1]
    if (abs(wrap(b[2]-a[2]))>.32 or not aisle.open_leg(e,path)
            or clear[tuple(e.map.world_to_grid(a[:2]))]<e.map.radius+.14):
        return proposal
    turns=[(*a[:2],wrap(a[2]+s*angle)) for s in (1,-1) for angle in (1.1,1.52)]
    counts=additional_floor(e,path,turns)
    gaps=lateral_gaps(e,turns)
    info['side_forecast']=counts
    info['side_sector_gaps']=gaps
    choices=[]
    for q,n,gap in zip(turns,counts,gaps):
        second=e.side_looks==1 and n>=4 and gap>=100
        probe=abs(wrap(q[2]-a[2]))>1.4 and ((not e.side_looks and gap>=35) or second)
        if n<16 and not probe:
            continue
        # A short correction on resuming a through leg need not rule out
        # the only high-yield view on this side of the room.
        if wrap(q[2]-a[2])*wrap(b[2]-a[2])<-.12 and not second:
            continue
        eta=2.+(abs(wrap(q[2]-a[2]))+abs(wrap(b[2]-q[2])))/e.cfg['yaw_speed_rps']
        choices.append(((n+min(gap,120)*.15)/eta,n,q,gap))
    for _,n,q,gap in sorted(choices,reverse=True):
        resume=(*a[:2],b[2])
        if e.valid(a,q) and e.valid(q,resume):
            e.selection_stats.update(status='SELECTED_THROUGH_OBSERVATION')
            return [a,q,resume,b],gain,dict(info,side_observation=dict(
                predicted_extra_low_floor=n,turn_rad=wrap(q[2]-a[2]),sector_gaps=gap))
    return proposal


def junction_gain(e,a,q,resume,b):
    """Extra floor and surface views relative to the inward continuation."""
    direct=[a]+path_samples([a,resume,b])
    if getattr(e,'_prefetch_anchor',None) is not None:
        direct+=path_samples([e._physical_pose]+e.follower.path[e.follower.index:])
    samples=path_samples([a,q])
    views=predict(e,direct+samples,stride=2)
    new=set().union(*views[len(direct):])-set().union(*views[:len(direct)])
    missing=deficits(e.camera_coverage,target_keys(e,new))
    return len(missing),sum(k[2]==-1 for k in missing)


def watch_junction(e,proposal):
    """Get a lateral view at the junction before committing to an excursion."""
    path,_,info=proposal
    if (info.get('search_space')!='forward_corridor' or len(path)!=3
            or info.get('earlier_bend_m') or info.get('survey_exit') or info.get('survey_followup')
            or not e.boundary_trusted
            or not 38.<aisle.budget_left(e)<113. or e.now-e.last_side_look<22.
            or e.side_looks>=3):
        return None
    a,q,end=path
    delta=e.start[:2]-a[:2]
    distance=float(np.linalg.norm(delta))
    toward=math.atan2(delta[1],delta[0])
    if (not 2.1<distance<4.85 or abs(wrap(toward-a[2]))>1.1
            or not .76<abs(wrap(q[2]-a[2]))<1.98
            or abs(wrap(toward-q[2]))<1.27
            or math.dist(a[:2],end[:2])<1.2 or not e.valid(a,q)):
        return None
    for shift in (0.,.12,-.12,.23,-.23):
        yaw=wrap(toward+shift)
        resume=(*a[:2],yaw)
        if not e.valid(q,resume):
            continue
        for d in (min(distance-1.35,2.4),1.15,.75):
            if d>distance-.95:
                continue
            b=(a[0]+d*math.cos(yaw),a[1]+d*math.sin(yaw),yaw)
            route=[a,q,resume,b]
            if not aisle.open_leg(e,route) or not e.valid(resume,b):
                continue
            count,floors=junction_gain(e,a,q,resume,b)
            if count<35 or floors<10:
                return None
            e.selection_stats.update(status='SELECTED_JUNCTION_OBSERVATION')
            return route,float(count),dict(reason='clear',search_space='forward_corridor',
                length_m=d,travel_yaw=yaw,junction_watch=True,side_observation=dict(
                    turn_rad=wrap(q[2]-a[2]),predicted_extra_floor=floors,
                    predicted_targets=count,old_end=list(end)))
    return None


def side_still_useful(e,path,junction=False):
    if len(path)!=4 or not e.boundary_trusted:
        return False
    a=tuple(e.pose)
    q=(*a[:2],path[1][2])
    resume=(*a[:2],path[2][2])
    if not e.valid(a,q) or not e.valid(q,resume):
        return False
    if junction:
        count,floors=junction_gain(e,a,q,resume,path[3])
        return count>=25 and floors>=8
    n=additional_floor(e,[a,resume,path[3]],[q])[0]
    if n>=12:return True
    if abs(wrap(q[2]-a[2]))<=1.35:return False
    gaps=lateral_gaps(e,[q])[0]
    return (not e.side_looks and gaps>=30) or (e.side_looks==1 and n>=4 and gaps>=100)


def near_home_detour(e,path,*,arrival=None,elapsed=0.):
    """Screen only new exploratory translations, never the return controller."""
    left=aisle.budget_left(e)-elapsed
    if not e.boundary_trusted or left>22.:
        return False
    d=math.dist((e.pose if arrival is None else arrival)[:2],e.start[:2])
    if d>1.75:
        return False
    length,_,turn,_=aisle.path_stats(path,aisle.trail(e))
    if length<.05:
        return False
    delta=e.start[:2]-np.asarray(path[-1][:2])
    remaining=float(np.linalg.norm(delta))
    yaw=abs(wrap(math.atan2(delta[1],delta[0])-path[-1][2])) if remaining>.12 else 0.
    return remaining>d+.06 or (remaining>.3 and yaw>2. and
        (length+remaining)/.24+(turn+yaw)/.2>left)


def start_count(e,report,end_index=3):
    """Freeze outstanding online floor targets when an observation begins."""
    obj=e.camera_objective
    outstanding=np.argwhere(obj.targets[:,:,0])
    roof=obj.targets[:,:,7:10].any(axis=2)
    floor=e.camera_coverage.floor_records
    n=e.camera_coverage.required_frames
    pending={}
    for (u,v),(i,j) in zip(outstanding.tolist(),(outstanding+obj.origin).tolist()):
        if max(floor.get((i,j,-1),0),floor.get((i,j,0),0))<n:
            pending[i,j]=bool(roof[u,v])
    e._turn_count=(e._route_epoch,pending,report,e.now,end_index)


def end_count(e):
    """Count actual new confirmed cells during the turn interval only."""
    epoch,pending,report,t,end_index=e._turn_count
    if epoch==e._route_epoch and e.follower.index<end_index:
        return
    floor=e.camera_coverage.floor_records
    n=e.camera_coverage.required_frames
    gains=[roof for (i,j),roof in pending.items()
           if max(floor.get((i,j,-1),0),floor.get((i,j,0),0))>=n]
    report.update(finished=epoch==e._route_epoch,end_s=e.now,duration_s=e.now-t,
                  new_floor=len(gains),new_low_floor=sum(gains))
    e._turn_count=None


def reserve_bend(e,proposal,clear):
    """Stop before a wall at a pivot with a measured onward aisle.

    A rolling look-ahead only. The next request chooses the actual exit.
    Score the same guarded fillet the follower would need from the incoming
    line. A failed arc can still leave a valid stop-and-turn connection.
    """
    from .curve import RATE,RADIUS,guard
    path,_,info=proposal
    if (not e.boundary_trusted or e.inferred_bounds is None
            or info.get('search_space')!='forward_corridor' or len(path) not in (2,3)
            or any(k in info for k in ('survey_followup','survey_exit','earlier_bend_m'))):
        return proposal
    x,y,h=path[-1]
    axis=np.array([math.cos(h),math.sin(h)])
    dx,dy=np.array([x,y])+1.85*axis
    left,right,bottom,top=e.inferred_bounds
    if left<dx<right and bottom<dy<top:
        return proposal
    length=math.dist(path[-2][:2],(x,y))
    if length<.95:
        return proposal
    trail=aisle.trail(e)
    base=round(h/(math.pi/2))*math.pi/2
    candidates=[]
    nearby=[]
    # An oblique end of a long straight can be known before the perpendicular
    # aisle is mapped. Keep space for another observation and a later fillet.
    lead=RADIUS+2*e.map.radius
    oblique=.18<abs(wrap(h-path[0][2]))<.55
    for cut in (0.,.15,.30,.45,.60,.75,.90):
        if length-cut<.80-1.e-7:
            break
        p=(*(np.array([x,y])-cut*axis),h)
        cell=tuple(e.map.world_to_grid(p[:2]))
        if clear[cell]<e.map.radius+.14 or trail.query(p[:2])[0]<.48:
            continue
        if oblique and length-cut>=1.3:
            ahead=np.asarray(p[:2])+lead*axis
            if left<ahead[0]<right and bottom<ahead[1]<top:
                nearby.append((cut,p))
        for sign in (-1,1):
            yaw=wrap(base+sign*math.pi/2)
            turn=wrap(yaw-h)
            if abs(turn)>2.05:
                continue
            pivot=(*p[:2],yaw)
            q=(p[0]+1.8*math.cos(yaw),p[1]+1.8*math.sin(yaw),yaw)
            if (trail.query(q[:2])[0]<.65 or not aisle.open_leg(e,[pivot,q])
                    or not e.valid(p,pivot) or not e.valid(pivot,q)):
                continue
            trim=RADIUS*math.tan(abs(turn)/2)
            entry=(*(np.asarray(p[:2])-trim*axis),h)
            arc=(length-cut>trim+.4 and abs(turn)<=1.75
                 and guard(e,entry,sign*RATE,abs(turn)/RATE))
            candidates.append((int(arc),-cut,p,q))
    if not candidates and not nearby:
        return proposal
    # A single admissible sample at the edge of a passage is fragile to
    # small tracking errors. Prefer arcs bracketed by two other safe arcs.
    def rank(item):
        arc,offset,p,q=item
        neighbors=sum(a==arc and v[2]==q[2] and abs(abs(j-offset)-.15)<1.e-6
                      for a,j,_,v in candidates)
        return arc,neighbors,offset
    if nearby and not any(item[0] for item in candidates):
        cut,p=nearby[0]
        arc,negative,q=0,-cut,None
    else:
        arc,negative,p,q=max(candidates,key=rank)
    if not negative or not e.valid(path[-2],p):
        return proposal
    route=path[:-1]+[p]
    if not aisle.open_leg(e,route):
        return proposal
    # The shortened route cannot inherit predictions from the omitted tail.
    samples=path_samples(route)
    seen=[route[0]]
    if getattr(e,'_prefetch_anchor',None) is not None:
        seen+=path_samples([e._physical_pose]+e.follower.path[e.follower.index:])
    onward=path_samples([p,(*p[:2],q[2]),q]) if q else []
    views=predict(e,seen+samples+onward,stride=5)
    new=set().union(*views[len(seen):])-set().union(*views[:len(seen)])
    missing=deficits(e.camera_coverage,target_keys(e,new))
    if not missing:
        return proposal
    details=dict(cut_m=-negative,original=list(path[-1]),onward=list(q) if q else None,
                 guarded_arc=bool(arc),predicted_joint_targets=len(missing))
    leg=set().union(*views[len(seen):len(seen)+len(samples)])
    return route,float(sum(missing.get(k,0) for k in leg)),dict(reason='clear',search_space='forward_corridor',
        travel_yaw=h,length_m=length+negative,reserved_bend=details)


def gap_branch(e,proposal,clear):
    """Intersect a home-facing leg with an unvisited transverse camera sweep.

    Evaluate the extra views before passing its mouth. The straight-line
    alternative, including what is already in flight, gets first claim on
    every predicted target. Only commit to the junction. paired_view must
    re-evaluate both the next motion and its camera targets on a fresh map.
    """
    from .home_field import pivot_safe
    path,_,info=proposal
    left=aisle.budget_left(e)
    # A faster sequence of fillets can reach the only suitable junction
    # early. The inward geometry and marginal views qualify the junction.
    # Extra time must not disqualify the same safe branch.
    if (not e.boundary_trusted or left<=42.
            or info.get('search_space')!='forward_corridor' or len(path) not in (2,3)
            or any(k in info for k in ('survey_followup','survey_exit','earlier_bend_m'))):
        return None
    a,b=path[-2:]
    span=math.dist(a[:2],b[:2])
    h=b[2]
    u=np.array([math.cos(h),math.sin(h)])
    delta=e.start[:2]-a[:2]
    side=np.array([-u[1],u[0]])
    if span<.8 or abs(delta@side)>1.8 or delta@u<3.2 or delta@u-span>3.6:
        return None
    memory=aisle.trail(e)
    axis=round(h/(math.pi/2))*math.pi/2
    options=[]
    # A rolling prefetch can split a long aisle just before the opening.
    # Include the endpoint itself. Short approaches require a checked loop.
    limit=min(span,delta@u-1.55)
    lengths=list(np.arange(.75,limit-.05,.15))
    lengths.append(limit)
    for length in lengths:
        via=np.asarray(a[:2])+length*u
        cell=tuple(e.map.world_to_grid(via))
        if clear[cell]<e.map.radius+.14 or memory.query(via)[0]<.55:
            continue
        vertex=(*via,h)
        for sign in (-1,1):
            yaw=wrap(axis+sign*math.pi/2)
            turn=abs(wrap(yaw-h))
            if turn>1.90:
                continue
            for width in (1.65,2.25,2.85,3.45):
                end=via+width*np.array([math.cos(yaw),math.sin(yaw)])
                remain=math.dist(end,e.start[:2])
                eta=(length+width)/.25+(turn+abs(wrap(h-path[0][2])))/.20+4.
                if eta+12.+remain/.27>left or memory.query(end)[0]<.9:
                    continue
                cell=e.map.world_to_grid(end)
                if not e.map._valid(cell) or clear[tuple(cell)]<e.map.radius+.14:
                    continue
                route=[vertex,(*via,yaw),(*end,yaw)]
                if not aisle.open_leg(e,route):
                    continue
                ids=e.map.world_to_grid(np.linspace(via,end,12))
                if clear[tuple(ids.T)].min()<min(e.map.half_extents)+.06:
                    continue
                _,overlap,_,_=aisle.path_stats(route,memory)
                if overlap>.4:
                    continue
                options.append((eta+remain/.25+overlap*8.,route,length))
    if not options:
        return None
    straight=[path[0]]+path_samples(path)
    if getattr(e,'_prefetch_anchor',None) is not None:
        straight+=path_samples([e._physical_pose]+e.follower.path[e.follower.index:])
    groups=[path_samples(route) for _,route,_ in options]
    poses=list(dict.fromkeys(straight+[p for group in groups for p in group]))
    views=dict(zip(poses,predict(e,poses,stride=4)))
    extra=set().union(*views.values())-set().union(*(views[p] for p in straight))
    missing=deficits(e.camera_coverage,target_keys(e,extra))
    ranked=[]
    for (cost,route,length),samples in zip(options,groups):
        keys=set().union(*(views[p] for p in samples)) & missing.keys()
        floors=sum(k[2]==-1 for k in keys)
        # Nonfloor observations also matter, especially behind a side view
        # which already captured much of the floor. A surface-led branch
        # must still have a verified parallel exit (no fallback below).
        if (floors>=10 and len(keys)>=35) or len(keys)>=50:
            score=(2*floors+len(keys))/(cost+2*math.dist(route[0][:2],route[2][:2]))
            ranked.append((score,len(keys),route,length,floors))
    fallback=None
    for score,n,(via,turn,end),length,floors in sorted(ranked,reverse=True)[:16]:
        approach=path[:-1]+[via]
        preview=dict(via=list(via[:2]),end=list(end[:2]),extra_targets=n,score=score)
        if (aisle.open_leg(e,approach) and e.valid(a,via)
                and aisle.pair_clear(e,approach,preview) and pivot_safe(e,end)):
            candidate=approach,0.,dict(search_space='forward_corridor',reason='clear',
                      length_m=length,travel_yaw=h,survey_exit=preview,
                      gap_branch=dict(extra_floor=floors,straight_end=list(b),available_s=left))
            if fallback is None and floors>=10 and span>=2.1 and 1.2-1.e-7<=length<span-.25:
                fallback=candidate
            closing=branch_exit(e,via,end,clear,left-length/.25)
            if closing:
                preview['continuation']=closing
                e.selection_stats.update(status='SELECTED_CLOSED_BRANCH')
                return candidate
    if fallback:
        e.selection_stats.update(status='SELECTED_GAP_BRANCH')
    return fallback


def closed_detour(e,proposal,clear):
    """Recheck a lateral exit at the mouth even if the approach missed it.

    A short prefix alone can strand the robot. Require a checked cross-link
    and a parallel return on this map. No new suffix is committed here.
    """
    path,_,info=proposal
    if (info.get('search_space')!='forward_corridor' or not e.boundary_trusted
            or len(path)!=3 or any(k in info for k in ('survey_followup','survey_exit','earlier_bend_m'))
            or e.last_plan_info.get('survey_exit')):
        return None
    a,p,q=path
    delta=e.start[:2]-a[:2]
    distance=float(np.linalg.norm(delta))
    left=aisle.budget_left(e)
    toward=math.atan2(delta[1],delta[0])
    angle=abs(wrap(q[2]-a[2]))
    if (not 2.1<distance<4.9 or not .9<angle<1.9 or abs(wrap(toward-a[2]))>.95
            or math.dist(e.start[:2],q[:2])<distance+.45 or left<48.
            or math.dist(p[:2],a[:2])>1.e-6 or math.dist(p[:2],q[:2])<1.5):
        return None
    from .residual_views import route_gains,useful
    from .home_field import pivot_safe
    memory=aisle.trail(e)
    ranked=[]
    for turn in (0.,.09,-.09,.16,-.16):
        yaw=wrap(q[2]+turn)
        if abs(wrap(yaw-a[2]))>1.87:continue
        axis=np.array([math.cos(yaw),math.sin(yaw)])
        for width in (1.65,2.25,2.85,3.45):
            end=(*(np.asarray(a[:2])+width*axis),yaw)
            eta=8.+(2*width+.85+distance)/.25+(angle+1.5*math.pi)/.20
            cell=e.map.world_to_grid(end[:2])
            if (eta>left or not e.map._valid(cell) or clear[tuple(cell)]<e.map.radius+.14
                    or memory.query(end[:2])[0]<.9):
                continue
            leg=[a,(*a[:2],yaw),end]
            if not aisle.open_leg(e,leg) or aisle.path_stats(leg,memory)[1]>.4:
                continue
            ranked.append((leg,eta))
    if not ranked:return None
    choices=[]
    for (leg,eta),hits in zip(ranked,route_gains(e,a,[leg for leg,_ in ranked])):
        n,floor,low,weak=hits
        if useful(hits):
            choices.append(((n+2*floor+3*low+weak)/eta,leg,eta,hits))
    for score,leg,eta,hits in sorted(choices,reverse=True)[:8]:
        end=leg[-1]
        if not all(e.valid(u,v) for u,v in zip(leg,leg[1:])) or not pivot_safe(e,end):
            continue
        preview=branch_exit(e,a,end,clear,left)
        if not preview:continue
        n,floor,low,weak=hits
        e.selection_stats.update(status='SELECTED_PARALLEL_EXIT')
        return leg,float(n),dict(reason='clear',search_space='forward_corridor',
            travel_yaw=end[2],length_m=math.dist(a[:2],end[:2]),survey_exit=preview,
            mouth=dict(score=score,extra_targets=n,floor=floor,low=low,
                       one_frame_short=weak,estimated_s=eta,original=list(q)))
    return None


def branch_exit(e,via,end,clear,left):
    """Verify a parallel way out now. Treat all future pivots as previews."""
    axis=np.array([math.cos(end[2]),math.sin(end[2])])
    lateral=np.array([-axis[1],axis[0]])
    width=math.dist(via[:2],end[:2])
    preferred=1 if lateral@(e.start[:2]-end[:2])>0 else -1
    for side in (preferred,-preferred):
        for shift in (.66,.74,.61,.85):
            if shift<2*e.map.half_extents[1] or 6.+(2*width+shift)/.25+1.5*math.pi/.2>left:
                continue
            delta=side*shift*lateral
            for forward in (0.,.14,-.14):
                mid=np.asarray(end[:2])+delta+forward*axis
                out=np.asarray(via[:2])+delta
                ids=e.map.world_to_grid(np.array([mid,out]))
                if not e.map._valid(ids).all() or clear[tuple(ids.T)].min()<e.map.radius+.12:
                    continue
                yaw=math.atan2(mid[1]-end[1],mid[0]-end[0])
                corner=(*mid,yaw)
                first=dict(via=list(end[:2]),end=mid.tolist(),cross_link=True)
                last=dict(via=mid.tolist(),end=out.tolist(),branch_return=True)
                if aisle.pair_clear(e,[end],first) and aisle.pair_clear(e,[corner],last):
                    first['continuation']=last
                    return first
    return None


def home_lane(e,clear):
    """Look through the next bend for a fresh aisle in the direction of home."""
    from .curve import guard,RADIUS,RATE
    left=aisle.budget_left(e)
    if (not e.boundary_trusted or not 60.<left<155.
            or e.last_plan_info.get('survey_exit')):
        return None
    start=tuple(e.pose)
    axis=round(start[2]/(math.pi/2))*math.pi/2
    u=np.array([math.cos(axis),math.sin(axis)])
    side=np.array([-u[1],u[0]])
    delta=e.start[:2]-e.pose[:2]
    ahead=delta@u
    if not 1.<ahead<4.65 or abs(delta@side)<4.6:
        return None
    sign=math.copysign(1,delta@side)
    memory=aisle.trail(e)
    options=[]
    for offset in (.0,.25,.5,.7,-.2,-.4):
        if ahead+offset<1.25:
            continue
        for drift in (.0,.22,-.22,.44,-.44,.65,-.65):
            xy=e.pose[:2]+(ahead+offset)*u+drift*side
            heading=math.atan2(xy[1]-start[1],xy[0]-start[0])
            steer=abs(wrap(heading-start[2]))
            if steer>.68:
                continue
            for shift in (0.,.09,-.09):
                yaw=wrap(axis+sign*math.pi/2+shift)
                turn=abs(wrap(yaw-heading))
                if turn>1.92:
                    continue
                v=np.array([math.cos(yaw),math.sin(yaw)])
                end=xy+min(3.4,abs(delta@side)-1.8)*v
                ids=e.map.world_to_grid(np.array([xy,end]))
                if not e.map._valid(ids).all() or clear[tuple(ids.T)].min()<e.map.radius+.12:
                    continue
                p=(*xy,heading)
                leg=[start]+([(*start[:2],heading)] if steer>1.e-8 else [])+[p]
                path=leg+[(*xy,yaw),(*end,yaw)]
                if not aisle.open_leg(e,path):
                    continue
                d,repeat,angle,counter=aisle.path_stats(path,memory)
                if repeat>.5 or d/.26+angle/.2+8.>left:
                    continue
                cost=d+math.dist(end,e.start[:2])+1.5*steer+.6*turn+counter+2*repeat
                options.append((cost,leg,path[-2:]))
    feasible=[]
    tested={}
    for cost,leg,(pivot,end) in sorted(options,key=lambda row:row[0]):
        if len(tested)>48 or len(feasible)>=8:
            break
        path=leg+[pivot,end]
        for a,b in zip(path,path[1:]):
            if (a,b) not in tested:
                tested[a,b]=e.valid(a,b)
            if not tested[a,b]:
                break
        else:
            p=leg[-1]
            preview=dict(via=list(p[:2]),end=list(end[:2]))
            if not aisle.pair_clear(e,leg,preview):
                continue
            angle=wrap(end[2]-p[2])
            trim=RADIUS*math.tan(abs(angle)/2)
            entry=(p[0]-trim*math.cos(p[2]),p[1]-trim*math.sin(p[2]),p[2])
            arc=abs(angle)<1.75 and guard(e,entry,sign*RATE,abs(angle)/RATE)
            feasible.append((cost,leg,preview,arc,path_samples(leg),path_samples(path[-3:])))
    if not feasible:
        return None
    pending=[start]
    if getattr(e,'_prefetch_anchor',None) is not None:
        pending+=path_samples([e._physical_pose]+e.follower.path[e.follower.index:])
    poses=list(dict.fromkeys(pending+[p for row in feasible for p in row[-2]+row[-1]]))
    views=dict(zip(poses,predict(e,poses,stride=4)))
    seen=set().union(*(views[p] for p in pending))
    missing=deficits(e.camera_coverage,target_keys(e,set().union(*views.values())-seen))
    choices=[]
    for cost,leg,preview,arc,first,last in feasible:
        hits=set().union(*(views[p] for p in first)) & missing.keys()
        extra=(set().union(*(views[p] for p in last)) & missing.keys())-hits
        if len(extra)<25:
            continue
        score=(1.+.22*arc+min(300,len(hits|extra))/1000.)/cost
        preview.update(score=score,extra_targets=len(extra))
        choices.append((score,leg,len(hits),preview,arc))
    if not choices:
        return None
    _,leg,n,preview,arc=max(choices,key=lambda item:item[0])
    e.selection_stats.update(status='SELECTED_HOME_LANE')
    return leg,float(n),dict(search_space='forward_corridor',reason='clear',
        home_lane=True,guarded_preview=bool(arc),length_m=math.dist(leg[0][:2],leg[-1][:2]),
        travel_yaw=leg[-1][2],survey_exit=preview,predicted_targets=n)

def extend_frontier(e,proposal,clear):
    """Consider continuing a wall-parallel leg before cutting across the room.

    Early in expansion, a high-scoring cross aisle can leave an entire side
    for a second trip. Check for a fresh straight with a measured turning
    area, a slow braking tail and additional first-hit targets. A wall only
    guides sampling; it provides no free space or visual coverage.
    """
    from .home_field import pivot_safe
    from .residual_views import route_gains
    path,_,info=proposal
    if (not e.boundary_trusted or e.inferred_bounds is None
            or info.get('search_space')!='forward_corridor' or len(path)!=3
            or any(info.get(k) for k in ('survey_followup','survey_exit','portal','earlier_bend_m'))
            or e.now-e.began>.5*e.cfg['exploration_time_limit_s']
            or e.last_plan_info.get('search_space')!='forward_corridor'):
        return None
    a=tuple(e.pose)
    h=a[2]
    if (abs(wrap(h-round(h/(math.pi/2))*math.pi/2))>.13
            or not .95<abs(wrap(path[-1][2]-h))<2.05):
        return None
    u=np.array([math.cos(h),math.sin(h)])
    side=np.array([-u[1],u[0]])
    start=np.asarray(a[:2])
    away=start-e.start[:2]
    # Require observed travel along this side, not an initial turn out
    # of the launch aisle or a homeward approach.
    if away@u<1.8 or abs(away@side)<2.5:
        return None
    x0,x1,y0,y1=e.inferred_bounds
    corners=np.array([(x0,y0),(x0,y1),(x1,y0),(x1,y1)])-start
    edge=min(max(corners@side),max(-corners@side))
    if edge>2.5 or max(corners@u)<2.6:
        return None
    memory=aisle.trail(e)
    options=[]
    for d in (3.3,3.,2.7,2.4,2.1,1.8,1.5,1.2,.9):
        q=(*(start+d*u),h)
        cell=e.map.world_to_grid(q[:2])
        if not e.map._valid(cell) or clear[tuple(cell)]<e.map.radius+.14:
            continue
        stop=(*(start+(d+.15*e.follower.horizon)*u),h)
        if (not aisle.open_leg(e,[a,q,stop]) or memory.query(q[:2])[0]<.8
                or aisle.path_stats([a,q],memory)[1]>.15):
            continue
        options.append([a,q])
    if not options:
        return None
    for leg,hits in zip(options,route_gains(e,a,options)):
        n,floor,low,weak=hits
        if n<20 or (floor<5 and n<60):
            continue
        q=leg[-1]
        stop=(*(np.asarray(q[:2])+.15*e.follower.horizon*u),h)
        if not e.valid(a,q) or not e.valid(q,stop) or not pivot_safe(e,q):
            continue
        e.selection_stats.update(status='SELECTED_WALL_EXTENSION')
        return leg,float(n),dict(search_space='forward_corridor',reason='clear',travel_yaw=h,
            length_m=math.dist(a[:2],q[:2]),wall_extension=dict(deferred=list(path[-1]),
            predicted_targets=n,floor=floor,low=low,one_frame_short=weak))
    return None


def shallow_entry(e,proposal):
    """Avoid committing to a steep, unprotected diagonal at an outer corner."""
    from .home_field import pivot_safe
    from .residual_views import route_gains
    path,_,info=proposal
    if (not e.boundary_trusted or e.inferred_bounds is None or e.now-e.began>110.
            or info.get('search_space')!='forward_corridor' or len(path) not in (2,3)
            or any(info.get(k) for k in ('portal','survey_exit','survey_followup','earlier_bend_m'))):
        return None
    a=tuple(e.pose)
    axis=round(a[2]/(math.pi/2))*math.pi/2
    turn=wrap(path[-1][2]-axis)
    if not .31<abs(turn)<.72 or abs(wrap(a[2]-axis))>.45:
        return None
    # The boundary defines the direction of approach only. Reserve enough
    # longitudinal space for another observation and the calibrated corner.
    from .curve import RADIUS
    x0,x1,y0,y1=e.inferred_bounds
    u=np.array([math.cos(axis),math.sin(axis)])
    room=max((np.array([x,y])-a[:2])@u for x in (x0,x1) for y in (y0,y1))
    reserve=RADIUS+2*e.map.radius
    if not reserve+1.15<room<reserve+3.:
        return None
    options=[]
    for offset in (.23,.18,.28,.12):
        h=wrap(axis+math.copysign(offset,turn))
        d=(room-reserve)/math.cos(offset)
        p=(*a[:2],h)
        b=(a[0]+d*math.cos(h),a[1]+d*math.sin(h),h)
        tail=.15*e.follower.horizon
        q=(b[0]+tail*math.cos(h),b[1]+tail*math.sin(h),h)
        if (aisle.open_leg(e,[p,b,q]) and bypass_reserve(e,p,q)
                and e.valid(a,p) and e.valid(p,b) and e.valid(b,q) and pivot_safe(e,b)):
            options.append([a,p,b])
    if not options:
        return None
    for leg,(n,floor,low,weak) in zip(options,route_gains(e,a,options)):
        if not n:
            continue
        e.selection_stats.update(status='SELECTED_SHALLOW_ENTRY')
        return leg,float(n),dict(search_space='forward_corridor',reason='clear',travel_yaw=leg[-1][2],
            length_m=math.dist(a[:2],leg[-1][:2]),shallow_entry=dict(
                old_end=list(path[-1]),predicted_targets=n,floor=floor,low=low,one_frame_short=weak))
    return None
