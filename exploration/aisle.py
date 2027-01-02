"""Route preferences for continuous forward exploration. Never used for home."""
import math
import numpy as np
from scipy.spatial import cKDTree
from .search import wrap


def enabled(e):
    return e.cfg.get('camera_route') in ('lanes','flow','glide','adaptive')


def trail(e):
    points=[p[1:3] for p in e.history]
    if getattr(e,'_prefetch_anchor',None) is not None:
        pending=[e._physical_pose]+e.follower.path[e.follower.index:]
        for a,b in zip(pending,pending[1:]):
            points.extend(np.linspace(a[:2],b[:2],2+math.ceil(math.dist(a[:2],b[:2])/.1)))
    return cKDTree(points or [e.pose[:2]])


def path_stats(path, memory):
    """Measure reversals and overlap beyond the inevitable approach footprint."""
    turns=[];length=0.;repeat=0.
    for a,b in zip(path,path[1:]):
        angle=wrap(b[2]-a[2])
        if abs(angle)>.02:
            turns.append(angle)
        d=math.dist(a[:2],b[:2])
        if d<=1.e-7:
            continue
        n=math.ceil(d/.1)
        points=np.linspace(a[:2],b[:2],n+1)[1:]
        overlap=(memory.query(points)[0]<.48)&(length+np.arange(1,n+1)*d/n>.55)
        repeat+=float(overlap.sum())*d/n
        length+=d
    counter=sum(min(abs(a),abs(b)) for a,b in zip(turns,turns[1:]) if a*b<0)
    return length,repeat,sum(map(abs,turns)),counter


def budget_left(e):
    limit=min(e.cfg['max_duration_s'],e.cfg.get('exploration_time_limit_s',math.inf))
    left=limit-(e.now-e.began)
    if getattr(e,'_prefetch_anchor',None) is not None:
        rest=[e._physical_pose]+e.follower.path[e.follower.index:]
        left-=sum(math.dist(a[:2],b[:2])/.30+abs(wrap(b[2]-a[2]))/.2 for a,b in zip(rest,rest[1:]))
    return left


def inspection_cost(e,path,memory):
    """Defer expensive detours. Revisit is allowed for genuine residual views."""
    d,repeat,yaw,counter=path_stats(path,memory)
    if d<.80 or (d<1.3 and counter>.55) or counter>1.35:
        return None
    cost=3.+d/.24+yaw/e.cfg['yaw_speed_rps']
    if cost>budget_left(e) or (repeat>1. and cost+repeat/.2+8.>budget_left(e)):
        return None
    return 1.+repeat*1.6+counter*1.8


def open_leg(e,path):
    """No partial low-roof approaches through ordinary fallback connectors."""
    for a,b in zip(path,path[1:]):
        d=math.dist(a[:2],b[:2])
        if d<1.e-7:
            continue
        ids=e.map.world_to_grid(np.linspace(a[:2],b[:2],2+math.ceil(2*d/e.map.resolution)))
        if not e.map._valid(ids).all() or e.grid['overhead'][tuple(ids.T)].any():
            return False
    return True


def finishing_view(e):
    """Use a short residual budget for real observations facing the home side.

    No turn alone, arrival, budget estimate, or ray prediction ends a mission.
    A separate return planner still has to find a route when requested.
    """
    from .mission_progress import corridor_retrace
    from .visual_route import predict,path_samples,target_keys,deficits
    left=budget_left(e)
    if not e.boundary_trusted or not 2.5<left<=28.:
        return None
    start=tuple(e.pose)
    delta=np.subtract(e.start[:2],start[:2])
    distance=float(np.linalg.norm(delta))
    if distance<.6:
        return None
    direct=math.atan2(delta[1],delta[0])
    turn=wrap(direct-start[2])
    info=dict(search_space='homeward_camera_view')
    options=[]
    for yaw in dict.fromkeys((direct,start[2],wrap(direct+.38),wrap(direct-.38),
                              wrap(start[2]+np.clip(turn,-.8,.8)))):
        angle=abs(wrap(yaw-start[2]))
        if abs(wrap(yaw-direct))>abs(turn)+.01 or angle>abs(turn)+.03:
            continue
        pivot=(*start[:2],yaw)
        path=[start,pivot] if angle>1.e-8 else [start]
        for d in (min(2.6,distance-.35),1.65,1.,.65,0.):
            if d<0 or (d==0. and angle<.40) or (d>0 and d>distance-.3):
                continue
            estimate=1.4+angle/e.cfg['yaw_speed_rps']+d/.23
            if estimate>left:
                continue
            q=(pivot[0]+d*math.cos(yaw),pivot[1]+d*math.sin(yaw),yaw)
            saved=distance-math.dist(q[:2],e.start[:2])
            if d and saved<.65*d:
                continue
            route=path+[q] if d else path
            if not open_leg(e,route):
                continue
            # Rank only survey legs that could survive the live handoff.
            # Otherwise the best-scoring U-turn can starve every alternative.
            # The independent return controller need not follow this preference.
            if e.cfg.get('penalize_retrace') and corridor_retrace(e,route,info):
                stats=e.selection_stats
                stats['finishing_retraces']=stats.get('finishing_retraces',0)+1
                continue
            options.append((route,estimate,saved))
    if not options:
        return None
    samples=[path_samples(p) for p,_,_ in options]
    poses=list(dict.fromkeys([start]+[v for group in samples for v in group]))
    views=dict(zip(poses,predict(e,poses,stride=3)))
    keys=set().union(*views.values())-views[start]
    missing=deficits(e.camera_coverage,target_keys(e,keys))
    choices=[]
    for (path,estimate,saved),group in zip(options,samples):
        keys=set().union(*(views[p] for p in group)) & missing.keys()
        if not keys:
            continue
        score=(len(keys)+sum(k[2]==-1 for k in keys))*(1.+.45*saved)/(4.+estimate)
        choices.append((score,path,len(keys),estimate))
    for score,path,count,estimate in sorted(choices,key=lambda v:-v[0]):
        if all(e.valid(a,b) for a,b in zip(path,path[1:])):
            if e.cfg.get('camera_route') in ('glide','adaptive'):
                from .glide import finish_exit
                if not finish_exit(e,path):
                    continue
            info.update(predicted_targets=count,estimated_s=estimate,remaining_s=left,score=score)
            e.selection_stats.update(status='SELECTED_HOMEWARD_VIEW')
            return path,float(count),info
    return None


def home_hits(e):
    """Active measured obstacles at foot/leg height near the home centre."""
    m=e.map
    k=m.world_to_grid([*e.start[:2],m.ground_z+.06])
    radius=math.ceil(.32/m.resolution)
    lo=np.maximum(k[:2]-radius,0)
    hi=np.minimum(k[:2]+radius+1,m.shape[:2])
    top=m.world_to_grid([*e.start[:2],m.ground_z+.15])[2]
    ids=np.argwhere(m.hits[lo[0]:hi[0],lo[1]:hi[1],k[2]:top+1])
    if not len(ids):
        return np.empty((0,3),int)
    ids+=np.r_[lo,k[2]]
    return ids[np.linalg.norm(m.grid_to_world(ids)[:,:2]-e.start[:2],axis=1)<.32]


def inspect_home(e):
    """Get another lidar baseline on the way in, without entering the hit.

    A conflict earns no camera votes. Only the standard mapper may change
    occupancy from new measurements, with its normal counterevidence policy.
    """
    if not e.boundary_trusted or e.now-e.last_home_inspection<20.:
        return None
    distance=math.dist(e.pose[:2],e.start[:2])
    window=108. if e.cfg.get('camera_route')=='glide' else 85.
    if not 1.6<distance<5.0 or not 7.<budget_left(e)<window:
        return None
    if e.cfg.get('local_navigation') and e.cfg.get('camera_route')=='adaptive':
        from .home_observation import survey
        return survey(e)
    hits=home_hits(e)
    if not len(hits):
        return None
    from .gap_views import clear_ray
    from .visual_route import predict,target_keys,deficits
    target=e.map.grid_to_world(hits[0])
    base=tuple(e.pose)
    direct=math.atan2(target[1]-base[1],target[0]-base[0])
    choices=[]
    for shift in (0.,.12,-.12,.23,-.23):
        yaw=wrap(direct+shift)
        angle=abs(wrap(yaw-base[2]))
        if angle>1.75:
            continue
        pivot=(*base[:2],yaw)
        for stand in (1.25,1.55,1.85,2.25):
            length=math.dist(target[:2],base[:2])-stand
            if length<.55 or 2.+angle/.2+length/.23>budget_left(e):
                continue
            axis=np.array([math.cos(yaw),math.sin(yaw)])
            xy=e.pose[:2]+length*axis
            path=([base,pivot] if angle>1.e-8 else [base])+[(*xy,yaw)]
            if not open_leg(e,path):
                continue
            origin=np.r_[xy+axis*e.lidar_mount[0,3],e.base_height+e.lidar_mount[2,3]]
            delta=target-origin
            # Occlusion to just short of the blocked region. Ranking only.
            if not clear_ray(e.map,origin,target-.08*delta/np.linalg.norm(delta)):
                continue
            choices.append((path,angle,length))
    if not choices:
        return None
    views=predict(e,[p[-1] for p,_,_ in choices],stride=3)
    missing=deficits(e.camera_coverage,target_keys(e,set().union(*views)))
    ranked=[]
    for (path,angle,length),keys in zip(choices,views):
        gain=len(keys & missing.keys())
        score=(1.+min(gain,80)/100.)*length/(2.+angle/.2+length/.23)
        ranked.append((score,path,gain))
    for _,path,gain in sorted(ranked,key=lambda q:-q[0]):
        if all(e.valid(a,b) for a,b in zip(path,path[1:])):
            e.selection_stats.update(status='SELECTED_HOME_INSPECTION')
            return path,float(gain),dict(search_space='home_inspection',voxel=hits[0].tolist(),
                                         predicted_targets=gain,reason='reobserve_approach')
    return None


def fresh_exit(e,pose):
    """Only consider a perpendicular inspection with a real onward option."""
    direction=np.array([math.cos(pose[2]),math.sin(pose[2])])
    xy=np.asarray(pose[:2])+1.25*direction
    target=(*xy,pose[2])
    return (trail(e).query(xy)[0]>.65 and open_leg(e,[pose,target])
            and e.valid(pose,target))


def pair_clear(e,path,preview):
    """Verify the planned exit and the full slow stop beyond both ends."""
    def can_stop(a):
        stop=.15*e.follower.horizon
        b=(a[0]+stop*math.cos(a[2]),a[1]+stop*math.sin(a[2]),a[2])
        return open_leg(e,[a,b]) and e.valid(a,b)
    a=path[-1]
    x,y=preview['end']
    turn=(*a[:2],math.atan2(y-a[1],x-a[0]))
    b=(x,y,turn[2])
    return (can_stop(a) and can_stop(b) and open_leg(e,[turn,b])
            and e.valid(a,turn) and e.valid(turn,b))


def paired_view(e,clear):
    """Plan two forward views jointly when late surveys point away from home.

    Only the first leg is committed. The other must still have marginal
    camera gain and pass the current map on the next request. A portal,
    stale map, or lost continuation never grants movement on the old plan.
    """
    from .visual_route import path_samples,predict,target_keys,deficits
    if not e.boundary_trusted or e.cfg.get('camera_route') not in ('flow','glide'):
        return None
    start=tuple(e.pose)
    left=budget_left(e)
    memory=trail(e)
    def assess(paths):
        groups=[path_samples(path) for path in paths]
        pending=[]
        if getattr(e,'_prefetch_anchor',None) is not None:
            pending=path_samples([e._physical_pose]+e.follower.path[e.follower.index:])
        poses=list(dict.fromkeys([start]+pending+[p for group in groups for p in group]))
        views=dict(zip(poses,predict(e,poses,stride=3)))
        missing=deficits(e.camera_coverage,target_keys(e,set().union(*views.values())))
        seen=set().union(views[start],*(views[p] for p in pending))
        return [(set().union(*(views[p] for p in group)) & missing.keys())-seen for group in groups]

    def propose(path,keys,**extra):
        e.selection_stats.update(status='SELECTED_PAIRED_VIEW')
        return path,float(len(keys)),dict(search_space='forward_corridor',reason='clear',
                    travel_yaw=path[-1][2],length_m=math.dist(path[0][:2],path[-1][:2]),
                    predicted_targets=len(keys),**extra)

    def safe(path):
        return open_leg(e,path) and all(e.valid(a,b) for a,b in zip(path,path[1:]))

    preview=e.last_plan_info.get('survey_exit')
    if preview and math.dist(start[:2],preview['via'])<.22:
        end=preview['end']
        yaw=math.atan2(end[1]-start[1],end[0]-start[0])
        path=[start,(*start[:2],yaw),(*end,yaw)]
        d,_,angle,_=path_stats(path,memory)
        link=preview.get('cross_link')
        next_leg=preview.get('continuation')
        if (d>(.45 if link else 1.4) and angle<1.95 and d/.26+angle/.20+2.<left and safe(path)
                and (not next_leg or pair_clear(e,path,next_leg))):
            keys=assess([path])[0]
            if len(keys)>=12:
                extra={'survey_exit':next_leg} if next_leg else {}
                if link or preview.get('branch_return'):
                    extra['branch_leg']='link' if link else 'return'
                return propose(path,keys,survey_followup=True,**extra)
        return None

    home=e.start[:2]
    distance=math.dist(start[:2],home)
    if not 26.<left<98. or distance<3.5:
        return None
    toward=math.atan2(home[1]-start[1],home[0]-start[0])
    if abs(wrap(toward-start[2]))<1.90:
        return None
    # Unknown and unsupported cells cannot create an attractive shortcut.
    # The centreline mask only prunes. Full sweeps decide permission.
    m=e.map
    axis=round(start[2]/(math.pi/2))*math.pi/2
    along=np.array([math.cos(axis),math.sin(axis)])
    side=np.array([-along[1],along[0]])
    delta=home-e.pose[:2]
    options=[]
    # Sample intermediate longitudinal offsets too. This changes the two
    # pivot positions, never the swept width, clearance or stopping distance.
    glide=e.cfg.get('camera_route')=='glide'
    widths=(.61,.66,.73,.85) if glide else (.62,.85)
    shifts=(0.,.14,.21,.35,.70,-.25) if glide else (0.,.35,.70,-.25)
    for sign in (-1,1):
        lateral=sign*side
        for width in (*widths,1.1,1.65,2.3,3.2,4.2,5.2,6.2,abs(delta@side)):
            if width<2*m.half_extents[1]:
                continue
            for shift in shifts:
                via=e.pose[:2]+width*lateral+shift*along
                a=math.atan2(via[1]-start[1],via[0]-start[0])
                first=sign*wrap(a-start[2])
                if not .45<first<1.88:
                    continue
                for offset in (0.,.065,-.065,.11,-.11,.20,-.20):
                    b=wrap(axis+math.pi+offset)
                    second=sign*wrap(b-a)
                    if not .50<second<1.93:
                        continue
                    u=np.array([math.cos(b),math.sin(b)])
                    # Near a transverse aisle, include its far-side exit.
                    # On a direct approach, stop short of the home footprint.
                    lateral_gap=abs((home-via)@np.array([-u[1],u[0]]))
                    span=(home-via)@u+(.32 if lateral_gap>1.6 else -1.15)
                    if span<1.55:
                        continue
                    end=via+span*u
                    rem=math.dist(end,home)
                    if rem>min(.72*distance,3.8):
                        continue
                    cells=m.world_to_grid(np.array([via,end]))
                    if not m._valid(cells).all() or min(clear[tuple(cells.T)])<m.radius+.12:
                        continue
                    path=[start,(*start[:2],a),(*via,a),(*via,b),(*end,b)]
                    if not open_leg(e,path):
                        continue
                    d,repeat,turn,_=path_stats(path,memory)
                    eta=4.+d/.26+turn/.20
                    if eta>left or d+rem>distance*1.95 or repeat>.65*d:
                        continue
                    cost=d+rem+2.5*repeat+1.2*turn
                    options.append((cost,path,repeat,eta))
    if not options:
        return None
    # Bounded batch; cache common initial edges. Reward the second view
    # only for targets the first could not see.
    batch=sorted(options,key=lambda item:item[0])[:20]
    gains=assess([leg for _,p,_,_ in batch for leg in (p[:3],p[2:])])
    ranked=[]
    for (cost,path,repeat,eta),g1,g2 in zip(batch,gains[::2],gains[1::2]):
        g2-=g1
        if min(len(g1),len(g2))<12:
            continue
        keys=g1|g2
        reward=sum(3 if k[2]==-1 else 1 for k in keys)
        score=(1.+min(reward,600)/600.)/cost
        ranked.append((score,path,g1,len(g2),repeat,eta))
    checks={}
    for score,p,gain,n,repeat,eta in sorted(ranked,key=lambda item:-item[0]):
        for a,b in zip(p,p[1:]):
            if (a,b) not in checks:
                if len(checks)>=24:
                    return None
                checks[a,b]=e.valid(a,b)
            if not checks[a,b]:
                break
        else:
            preview=dict(via=list(p[2][:2]),end=list(p[-1][:2]),extra_targets=n,
                         repeat_m=repeat,estimated_s=eta,score=score)
            if pair_clear(e,p[:3],preview):
                return propose(p[:3],gain,survey_exit=preview)
    return None


def earlier_bend(e,clear):
    """On a worker snapshot only, look for an exit BEFORE a blind corner."""
    from .sweep import choose_sweep
    f=e.follower
    if (getattr(e,'_prefetch_anchor',None) is None or f.reason!='tracking'
            or f.index<1 or f.index!=len(f.path)-1
            or e.last_plan_info.get('search_space')!='forward_corridor'
            or e.last_plan_info.get('survey_exit') or e.last_plan_info.get('survey_followup')):
        return None
    anchor=e.pose.copy()
    axis=np.array([math.cos(anchor[2]),math.sin(anchor[2])])
    distance=(anchor[:2]-e._physical_pose[:2])@axis
    length=math.dist(f.path[-2][:2],anchor[:2])
    for cut in (.50,.65,.35,.85):
        if cut+.30>distance or cut+.60>length:
            continue
        point=(*(anchor[:2]-cut*axis),anchor[2])
        if not e.valid(point,point):
            continue
        # Copy the mutable parts; do not change the submitted route, pose
        # or the real-body exemption when evaluating the proposed exit.
        from copy import copy
        trial=copy(e)
        trial.pose=np.asarray(point)
        trial._prefetch_anchor=trial.pose.copy()
        trial.follower=copy(f)
        trial.follower.path=f.path[:-1]+[point]
        trial.selection_stats={}
        proposal=choose_sweep(trial,clear) or choose_sweep(trial,clear,refine=True)
        if not proposal:
            continue
        path,gain,info=proposal
        if (len(path)!=3 or not info.get('visual_route') or info['length_m']<1.25
                or not .6<abs(wrap(path[-1][2]-anchor[2]))<2.1 or not open_leg(e,path)):
            continue
        info.update(earlier_bend_m=cut,original_vertex=anchor.tolist())
        e.selection_stats.update(status='SELECTED_EARLIER_BEND')
        e.pose=e._prefetch_anchor=trial.pose
        return path,gain,info
    return None


def approaching_wall(e):
    """A short horizon to the sensed boundary calls for earlier look-ahead."""
    f=e.follower
    if (e.cfg.get('camera_route') not in ('glide','adaptive') or e.goal is None
            or not e.boundary_trusted or e.inferred_bounds is None
            or e.last_plan_info.get('search_space')!='forward_corridor'
            or e.last_plan_info.get('survey_exit') or e.last_plan_info.get('survey_followup')
            or f.index<1 or f.index!=len(f.path)-1 or f.reason!='tracking'):
        return False
    x,y,yaw=e.goal
    left,right,bottom,top=e.inferred_bounds
    return not (left<x+1.85*math.cos(yaw)<right and bottom<y+1.85*math.sin(yaw)<top)


def keep_approach(e,projected,axis):
    """Prefer the checked approach to an early cut into a side aisle.

    If still expanding far from the forward wall, keep sensing until the
    current waypoint. Only test the original line and its slow braking tail.
    This veto never extends the actual route or approves a new command.
    """
    if (e.cfg.get('camera_route')!='glide' or not e.boundary_trusted
            or e.inferred_bounds is None or e.now-e.began>.5*e.cfg.get('exploration_time_limit_s',0.)):
        return False
    x0,x1,y0,y1=e.inferred_bounds
    a=tuple(e.goal)
    ahead=e.goal[:2]+(1.5+2*e.map.radius)*axis
    if not (x0<ahead[0]<x1 and y0<ahead[1]<y1):
        return False
    stop=(*(e.goal[:2]+.15*e.follower.horizon*axis),a[2])
    return (open_leg(e,[projected,a,stop]) and e.valid(projected,a) and e.valid(a,stop))


def adopt_bend(e,result):
    """Trim a live forward leg in place, never drive back to an old cut."""
    f=e.follower
    info=result['info']
    path=result['path']
    if (e.cfg.get('camera_route') not in ('flow','glide') or e.goal is None or len(path)!=3
            or e.last_plan_info.get('search_space')!='forward_corridor'
            or f.reason!='tracking' or f.index!=len(f.path)-1 or f.index<1
            or result.get('epoch')!=e._route_epoch or e.corners.active is not None
            or not np.allclose(info['original_vertex'],e.goal,atol=1.e-7,rtol=0)):
        return False
    point=path[0]
    axis=np.array([math.cos(e.goal[2]),math.sin(e.goal[2])])
    planned=(*(e.goal[:2]-info['earlier_bend_m']*axis),e.goal[2])
    delta=point[:2]-e.pose[:2]
    # Validate only the remaining portion of the original line. A later
    # return behind the robot cannot invalidate already executed motion.
    # The follower also checks the actual pose and stop horizon each scan.
    projected=(*(np.asarray(point[:2])-(delta@axis)*axis),point[2])
    reserve=.85 if e.last_command[0]>.25 else .45 if e.last_command[0]>.15 else .25
    check=result['bend_check']=dict(cut_m=info['earlier_bend_m'],remaining_m=float(delta@axis),
                                    reserve_m=reserve,speed_mps=float(e.last_command[0]))
    if not np.allclose(point,planned,atol=1.e-7,rtol=0):
        check['reason']='wrong_vertex'
    elif delta@axis<reserve:
        check['reason']='braking_reserve'
    elif abs(wrap(e.pose[2]-point[2]))>.15 or abs(delta@np.array([-axis[1],axis[0]]))>.12:
        check['reason']='tracking'
    elif not e.valid(projected,point) or not open_leg(e,[projected]+path) or not all(
            e.valid(a,b) for a,b in zip(path,path[1:])):
        check['reason']='live_sweep'
    else:
        check['reason']='clear'
    if check['reason']!='clear':
        return False
    # A verified inter-row pass is the intended exit, even when there is
    # room to continue along the wall. All live checks above still apply.
    if not (e.cfg.get('row_sweeps') and info.get('row_pass',{}).get('stage')=='middle') and keep_approach(e,projected,axis):
        check['reason']='keep_approach'
        e.corners.event(e,'keep_approach',original=list(e.goal),proposed=list(point))
        return False
    f.path[-1]=tuple(point)
    e.goal=np.asarray(point)
    e.corners.event(e,'trim',cut_m=info['earlier_bend_m'],vertex=list(point))
    return True
