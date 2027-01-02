"""Map-only predictions for rolling camera sweeps. No observation admission.

A ray stops at the first unknown, occupied voxel, map boundary or ground.
Even the blind range [0,min_range) participates in occlusion. The prediction
uses level-base poses and sparse calibrated beams, never a visibility proof.
"""
import math
import numpy as np

from .search import wrap
from . import aisle


def trace(m, origins, directions, near, far):
    """Return (beam, XYZ, is_ground) for unit beams. Traverse open intervals.

    Split at all axis grid planes, ignoring zero-length intersections. The
    midpoint of the first occupied interval is the predicted surface sample.
    Ground is separate: terminate at the level plane only with repeat support.
    """
    starts=np.broadcast_to(origins,directions.shape)
    beams=[];points=[];floors=[]
    for start in range(0,len(directions),1024):
        o=starts[start:start+1024]
        d=directions[start:start+1024]
        ground=np.full(len(o),np.inf)
        np.divide(m.ground_z-o[:,2],d[:,2],out=ground,where=d[:,2]<0.)
        end=np.maximum(0.,np.minimum(ground,far))
        a=(o-m.origin)/m.resolution
        edges=[np.zeros((len(o),1)),end[:,None]]
        for k in range(3):
            v=d[:,k]/m.resolution
            span=math.ceil(np.max(abs(v)*end))
            if not span:
                continue
            x=a[:,k]
            offset=np.where(v>0,np.floor(x)+1-x,x-np.ceil(x)+1)
            t=(offset[:,None]+np.arange(span))/np.where(v==0,np.inf,abs(v))[:,None]
            edges.append(np.minimum(t,end[:,None]))
        t=np.sort(np.hstack(edges),axis=1)
        mid=(t[:,1:]+t[:,:-1])*.5
        ids=[];inside=np.ones(mid.shape,bool)
        for k in range(3):
            cell=np.floor(a[:,k,None]+mid*(d[:,k,None]/m.resolution)).astype(np.int32)
            inside &= (cell>=0)&(cell<m.shape[k])
            ids.append(cell.clip(0,m.shape[k]-1))
        hit=m.hits[tuple(ids)]>0
        stop=(t[:,1:]>t[:,:-1]) & (~inside | hit | (m.free[tuple(ids)]==0))
        first=stop.argmax(axis=1)
        row=np.arange(len(o));stopped=stop.any(axis=1)
        wall=stopped & inside[row,first] & hit[row,first] & (t[row,first]>=near)
        floor=~stopped & (ground>=near) & (ground<=far)
        xyz=o+d*np.where(floor,end,mid[row,first])[:,None]
        ix=m.world_to_grid(xyz[:,:2])
        support=m._valid(ix)
        support[support] &= m.support_hits[tuple(ix[support].T)]>=3
        floor &= support
        ok=(wall|floor)&(o[:,2]>m.ground_z)
        beams.append(row[ok]+start);points.append(xyz[ok]);floors.append(floor[ok])
    if not beams:
        return np.empty(0,int),np.empty((0,3)),np.empty(0,bool)
    return np.concatenate(beams),np.vstack(points),np.concatenate(floors)


def predict(e, poses, stride=1):
    """Each set uses (x,y,-1) for floor and (x,y,k>=0) for nonfloor.

    Nonfloor and floor in the same 10 cm slab cannot share votes. Negative
    and positive floor heights need independent frame support, as in the audit.
    """
    if not len(poses):
        return []
    positions=np.asarray(poses,float)
    T=e.camera_extrinsic
    c=np.cos(positions[:,2]);s=np.sin(positions[:,2])
    o=np.column_stack((positions[:,0]+c*T[0,3]-s*T[1,3],
                       positions[:,1]+s*T[0,3]+c*T[1,3],
                       np.full(len(c),e.base_height+T[2,3])))
    rays=e.camera_gain_rays[::stride]@T[:3,:3].T
    d=np.empty((len(o),len(rays),3))
    d[:,:,0]=c[:,None]*rays[:,0]-s[:,None]*rays[:,1]
    d[:,:,1]=s[:,None]*rays[:,0]+c[:,None]*rays[:,1]
    d[:,:,2]=rays[:,2]
    ledger=e.camera_coverage
    beam,xyz,floor=trace(e.map,np.repeat(o,len(rays),axis=0),d.reshape(-1,3),
                         ledger.min_range,ledger.max_range)
    ids=np.floor(xyz/ledger.resolution).astype(int)
    ids[floor,2]=-1
    keep=floor | ((xyz[:,2]>ledger.floor_tolerance)&(xyz[:,2]<e.cfg['view_height_band_m'][1]))
    views=[set() for _ in poses]
    for i,key in zip((beam[keep]//len(rays)).tolist(),ids[keep].tolist()):
        views[i].add(tuple(key))
    return views


def deficits(ledger, keys):
    """Remaining vote counts, deduplicated across beams and path samples."""
    remaining={}
    for x,y,z in keys:
        count=(max(ledger.floor_records.get((x,y,-1),0),ledger.floor_records.get((x,y,0),0))
               if z==-1 else ledger.nonfloor_records.get((x,y,z),0))
        if count<ledger.required_frames:
            remaining[x,y,z]=ledger.required_frames-count
    return remaining


def path_samples(path):
    """Include views DURING pure turns as well as straight walking."""
    result=[]
    for a,b in zip(path,path[1:]):
        dist=math.dist(a[:2],b[:2])
        yaw=wrap(b[2]-a[2])
        n=max(1,math.ceil(dist/.70),math.ceil(abs(yaw)/(math.pi/7)))
        for i in range(1,n+1):
            u=i/n
            result.append((a[0]+u*(b[0]-a[0]),a[1]+u*(b[1]-a[1]),wrap(a[2]+u*yaw)))
    return result


def target_keys(e, keys):
    """Reject quantized predictions unsupported by the measured target mask."""
    if not keys:
        return set()
    if e.camera_objective is None:
        targets,origin=e._route_targets
    else:
        targets,origin=e.camera_objective.targets,e.camera_objective.origin
    cells=np.array(list(keys),int)
    local=cells.copy()
    local[:,:2]-=origin
    local[:,2]+=1
    valid=((local>=0)&(local<targets.shape)).all(axis=1)
    valid[valid] &= targets[tuple(local[valid].T)]
    return set(map(tuple,cells[valid].tolist()))


def route_candidates(e,items,novelty):
    """A bounded subset of the same supported, roof-free forward corridors."""
    start=tuple(e.pose)
    selected={}
    for base,d,xy,yaw,branch in items:
        # Terminal orientation can disguise a repeated pass (the robot
        # already faces the opposite way when the next selection starts).
        # Preserve the normal sweep's novelty gate. Targeted inspections can
        # still revisit a location, with an actual gap checked at handoff.
        if novelty[tuple(e.map.world_to_grid(xy))]<.48:
            continue
        distances=selected.setdefault(yaw,[])
        if len(distances)>=3 or any(abs(d-p)<.85 for p in distances):
            continue
        if any(e.now-t<15 and math.dist(xy,(x,y))<.45 for x,y,_,t in e.failed):
            continue
        if e.cfg.get('penalize_retrace') and (e.cfg.get('camera_route') in ('glide','adaptive') or abs(wrap(yaw-start[2]))>2.35):
            from .mission_progress import corridor_retrace
            if corridor_retrace(e,[start,(*xy,yaw)]):
                continue
        distances.append(d)
        prefix=[start]
        if abs(wrap(yaw-start[2]))>1e-10:
            prefix.append((*start[:2],yaw))
        prefix.append((*xy,yaw))
        # A terminal yaw is an explicit swept primitive. The next request
        # starts at this yaw, so a useful bend can double as an inspection.
        # A later leg should choose the departure yaw from fresh measurements.
        for delta in ((0.,) if aisle.enabled(e) else (0.,math.pi/2,-math.pi/2)):
            if delta:
                if not e.boundary_trusted:
                    continue
                out=yaw+delta
                exit_xy=np.asarray(xy)+.9*np.array([math.cos(out),math.sin(out)])
                cell=e.map.world_to_grid(exit_xy)
                if (not e.map._valid(cell) or novelty[tuple(cell)]<.48
                        or e.grid['overhead'][tuple(cell)] or not e.grid['supported'][tuple(cell)]):
                    continue
            path=prefix+[(*xy,wrap(yaw+delta))] if delta else prefix
            yield path,base,d,branch,yaw


def choose_route(e, items, novelty):
    """Rank path unions, discounting views on the already committed prefix.

    HomeField is a coarse cost heuristic only. All actual edges are checked
    here and rechecked on the latest map by the controller.
    """
    routes=list(route_candidates(e,items,novelty))
    if not routes:
        return None
    pending=[]
    if getattr(e,'_prefetch_anchor',None) is not None:
        pending=path_samples([e._physical_pose]+e.follower.path[e.follower.index:])
    samples=[path_samples(route[0]) for route in routes]
    poses=list(dict.fromkeys(pending+[p for path in samples for p in path]))
    views=dict(zip(poses,predict(e,poses,stride=5)))
    keys=target_keys(e,set().union(*views.values()))
    missing=deficits(e.camera_coverage,keys)
    # Pending predictions suppress only redundant reward in this request.
    # They are neither evidence nor a reason to stop a mission.
    for p in pending:
        for k in views[p]:
            missing.pop(k,None)
    floor={k for k in missing if k[2]==-1}
    covered_roof=set()
    if floor:
        keys=list(floor)
        cells=e.map.world_to_grid((np.array(keys)[:,:2]+.5)*e.camera_coverage.resolution)
        covered_roof={k for k,ix in zip(keys,cells) if e.map._valid(ix) and e.grid['overhead'][tuple(ix)]}
    home=getattr(e,'_home_field',None)
    v=e.cfg['speed_mps'];w=e.cfg['yaw_speed_rps']
    budget=min(e.cfg['max_duration_s'],e.cfg.get('exploration_time_limit_s',math.inf))
    elapsed=max(0.,e.now-e.began)
    urgency=min(1.,elapsed/max(1.,budget))**2
    ranked=[]
    for (path,base,d,branch,yaw),points in zip(routes,samples):
        union=set().union(*(views[p] for p in points)) & missing.keys()
        nf=len(union & floor);roof=len(union & covered_roof)
        ns=len(union)-nf
        if not union:
            continue
        turn=sum(abs(wrap(b[2]-a[2])) for a,b in zip(path,path[1:]))
        cost=3.+d/v+turn/w
        xy=path[-1][:2]
        detour=max(0.,d+home.estimate(xy)-e._home_cost) if home else 0.
        if e.cfg.get('camera_route')=='local':
            detour=0.
        # One reward per uncovered target; additional weight for ground
        # and low roofs offsets sparse grazing-angle image sampling.
        reward=ns+2.*nf+2.*roof
        rate=reward/(cost+(.12+.55*urgency)*detour/v)
        # Cap the contribution of already mapped targets so a dense scan
        # cannot continually outrank the frontier of the current sensor map.
        merit=base*(1.+.10*branch)*(1.+2.*rate/(12.+rate))
        if e.cfg.get('camera_route')=='adaptive':
            # Keep the information-gain objective while avoiding needless
            # U-turns and very short legs.  The terms are kinematic costs, not
            # scene priors, so the same rule applies in a rotated or empty room.
            initial=abs(wrap(yaw-e.pose[2]))
            if initial>2.35:
                merit*=.18
            elif initial>1.75:
                merit*=.55
            if d<.95 and initial>.65:
                merit*=.45
            if d>=1.35 and turn<.85:
                merit*=1.18
        if aisle.enabled(e):
            # Penalize short oblique legs and prefer continuing down an aisle.
            merit*=min(1.,d/1.6)*(.7+.3*branch)
            if turn<.10 and d>=1.2:
                merit*=1.45
            elif turn>1.95:
                merit*=.30
        info=dict(reason='clear',search_space='forward_corridor',length_m=d,
                  travel_yaw=yaw,verified_exit_score=branch,rank=merit,
                  visual_route=dict(floor=nf,low_roof_floor=roof,nonfloor=ns,
                  samples=len(points),turn_rad=turn,estimated_s=cost,detour_m=detour,
                  terminal_turn_rad=wrap(path[-1][2]-yaw)))
        ranked.append((merit,path,sum(missing[k] for k in union),info))
    e.selection_stats.update(visual_routes=len(ranked),predicted_poses=len(poses))
    checks={}
    if e.cfg.get('camera_route')=='adaptive':
        from .adaptive_route import choose_verified
        return choose_verified(e,ranked,checks)
    for _,path,gain,info in sorted(ranked,key=lambda r:-r[0])[:36]:
        for a,b in zip(path,path[1:]):
            if (a,b) not in checks:
                checks[a,b]=e.valid(a,b)
            if not checks[a,b]:
                break
        else:
            if abs(info['visual_route']['terminal_turn_rad'])>.01:
                x,y,yaw=path[-1]
                exit_pose=(x+.9*math.cos(yaw),y+.9*math.sin(yaw),yaw)
                if not e.valid(path[-1],exit_pose):
                    continue
            e.selection_stats.update(status='SELECTED_VISUAL_ROUTE',sweep_checked=len(checks))
            return path,float(gain),info
    return None


def bypass(e,clear):
    """Two forward segments to regain an aisle when a straight sweep fails.

    Only intermediate pivots may be close to a measured obstacle. The final
    stop keeps the normal turn reserve. Full 3-D checks include BOTH pivots
    and the entire translation on each side. No roof crossing via a bypass.
    """
    start=tuple(e.pose)
    m=e.map
    grid=e.grid
    axis=round(start[2]/(math.pi/2))*math.pi/2
    choices=[]
    trail=np.array(e.history[-600:])[:,1:3] if e.history else e.pose[None,:2]
    memory=aisle.trail(e) if aisle.enabled(e) else None
    def step(a,yaw,d):
        return (a[0]+d*math.cos(yaw),a[1]+d*math.sin(yaw),yaw)
    def screen(a,b):
        cells=m.world_to_grid(np.linspace(a[:2],b[:2],2+math.ceil(math.dist(a[:2],b[:2])/m.resolution)))
        if not m._valid(cells).all():
            return False
        ix=tuple(cells.T)
        if e.cfg.get('camera_route') in ('glide','adaptive'):
            from .glide import bypass_reserve
            if not bypass_reserve(e,a,b):
                return False
        return (grid['supported'][ix].all() and not grid['overhead'][ix].any()
                and not grid['obstacle'][ix].any())
    for sign in (-1,1):
        for delta in (.35,.55,.70,.90):
            yaw=wrap(start[2]+sign*delta)
            a=(*start[:2],yaw)
            for distance in (.70,.85,1.10,1.40):
                b=step(a,yaw,distance)
                cell=m.world_to_grid(b[:2])
                if not m._valid(cell) or clear[tuple(cell)]<min(m.half_extents):
                    continue
                if not screen(a,b):
                    continue
                for offset in (0.,.10,.25,.45):
                    heading=wrap(axis-sign*offset)
                    c=(*b[:2],heading)
                    for length in (2.8,2.3,1.8,1.4,1.0,.75):
                        end=step(c,heading,length)
                        cell=m.world_to_grid(end[:2])
                        if not m._valid(cell) or clear[tuple(cell)]<m.radius+.12:
                            continue
                        nearest=(memory.query(end[:2])[0] if memory is not None
                                 else np.linalg.norm(trail-end[:2],axis=1).min())
                        if nearest<.48 or not screen(c,end):
                            continue
                        if any(e.now-t<15 and math.dist(end[:2],(x,y))<.45 for x,y,_,t in e.failed):
                            continue
                        cost=(distance+length)/e.cfg['speed_mps']+(delta+abs(wrap(yaw-heading)))/e.cfg['yaw_speed_rps']
                        path=[start,a,b,c,end]
                        weight=1.
                        if memory is not None:
                            _,repeat,_,counter=aisle.path_stats(path,memory)
                            if repeat>max(.55,.35*(distance+length)):
                                continue
                            weight/=1.+1.8*repeat+.35*counter
                        choices.append((weight*(distance+length)/(3.+cost),path))
    if not choices:
        return None
    poses=list(dict.fromkeys(t for _,path in choices for t in path[1:]))
    views=dict(zip(poses,predict(e,poses,stride=5)))
    missing=deficits(e.camera_coverage,target_keys(e,set().union(*views.values())))
    def rank(item):
        base,path=item
        keys=set().union(*(views[t] for t in path[1:])) & missing.keys()
        return base*(1.+min(1.,len(keys)/150.))
    checks={}
    for _,path in sorted(choices,key=rank,reverse=True):
        if len(checks)>=55:
            break
        for a,b in zip(path,path[1:]):
            if (a,b) not in checks:
                checks[a,b]=e.valid(a,b)
            if not checks[a,b]:
                break
        else:
            keys=set().union(*(views[t] for t in path[1:])) & missing.keys()
            info=dict(search_space='verified_camera_bypass',reason='clear',
                      predicted_targets=len(keys),checks=len(checks),candidates=len(choices))
            if e.cfg.get('camera_route') in ('glide','adaptive'):
                from .glide import BYPASS_RESERVE_M
                info.update(lateral_reserve_m=BYPASS_RESERVE_M,nominal_path=path)
            from .local_route import reserved_approach
            path=reserved_approach(e,path,info)
            if not path:
                continue
            e.selection_stats.update(status='SELECTED_CAMERA_BYPASS')
            return path,float(sum(missing[k] for k in keys)),info
    return None


def inspect_turn(e,after_forward=False):
    """If no forward route, prefer a useful, checked turn to a long blind hold."""
    if ((e._probe_streak and not after_forward)
            or getattr(e,'_prefetch_anchor',None) is not None):
        return None
    start=tuple(e.pose)
    trials=[[start,(*start[:2],wrap(start[2]+s*angle))]
            for s in (-1,1) for angle in (math.pi/3,math.pi/2,math.pi*.75,math.pi*.94)]
    if e.cfg.get('local_navigation') and e.cfg.get('camera_route')=='adaptive':
        # Apply the live handoff's yaw-time check before tracing views.
        left=aisle.budget_left(e)
        trials=[p for p in trials if abs(wrap(p[1][2]-start[2]))/e.cfg['yaw_speed_rps']<=left]
        if not trials:
            return None
    points=[path_samples(p) for p in trials]
    poses=list(dict.fromkeys(q for path in points for q in path))
    views=dict(zip(poses,predict(e,poses,stride=5)))
    missing=deficits(e.camera_coverage,target_keys(e,set().union(*views.values())))
    choices=[]
    for path,samples in zip(trials,points):
        keys=set().union(*(views[p] for p in samples)) & missing.keys()
        if len(keys)<12:
            continue
        turn=abs(wrap(path[1][2]-start[2]))
        score=(len(keys)+sum(z==-1 for x,y,z in keys))/(3.+turn/e.cfg['yaw_speed_rps'])
        choices.append((score,path,keys))
    for score,path,keys in sorted(choices,key=lambda q:-q[0]):
        if e.valid(*path):
            info=dict(search_space='camera_observation_turn',reason='clear',probe_action='turn',
                      predicted_targets=len(keys),rank=score)
            e.selection_stats.update(status='SELECTED_CAMERA_TURN')
            return path,float(sum(missing[k] for k in keys)),info
    return None
