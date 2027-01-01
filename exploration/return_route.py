"""Bounded sensor-map return planning; mission/lifecycle decisions live elsewhere.

History is only a route hint, never evidence that a cell is still free. Every
turn and translation passes the caller's unmodified live full-body validator.
No scene geometry, truth pose, obstacle deletion or free-space interpolation.
"""
import heapq
import math
import time
import numpy as np
from scipy import ndimage as ndi
from .guidance import route_with_start_connectors, verify_guide
from .search import astar, wrap


def padded_return(e):
    cfg=getattr(e,'cfg',{})
    return cfg.get('local_navigation') and cfg.get('camera_route')=='adaptive'


def return_valid(e,a,b):
    """Use one contract for route search, handoff and actual stopping sweeps."""
    if padded_return(e) and math.dist(a[:2],b[:2])>1.e-8:
        from .glide import bypass_reserve
        if not bypass_reserve(e,a,b):
            e.last_rejection=dict(reason='return_tracking_margin',details=dict(
                start=list(a),end=list(b),revision=e.map.revision))
            return False
    return e.valid(a,b)


def approach_tail(e,path):
    """Extra braking recheck for any offset return on the current map."""
    if len(path)<2 or math.dist(path[-1][:2],e.start[:2])>.12+1.e-9:
        return False
    a,b=path[-2:]
    stop=.15*e.follower.horizon
    q=(b[0]+stop*math.cos(b[2]),b[1]+stop*math.sin(b[2]),b[2])
    return return_valid(e,a,q)


def tight_pivots(e,path):
    """Detect arrival disks whose early edge loses the next leg's reserve.

    The translated outgoing edge is only an additional veto on early
    arrival. Every issued command must pass the measured-pose sweep.
    """
    if not padded_return(e):
        return []
    from .glide import bypass_reserve
    indices=[]
    for i in range(1,len(path)-2):
        a,b,p,q=path[i-1:i+3]
        d=math.dist(a[:2],b[:2])
        if (d<.12 or math.dist(b[:2],p[:2])>1.e-8 or math.dist(p[:2],q[:2])<.12):
            continue
        shift=(np.asarray(a[:2])-b[:2])*(min(.12,.35*d)/d)
        early=(*np.add(p[:2],shift),p[2])
        late=(*np.add(q[:2],shift),q[2])
        if not bypass_reserve(e,early,late):
            indices.append(i)
    return indices


class _BudgetExpired(Exception):
    pass


def _bottleneck_pairs(e,grid,clear,remaining):
    """Propose paired pivots on opposite sides of observed narrow gaps.

    An empty disk through two obstacle cell centres gives a potential
    passage normal. A pair preserves its perpendicular bearing exactly,
    even when independently snapped graph sites would miss the gap.
    No inferred free space or route permission follows from this geometry.
    """
    from scipy.spatial import Delaunay,QhullError,cKDTree
    from .aisle import open_leg
    from .glide import BYPASS_RESERVE_M,bypass_reserve
    m=e.map
    occupied=grid['obstacle']
    boundary=occupied & ~ndi.binary_erosion(occupied)
    points=m.grid_to_world(np.argwhere(boundary))
    if len(points)<3:
        return
    remaining()
    try:
        tri=Delaunay(points).simplices
    except QhullError:
        return
    edges=np.concatenate((tri[:,[0,1]],tri[:,[0,2]],tri[:,[1,2]]))
    edges=np.unique(np.sort(edges,axis=1),axis=0)
    a,b=points[edges.T]
    length=np.linalg.norm(a-b,axis=1)
    centres=(a+b)*.5
    radius=length*.5
    band=(radius>m.half_extents[1]+BYPASS_RESERVE_M+.5*m.resolution)&(radius<m.radius+m.resolution)
    ids=np.flatnonzero(band)
    if not len(ids):
        return
    gaps=cKDTree(points).query(centres[ids])[0]
    ids=ids[gaps>=radius[ids]-1.e-8]
    chosen=[]
    for i in ids[np.argsort(radius[ids],kind='stable')]:
        remaining()
        mid=centres[i]
        if any(math.dist(mid,p)<m.radius*.5 for p in chosen):
            continue
        delta=(b[i]-a[i])/length[i]
        axis=np.array([delta[1],-delta[0]])
        yaw=math.atan2(axis[1],axis[0])
        # Leave turning space beyond each side. Do not snap either endpoint
        # towards a different graph vertex when the passing margin is small.
        found=False
        for scale in (1.35,1.8,1.1,2.25):
            pair=mid+np.array([[-1.],[1.]])*axis*(scale*m.radius)
            ij=m.world_to_grid(pair)
            if not m._valid(ij).all() or np.min(clear[tuple(ij.T)])<m.radius+.025:
                continue
            path=[(*xy,yaw) for xy in pair]
            if not bypass_reserve(e,*path) or not open_leg(e,path):
                continue
            if not found:
                chosen.append(mid)
                found=True
            yield tuple(pair[0]),tuple(pair[1])
        if len(chosen)>=8:
            break


def _home_entries(e,clear,home,remaining):
    """Search the existing planning disk when centre access is constrained.

    Return oriented final edges with lateral stand-off, never a new home.
    Screening checks measured pivot space and padding through slow braking.
    The lazy graph still validates the incoming turn and both full sweeps.
    """
    from .glide import bypass_reserve
    from .aisle import open_leg
    m=e.map
    stop=.15*e.follower.horizon
    choices=[]
    for yaw in np.arange(-36,36)*math.pi/36:
        remaining()
        u=np.array([math.cos(yaw),math.sin(yaw)])
        normal=np.array([-u[1],u[0]])
        for d in (1.5*m.radius,2.5*m.radius):
            for miss in (.055,-.055,.085,-.085,.105,-.105,.119,-.119):
                q=np.asarray(home[:2])+miss*normal
                xy=q-d*u
                cell=m.world_to_grid(xy)
                if not m._valid(cell) or clear[tuple(cell)]<m.radius+.025:
                    continue
                a=(*xy,yaw)
                tail=(*(q+stop*u),yaw)
                if not bypass_reserve(e,a,tail) or not open_leg(e,[a,tail]):
                    continue
                choices.append((abs(miss),-clear[tuple(cell)],tuple(xy),tuple(q)))
                break
    entries=[]
    for _,_,p,q in sorted(choices):
        if not any(math.dist(p,a)<.12 for a,_ in entries):
            entries.append((p,q))
        if len(entries)>=18:
            break
    return entries


def _visibility_return(e, grid, current, home, valid, remaining, stats,*,bottlenecks=False):
    """Lazy directed visibility graph with arbitrary forward bearings.

    Only the graph *proposals* use a projected swept-width heuristic. No
    graph edge, including a historic segment, is executable on this basis.
    A state retains its incoming edge so that a blocked turn does not ban
    reaching the same point from another direction. Failed translations
    invalidate a directed edge, failed pivots only an edge pair.
    """
    m=e.map;res=m.resolution
    z=m.origin[2]+(np.arange(m.shape[2])+.5)*res
    band=(z>m.ground_z+.06)&(z<m.ground_z+.32)
    free=m.free[:,:,band].all(axis=2)
    prior=getattr(e,'start_region',None)
    if prior is not None:free|=prior.free[:,:,band].all(axis=2)
    clear=ndi.distance_transform_edt(free & ~grid['obstacle'])*res
    width=float(min(m.half_extents));radius=float(np.linalg.norm(m.half_extents))
    sites=[current[:2],home[:2]]
    def add(xy,spacing):
        if len(sites)>=150 or not np.isfinite(xy).all():return
        cell=m.world_to_grid(xy)
        if (cell<0).any() or (cell>=clear.shape).any() or clear[tuple(cell)]<radius+.025:return
        if all(math.dist(xy,p)>spacing for p in sites):sites.append(tuple(xy))
    # Medial maxima and actual corners, plus short oblique escape rays. A
    # heading-constrained start often cannot turn to a grid-aligned neighbour.
    peaks=np.argwhere((clear>=radius+.025)&(clear==ndi.maximum_filter(clear,size=11)))
    for cell in sorted(peaks,key=lambda p:-clear[tuple(p)]):
        if len(sites)>=45:break
        add(m.grid_to_world(cell),.40)
    for angle in (0.,.25,-.25,.15,-.15,.35,-.35,.5,-.5):
        yaw=current[2]+angle
        for d in (.65,1.,1.4,1.8,2.2,2.6):
            add(np.asarray(current[:2])+d*np.array([math.cos(yaw),math.sin(yaw)]),.20)
    for sample in e.history[::4]:
        if len(sample)>=4:add(sample[1:3],.32)
    # Sample side offsets at turns to allow long straight joins instead of
    # slavishly following the path of the previous observation trajectory.
    for i in range(10,len(e.history)-10,5):
        if len(sites)>=150:break
        if abs(wrap(e.history[i+10][3]-e.history[i-10][3]))<.25:continue
        for dx,dy in ((.3,0),(-.3,0),(0,.3),(0,-.3)):
            add(np.asarray(e.history[i][1:3])+[dx,dy],.19)
    pairs=[]
    entries={}
    if bottlenecks:
        for pair in _bottleneck_pairs(e,grid,clear,remaining):
            if any(math.dist(p,q)<.05 for p in pair for q in (current[:2],home[:2])):
                continue
            pairs.append(pair)
            sites.extend(pair)
        stats['candidate_pairs']=len(pairs)
        for p,q in _home_entries(e,clear,home,remaining):
            entries[len(sites)]=q
            sites.append(p)
        stats['candidate_entries']=len(entries)
        if not pairs and not entries:
            stats['reason']='no_extra_pivots'
            return []
    nodes=np.asarray(sites);adj=[[] for _ in sites];stats['nodes']=len(nodes)
    for i,p in enumerate(nodes):
        remaining()
        if i==1:continue
        ds=np.linalg.norm(nodes-p,axis=1);js=np.flatnonzero((ds>=.30)&(np.arange(len(nodes))!=0))
        if not len(js):continue
        # Node 1 is a virtual sink for offset terminal edges only.
        ends=nodes[js].copy()
        if i in entries:
            ends[js==1]=entries[i]
        points=np.linspace(p,ends,2+int(ds[js].max()/.05))
        ids=m.world_to_grid(points);gaps=clear[tuple(np.moveaxis(ids,-1,0))].min(0)
        for j,gap in zip(js,gaps):
            if gap<width:continue
            q=entries[i] if j==1 and i in entries else nodes[j]
            yaw=math.atan2(q[1]-p[1],q[0]-p[0])
            cost=math.dist(q,p)+.13/max(.07,gap-width)+.2
            adj[i].append((int(j),yaw,cost))
    stats['links']=sum(map(len,adj));stats['rejected_turns']=stats['rejected_legs']=0
    turns=set();legs=set();verified=set()
    for iteration in range(48):
        remaining();stats['searches']=iteration+1
        queue=[(0.,0.,-1,0,current[2])];best={(-1,0):0.};prev={}
        while queue:
            _,g,old,i,yaw=heapq.heappop(queue)
            if g>best[(old,i)]:continue
            if i==1:break
            for j,angle,cost in adj[i]:
                if (i,j) in legs or (old,i,j) in turns:continue
                value=g+cost+1.15*abs(wrap(angle-yaw));key=(i,j)
                if value>=best.get(key,math.inf):continue
                best[key]=value;prev[key]=(old,i)
                heapq.heappush(queue,(value+math.dist(sites[j],home[:2]),value,i,j,angle))
        else:break
        edges=[];key=(old,i)
        while key in prev:
            edges.append((prev[key][0],*key));key=prev[key]
        path=[current]
        for old,i,j in reversed(edges):
            p=path[-1]
            q=entries[i] if j==1 and i in entries else sites[j]
            yaw=math.atan2(q[1]-p[1],q[0]-p[0])
            pivot=(*p[:2],yaw);end=(*q,yaw)
            if (p,pivot) not in verified and not valid(p,pivot):
                turns.add((old,i,j));stats['rejected_turns']+=1;break
            verified.add((p,pivot))
            if bottlenecks:
                from .aisle import open_leg
                if not open_leg(e,[pivot,end]):
                    legs.add((i,j));stats['rejected_legs']+=1;break
            if (pivot,end) not in verified and not valid(pivot,end):
                legs.add((i,j));stats['rejected_legs']+=1;break
            if j==1 and i in entries:
                stop=.15*e.follower.horizon
                tail=(q[0]+stop*math.cos(yaw),q[1]+stop*math.sin(yaw),yaw)
                if not valid(pivot,tail):
                    legs.add((i,j));stats['rejected_legs']+=1;break
                stats['offset_entry']=True
            verified.add((pivot,end))
            if abs(wrap(yaw-p[2]))>1.e-12:path.append(pivot)
            path.append(end)
        else:
            if bottlenecks:
                edges_on_path={(p[:2],q[:2]) for p,q in zip(path,path[1:])}
                stats['used_pairs']=[pair for pair in pairs if pair in edges_on_path or pair[::-1] in edges_on_path]
                visited={p[:2] for p in path}
                stats['paired_sites_visited']=sum(p in visited for pair in pairs for p in pair)
            stats['reason']='clear';stats['graph_cost']=float(g)
            return path
    stats['reason']='no_verified_graph_route';return []


def plan_return(e, max_wall_s=8.):
    """Return ``(path, info)`` towards ``e.start[:2]`` with unrestricted final yaw.

    Try current sensor-grid guidance, forward-facing historical breadcrumbs,
    then bounded 0.10 m SE(2) search with 0.12 m goal tolerance. A path is a list
    of pure turn/translation poses, suitable for PathFollower. It remains a
    candidate: the mission controller must retain its live stopping-horizon gate.
    The soft wall budget is checked around every potentially expensive full
    validation; an overrun yields no motion, never a partially verified route.
    """
    began=time.perf_counter()
    if not math.isfinite(max_wall_s) or max_wall_s<0:
        raise ValueError('Return wall budget must be finite and nonnegative')
    current=tuple(float(v) for v in e.pose)
    home=tuple(float(v) for v in e.start[:2])+(None,)
    if len(current)!=3 or not np.isfinite(current).all() or not np.isfinite(home[:2]).all():
        raise ValueError('Finite SE2 current pose and home XY required')
    deadline=began+max_wall_s
    allow_reverse=bool(e.follower.allow_reverse)
    info=dict(reason='no_safe_return_path',reverse_prefix_m=0.,requested_home=list(home),actual_goal=None,
              distance_error_m=None,planning_wall_s=0.,method=None,stages=[],
              allow_reverse=allow_reverse,map_resolution_m=float(e.map.resolution),
              goal_tolerance_m=.12,global_path_optimality_claimed=False,
              truth_used_for_planning=False)

    def remaining():
        left=deadline-time.perf_counter()
        if left<=0:raise _BudgetExpired()
        return left

    def valid(a,b):
        remaining()
        ok=bool(return_valid(e,a,b))
        if not ok and (getattr(e,'last_rejection',None) or {}).get('reason')=='return_tracking_margin':
            info['tracking_vetoes']=info.get('tracking_vetoes',0)+1
        remaining()
        return ok

    def done(path,reason,method=None):
        info['reason']=reason;info['method']=method
        info['planning_wall_s']=time.perf_counter()-began
        if path:
            info['actual_goal']=list(path[-1])
            info['distance_error_m']=math.hypot(path[-1][0]-home[0],path[-1][1]-home[1])
        return path,info

    def accepted(path,method):
        if not path:return None
        path=[tuple(float(v) for v in p) for p in path]
        if not np.allclose(path[0],current,atol=1.e-9,rtol=0):return None
        if math.hypot(path[-1][0]-home[0],path[-1][1]-home[1])>.12+1.e-9:return None
        for a,b in zip(path,path[1:]):
            if not allow_reverse and ((b[0]-a[0])*math.cos(b[2])+(b[1]-a[1])*math.sin(b[2])< -1.e-8):
                return None
            if not valid(a,b):return None
        if not valid(path[-1],path[-1]):return None
        return done(path,'clear',method)

    try:
        remaining()
        # The caller's fixed spawn prior remains available through e.valid;
        # predicting arrival at home creates no new bootstrap volume.
        if float(getattr(e,'cfg',{}).get('planning_interpolation_m',0.))!=0.:
            return done([],'non_strict_map')
        if not valid(current,current):return done([],'unsafe_current')
        # Do not reject a safe home just because the historical yaw is blocked.
        bearing=math.atan2(home[1]-current[1],home[0]-current[0])
        angles=[bearing,current[2],float(e.start[2])]+[k*math.pi/4 for k in range(8)]
        if not any(valid((home[0],home[1],wrap(a)),(home[0],home[1],wrap(a))) for a in angles):
            # The exact centre can be blocked even though a tangent to a
            # smaller, concentric circle reaches the original planning disk.
            # Check the approach AND the extra forward slow braking corridor.
            distance=math.dist(current[:2],home[:2])
            if e.cfg.get('home_shortcuts') and not allow_reverse and distance>.15:
                for miss in (.055,.085,.105,.112,.119):
                    along=math.sqrt(distance**2-miss**2)
                    for sign in (-1.,1.):
                        yaw=wrap(bearing+sign*math.asin(miss/distance))
                        pivot=(*current[:2],yaw)
                        def point(d):
                            return (current[0]+d*math.cos(yaw),current[1]+d*math.sin(yaw),yaw)
                        goal=point(along)
                        if not valid(goal,goal) or not valid(current,pivot):continue
                        if not valid(pivot,point(along+.15*e.follower.horizon)):continue
                        result=accepted([current,pivot,goal],'offset_home_approach')
                        if result is not None:return result
            return done([],'unsafe_home')
        if math.hypot(current[0]-home[0],current[1]-home[1])<=.12:
            result=accepted([current],'already_home')
            return result if result is not None else done([],'latest_map_recheck_failed')
        grid=e.map.query_2d()
        clearance=ndi.distance_transform_edt(~grid['obstacle'])*e.map.resolution
        prior=getattr(e,'start_region',None)
        support_prior=None if prior is None else prior.support
        remaining()
        if getattr(e,'cfg',{}).get('camera_lookahead',False) or getattr(e,'cfg',{}).get('home_shortcuts',False):
            # Enumerate parallel bypass lanes on the sensed lattice. Rank by
            # distance, actual turn time and bottleneck clearance. The coarse
            # screen only rejects proposals; every accepted edge is swept.
            pivot=(*current[:2],bearing);end=(*home[:2],bearing)
            if valid(current,pivot) and valid(pivot,end):
                result=accepted([current,pivot,end],'direct_forward')
                if result is not None:return result
            # Near home the exact centreline may clip a desk during braking.
            # Try a different bearing inside the existing 12 cm planning
            # tolerance before sending the robot down another long aisle.
            distance=math.dist(current[:2],home[:2])
            if e.cfg.get('home_shortcuts') and .15 < distance <= .45:
                horizon=.15*e.follower.horizon
                for offset in (.15,-.15,.25,-.25,.35,-.35,.42,-.42,.5,-.5,.6,-.6):
                    miss=abs(distance*math.sin(offset))
                    if miss>.10:continue
                    yaw=wrap(bearing+offset);turn=(*current[:2],yaw)
                    along=distance*math.cos(offset)
                    # Keep the whole slow stopping sweep clear up to entry
                    # into the 15 cm settling disk. The follower rechecks it.
                    sweep=max(along,along-math.sqrt(.15**2-miss**2)+horizon)
                    def station(length):
                        return (current[0]+length*math.cos(yaw),current[1]+length*math.sin(yaw),yaw)
                    if not valid(current,turn) or not valid(turn,station(sweep)):continue
                    result=accepted([current,turn,station(along)],'near_home_oblique')
                    if result is not None:return result
            if e.cfg.get('home_visibility_graph',True):
                stage=dict(method='sparse_visibility',reason='search_budget')
                info['stages'].append(stage)
                path=_visibility_return(e,grid,current,home,valid,remaining,stage)
                result=accepted(path,'sparse_visibility')
                if result is not None:return result
                if padded_return(e):
                    stage=dict(method='paired_visibility',reason='search_budget')
                    info['stages'].append(stage)
                    path=_visibility_return(e,grid,current,home,valid,remaining,stage,bottlenecks=True)
                    result=accepted(path,'offset_home_approach' if stage.get('offset_entry') else 'paired_visibility')
                    if result is not None:return result
            # A historic corner can join two long straight segments even if
            # the aisle is not exactly parallel to either map axis.
            lanes=[]
            for sample in e.history[::5]:
                point=tuple(sample[1:3]);points=[current[:2],point,home[:2]]
                if min(math.dist(current[:2],point),math.dist(home[:2],point))<.45:continue
                ids=e.map.world_to_grid(np.vstack([np.linspace(p,q,90) for p,q in zip(points,points[1:])]))
                if (ids<0).any() or (ids>=clearance.shape).any():continue
                gap=float(clearance[tuple(ids.T)].min())
                if gap<min(e.map.half_extents):continue
                yaw=current[2];cost=.15/gap
                for p,q in zip(points,points[1:]):
                    angle=math.atan2(q[1]-p[1],q[0]-p[0]);cost+=math.dist(p,q)+.8*abs(wrap(angle-yaw));yaw=angle
                lanes.append((cost,points))
            for axis in (0,1):
                for lane in e.map.origin[axis]+e.map.resolution*(.5+np.arange(0,grid['obstacle'].shape[axis],3)):
                    a=list(current[:2]);b=list(home[:2]);a[axis]=b[axis]=lane
                    points=[current[:2],tuple(a),tuple(b),home[:2]]
                    length=0.;turn=0.;yaw=current[2];gap=float('inf')
                    for p,q in zip(points,points[1:]):
                        distance=math.dist(p,q)
                        if distance<.025:break
                        ids=e.map.world_to_grid(np.linspace(p,q,2+int(distance/.08)))
                        ix=tuple(ids.T);gap=min(gap,float(clearance[ix].min()))
                        if gap<min(e.map.half_extents):break
                        angle=math.atan2(q[1]-p[1],q[0]-p[0]);turn+=abs(wrap(angle-yaw));yaw=angle;length+=distance
                    else:lanes.append((length+.8*turn+.15/gap,points))
            # A turn-constrained start may require walking farther into the
            # current aisle first. Score these detours only if a direct turn
            # towards home is blocked. Never treat history as free space.
            if not valid(current,pivot):
                for offset in (.3,.6,.9,1.2,1.5):
                    anchor=(current[0]+offset*math.cos(current[2]),current[1]+offset*math.sin(current[2]),current[2])
                    if not valid(current,anchor):break
                    if not valid(anchor,(*anchor[:2],bearing)):continue
                    options=[]
                    for sample in e.history[::5]:
                        corner=tuple(sample[1:3]);pts=[current[:2],anchor[:2],corner,home[:2]]
                        if min(math.dist(corner,anchor[:2]),math.dist(corner,home[:2]))<.5:continue
                        ids=e.map.world_to_grid(np.vstack([np.linspace(p,q,100) for p,q in zip(pts[1:],pts[2:])]))
                        if (ids<0).any() or (ids>=clearance.shape).any():continue
                        gap=clearance[tuple(ids.T)].min()
                        if gap<min(e.map.half_extents):continue
                        length=offset+math.dist(anchor[:2],corner)+math.dist(corner,home[:2])
                        options.append((length+.8/gap,pts))
                    for _,pts in sorted(options)[:6]:
                        route=[current,anchor]
                        for xy in pts[2:]:
                            p=route[-1];yaw=math.atan2(xy[1]-p[1],xy[0]-p[0]);turn=(*p[:2],yaw);q=(*xy,yaw)
                            if not valid(p,turn) or not valid(turn,q):break
                            route.extend((turn,q))
                        else:
                            result=accepted(route,'forward_pivot_shortcut')
                            if result is not None:return result
                    if remaining()<max_wall_s*.65:break
            for _,points in sorted(lanes,key=lambda item:item[0])[:10]:
                if remaining()<max_wall_s*.55:break
                route=[current]
                for xy in points[1:]:
                    p=route[-1];yaw=math.atan2(xy[1]-p[1],xy[0]-p[0]);pivot=(*p[:2],yaw);q=(*xy,yaw)
                    if not valid(p,pivot) or not valid(pivot,q):break
                    route.extend([pivot,q])
                else:
                    result=accepted(route,'clearance_lanes')
                    if result is not None:return result
        path,stage=route_with_start_connectors(e.map,grid,current,home,clearance,valid,
            support_prior=support_prior,allow_reverse=allow_reverse,
            max_wall_s=min(3.,max_wall_s*.45,remaining()))
        info['stages'].append(dict(method='sensor_guide',**stage))
        result=accepted(path,'sensor_guide')
        if result is not None:return result
        # Reverse chronological XY, NOT old body yaws or negative velocities.
        # verify_guide inserts fresh forward-facing turns and verifies shortcuts.
        points=[current[:2]]
        for sample in reversed(e.history):
            remaining()
            if len(sample)<4:continue
            xy=tuple(float(v) for v in sample[1:3])
            if not np.isfinite(xy).all():continue
            if math.dist(points[-1],xy)>=.10:points.append(xy)
        if math.dist(points[-1],home[:2])>1.e-9:points.append(home[:2])
        if len(points)>2:
            path,stage=verify_guide(current,home,points,valid,
                max_wall_s=min(2.5,max_wall_s*.30,remaining()),allow_reverse=False)
            info['stages'].append(dict(method='breadcrumbs',points=len(points),**stage))
            result=accepted(path,'breadcrumbs')
            if result is not None:return result
        path,stage=astar(current,home,valid,resolution=.10,tolerance=.12,
                         max_expansions=10000,max_seconds=remaining(),allow_reverse=allow_reverse)
        info['stages'].append(dict(method='bounded_se2',**stage))
        result=accepted(path,'bounded_se2')
        if result is not None:return result
        if stage.get('reason')=='search_budget':return done([],'search_budget')
        remaining()
        return done([],'no_safe_return_path')
    except _BudgetExpired:
        return done([],'search_budget')
