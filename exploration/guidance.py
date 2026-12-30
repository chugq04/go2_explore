"""Fast 2-D sensor-map guidance, followed by FULL heading/3-D swept validation.

The coarse guide is never permission to move. Its circular prefilter can miss
orientation-specific collisions; every returned turn/translation is checked by
`valid`. No furniture truth or static room map is loaded.
"""
import heapq
import math
import time
import numpy as np
from .search import wrap


def guide_path(map_,grid,start,goal,clearance,support_prior=None,step_m=.10,max_expansions=12000,
               clearance_radius=None):
    stride=max(1,int(round(step_m/map_.resolution)))
    supported=grid['supported'] if support_prior is None else grid['supported']|support_prior
    radius=float(min(map_.half_extents)) if clearance_radius is None else float(clearance_radius)
    allowed=supported & ~grid['obstacle'] & (clearance>radius)
    coarse=allowed[::stride,::stride]
    origin=map_.origin[:2]+map_.resolution*.5
    step=stride*map_.resolution
    initial=tuple(np.rint((np.asarray(start[:2])-origin)/step).astype(int))
    target=tuple(np.rint((np.asarray(goal[:2])-origin)/step).astype(int))
    shape=np.asarray(coarse.shape)
    def inside(p):return all(0<=p[i]<shape[i] for i in (0,1))
    if not inside(initial) or not inside(target) or not coarse[target]:return []
    queue=[(math.hypot(target[0]-initial[0],target[1]-initial[1]),0.,initial)]
    cost={initial:0.};parents={};closed=0
    moves=[(a,b,math.hypot(a,b)) for a in (-1,0,1) for b in (-1,0,1) if a or b]
    while queue and closed<max_expansions:
        _,g,p=heapq.heappop(queue)
        if g>cost[p]+1e-9:continue
        closed+=1
        if p==target:
            route=[p]
            while route[-1]!=initial:route.append(parents[route[-1]])
            positions=[tuple(np.asarray(start[:2],float))]
            route=list(reversed(route));last_dir=None
            for i in range(1,len(route)):
                direction=(route[i][0]-route[i-1][0],route[i][1]-route[i-1][1])
                if last_dir is not None and direction!=last_dir:
                    positions.append(tuple(origin+np.asarray(route[i-1])*step))
                last_dir=direction
            positions.append(tuple(np.asarray(goal[:2],float)))
            return positions
        for dx,dy,distance in moves:
            q=(p[0]+dx,p[1]+dy)
            if not inside(q) or not coarse[q]:continue
            if dx and dy and (not coarse[p[0]+dx,p[1]] or not coarse[p[0],p[1]+dy]):continue
            ng=g+distance
            if ng>=cost.get(q,float('inf')):continue
            cost[q]=ng;parents[q]=p
            heapq.heappush(queue,(ng+math.hypot(q[0]-target[0],q[1]-target[1]),ng,q))
    return []


def verify_guide(start,goal,positions,valid,max_wall_s=1.0,allow_reverse=True):
    """Swept-checked shortcutting; no corner skipped without full verification."""
    if not positions:return [],{'reason':'no_coarse_guide'}
    path=[tuple(map(float,start))];index=0;shortcuts=0;checks=0
    deadline=time.perf_counter()+max_wall_s
    def connection(old,xy):
        delta=np.asarray(xy)-old[:2]
        if np.linalg.norm(delta)<.025:return []
        heading=math.atan2(delta[1],delta[0])
        if allow_reverse and abs(wrap(heading-old[2]))>math.pi/2:heading=wrap(heading+math.pi)
        result=[]
        rotated=old if abs(wrap(heading-old[2]))<=1e-12 else (old[0],old[1],heading)
        if rotated is not old:
            if not valid(old,rotated):return None
            result.append(rotated)
        translated=(float(xy[0]),float(xy[1]),heading)
        if not valid(rotated,translated):return None
        result.append(translated);return result
    while index<len(positions)-1:
        accepted=False
        later=list(range(index+2,len(positions)))
        if len(later)>10:
            later=sorted(set(np.linspace(index+2,len(positions)-1,10,dtype=int).tolist()))
        for target in list(reversed(later))+[index+1]:
            if time.perf_counter()>deadline:return [],{'reason':'guide_verification_budget','checks':checks}
            checks+=1;segment=connection(path[-1],positions[target])
            if segment is None:continue
            if target>index+1:shortcuts+=target-index-1
            path.extend(segment);index=target;accepted=True;break
        if not accepted:return [],{'reason':'guide_connection_blocked','checks':checks}
    if goal[2] is not None and abs(wrap(goal[2]-path[-1][2]))>.001:
        end=(*path[-1][:2],float(goal[2]))
        if not valid(path[-1],end):return [],{'reason':'guide_final_yaw_blocked'}
        path.append(end)
    return path,{'reason':'clear','search_space':'sensor_grid_guidance_full_3d_verified',
                 'cost':sum(np.linalg.norm(np.asarray(b[:2])-a[:2])+.15*abs(wrap(b[2]-a[2])) for a,b in zip(path,path[1:])),
                 'expanded':0,'verified_shortcuts':shortcuts,'checks':checks}


def route_with_start_connectors(map_,grid,start,goal,clearance,valid,support_prior=None,
                                max_wall_s=4.,offsets=(0.,-.90,-1.20,-.60,.60,.90,1.20,.45,.30,.15,-.45,-.30,-.15),
                                allow_reverse=True):
    """Leave a turn-constrained start along its TRUE heading before turning.

    A current pose can be collision free while an in-place turn clips a desk.
    Rejecting that turn does not mean every view is unreachable. Each optional
    straight prefix AND every subsequent edge is independently 3-D checked.
    Predicted anchors never become a current-volume unknown-space exemption.
    """
    start=tuple(map(float,start));deadline=time.perf_counter()+max_wall_s;last={'reason':'no_verified_connector_route'}
    radii=(float(np.linalg.norm(map_.half_extents)),float(min(map_.half_extents)))
    for offset in offsets:
        if offset<0 and not allow_reverse:continue
        if time.perf_counter()>deadline:break
        anchor=(start[0]+offset*math.cos(start[2]),start[1]+offset*math.sin(start[2]),start[2])
        if offset and not valid(start,anchor):continue
        for radius in radii:
            if time.perf_counter()>deadline:break
            positions=guide_path(map_,grid,anchor,goal,clearance,support_prior,clearance_radius=radius)
            path,info=verify_guide(anchor,goal,positions,valid,allow_reverse=allow_reverse,max_wall_s=min(1.,max(.001,deadline-time.perf_counter())))
            last=dict(info,guide_radius_m=radius,start_connector_m=offset)
            if not path:continue
            if offset:path=[start]+path
            return path,last
    last['connector_budget_exhausted']=time.perf_counter()>deadline
    return [],last
