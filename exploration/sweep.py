"""Forward corridor sweeps selected from the current laser map, no floor plan.

Proposals are scored along a whole leg and at the next bend, not merely at
its endpoint. A proposal never authorizes motion: check the actual yaw change
and complete translation, including legs, support and unknown volume.
"""
import math
import numpy as np
from scipy import ndimage as ndi
from .search import wrap
from .guidance import verify_guide,route_with_start_connectors


def _inside(m, cells):
    return ((cells>=0)&(cells<np.asarray(m.shape[:2]))).all(axis=1)


def _leg(e, heading, clear, novelty, floor_gap, support, task):
    m=e.map;start=e.pose;u=np.array([math.cos(heading),math.sin(heading)])
    ds=.10;lengths=np.arange(ds,4.51,ds);xy=start[:2]+lengths[:,None]*u
    cells=m.world_to_grid(xy);inside=_inside(m,cells)
    cells=np.clip(cells,0,np.array(m.shape[:2])-1);ix=tuple(cells.T)
    allowed=inside & support[ix] & (clear[ix]>min(m.half_extents)+.045)
    if e.boundary_trusted:allowed &= task[ix]
    # This is only a centreline ranking estimate. Never cross a roof by
    # chaining a sequence of partial goals; the portal routine owns crossings.
    allowed &= ~e.grid['overhead'][ix]
    n=int(np.flatnonzero(~allowed)[0]) if not allowed.all() else len(cells)
    if n<4:return []
    turn=abs(wrap(heading-start[2]));min_leg=.4 if turn<.28 else .8
    turn_cost=turn/e.cfg['yaw_speed_rps'];out=[]
    fresh=np.minimum(1.,novelty[ix]/.80)
    # Do not end a leg pressed against a desk just to satisfy a sampling grid.
    # Prefer a pivot with longitudinal reserve and a visible side exit.
    for i in range(n-1,-1,-2):
        d=lengths[i]
        if d<min_leg:break
        if clear[ix][i]<m.radius+(.14 if e.cfg.get('home_shortcuts') else .07):continue
        if novelty[ix][i]<.42 and d<1.5:continue
        p=xy[i];side=np.array([-u[1],u[0]])
        side_xy=p+np.r_[-1.6,-1.2,-.8,-.4,.4,.8,1.2,1.6][:,None]*side
        side_ids=m.world_to_grid(side_xy);ok=_inside(m,side_ids)
        side_ix=tuple(np.clip(side_ids,0,np.array(m.shape[:2])-1).T)
        ok &= support[side_ix] & (clear[side_ix]>min(m.half_extents)+.08)
        branch=max(np.cumprod(ok[:4][::-1]).sum(),np.cumprod(ok[4:]).sum())/4.
        # Look at unvisited travel, repeat-ground holes near both shoulders,
        # execution cost and an exit. Never increase coverage from this score.
        value=(.18+fresh[:i+1]+.85*floor_gap[ix][:i+1]).sum()*ds
        score=(value+.32*branch)/(4.+turn_cost+d/e.cfg['speed_mps'])
        if e.cfg.get('penalize_retrace'):
            overlap=float((novelty[ix][:i+1]<.42).mean())
            score*=1.-.8*overlap
            if d<.85 and turn>.4:score*=.35
        if turn<.20:score*=1.42
        if turn>2.45:score*=.30
        if fresh[:i+1].mean()<.30:score*=.22
        out.append((float(score),float(d),tuple(p),float(heading),float(branch)))
    return out


def choose_sweep(e,clear,*,refine=False):
    """Choose one verified leg. The asynchronous worker chains its next leg."""
    m=e.map;start=tuple(e.pose);r=m.resolution
    support=e.grid['supported'] if e.start_region is None else e.grid['supported']|e.start_region.support
    task=e.task();traced=np.zeros(m.shape[:2],bool)
    trace=np.asarray(e.history)[:,1:3] if e.history else e.pose[None,:2]
    cells=m.world_to_grid(trace);traced[tuple(cells[_inside(m,cells)].T)]=True
    # The committed path discourages immediate backtracking. It is NOT evidence.
    if getattr(e,'_prefetch_anchor',None) is not None:
        rest=[e._physical_pose]+e.follower.path[e.follower.index:]
        for a,b in zip(rest,rest[1:]):
            points=np.linspace(a[:2],b[:2],1+int(math.dist(a[:2],b[:2])/r))
            ids=m.world_to_grid(points);traced[tuple(ids[_inside(m,ids)].T)]=True
    novelty=ndi.distance_transform_edt(~traced)*r
    gap=ndi.uniform_filter((task & (m.support_hits<3) & ~e.grid['obstacle']).astype(float),size=max(3,round(2.2/r)))
    axis=round(start[2]/(math.pi/2))*math.pi/2
    headings=[wrap(axis+k*math.pi/2) for k in (0,1,-1,2)]
    if abs(wrap(axis-start[2]))<.08:headings[0]=start[2]
    else:headings.append(start[2])
    if refine:
        # A nearly wall-parallel passage can be blocked along the exact
        # cardinal direction. Search small angular offsets before falling
        # back to a long lattice search or a stationary probe.
        headings=[wrap(base+sign*delta) for base in headings[:4]
                  for delta in (.08,.16,.24,.32) for sign in (-1,1)
                  if abs(wrap(base+sign*delta-start[2]))<2.25]
    items=[]
    for yaw in headings:items.extend(_leg(e,yaw,clear,novelty,gap,support,task))
    if not refine and e.cfg.get('global_home_field') and not any(abs(wrap(v[3]-start[2]))<.2 and v[1]>=.9 for v in items):
        # Oblique exits avoid a forced U-turn at the end of a wall-parallel leg.
        for delta in (.25,-.25,.50,-.50,.7854,-.7854):
            items.extend(_leg(e,wrap(start[2]+delta),clear,novelty,gap,support,task))
    if refine:
        items=[v for v in items if v[1]>=1.25]
    if not items:return None
    items.sort(reverse=True);stats=e.selection_stats;stats['sweep_proposals']=len(items)
    # Limit repeated checks on the same obstructed ray. A failed segment's
    # first blocked station bounds subsequent candidates on that heading.
    if e.cfg.get('camera_route'):
        from .visual_route import choose_route
        proposal=choose_route(e,items,novelty)
        if refine:
            if proposal is not None:
                proposal[2]['refined_heading']=True
            return proposal
        if proposal is not None:return proposal
    elif e.camera_coverage is not None:
        from .camera_gain import rank_legs
        items=rank_legs(e,items)
    allowed={};trials=0
    for score,d,xy,angle,branch in items:
        if trials>=12:break
        if d>allowed.get(angle,math.inf):continue
        if e.cfg.get('penalize_retrace') and (e.cfg.get('camera_route')=='glide' or abs(wrap(angle-start[2]))>2.35):
            from .mission_progress import corridor_retrace
            if corridor_retrace(e,[start,(*xy,angle)]):continue
        if any(e.now-t<15 and math.dist(xy,(x,y))<.45 for x,y,_,t in e.failed):continue
        if novelty[tuple(m.world_to_grid(xy))]<.48:continue
        trials+=1
        turn=(*start[:2],angle);target=(*xy,angle)
        if not e.valid(start,turn):allowed[angle]=0.;continue
        if not e.valid(turn,target):
            rejection=getattr(e,'last_rejection',{})
            fraction=rejection.get('details',{}).get('fraction',1.)
            allowed[angle]=d*fraction-.12;continue
        gain=e._candidate_gain(xy,angle)
        path=[start]+([turn] if abs(wrap(angle-start[2]))>1.e-10 else [])+[target]
        stats.update(status='SELECTED_SWEEP',sweep_checked=trials,searched_all=False)
        info=dict(reason='clear',search_space='forward_corridor',length_m=d,
                  verified_exit_score=branch,rank=score,travel_yaw=angle)
        return path,gain,info
    return None


def choose_portal(e,clear):
    """Prefer a useful fully verified through-edge over a partial roof goal."""
    from .portals import find_portals
    edges,stats=find_portals(e.map,e.grid,e.valid,max_checks=8,max_portals=6,max_wall_s=.32)
    e.selection_stats['portal_scan']={k:stats[k] for k in ('accepted','checked','rejected','truncated','critical_width_m')}
    def rank(edge):
        a,b=edge['entry'],edge['exit']
        approach=math.dist(e.pose[:2],a[:2]);heading=math.atan2(a[1]-e.pose[1],a[0]-e.pose[0])
        turn=abs(wrap(heading-e.pose[2]))+abs(wrap(a[2]-heading))
        home=getattr(e,'_home_field',None)
        remaining=home.estimate(b[:2]) if home is not None else math.dist(e.start[:2],b[:2])
        return approach/.25+edge['length_m']/.15+turn/e.cfg['yaw_speed_rps']+remaining/.25
    for item in sorted(edges,key=rank)[:3]:
        a,b=item['entry'],item['exit']
        if e.history and np.min(np.linalg.norm(np.asarray(e.history)[:,1:3]-b[:2],axis=1))<.55:continue
        if e.cfg.get('global_home_field'):
            from .home_field import pivot_safe
            if not pivot_safe(e,b):continue
        path,info=verify_guide(e.pose,a,[e.pose[:2],a[:2]],e.valid,allow_reverse=False)
        if not path:
            path,info=route_with_start_connectors(e.map,e.grid,e.pose,a,clear,e.valid,
                support_prior=None if e.start_region is None else e.start_region.support,
                allow_reverse=False,max_wall_s=.4)
        if not path or math.dist(path[-1][:2],a[:2])>1.e-7:continue
        if abs(wrap(path[-1][2]-a[2]))>1e-8:
            if not e.valid(path[-1],a):continue
            path.append(a)
        if not e.valid(path[-1],b):continue
        info.update(search_space='through_portal',portal=item,estimated_closed_cost_s=rank(item))
        e.selection_stats['status']='SELECTED_THROUGH_PORTAL'
        return path+[b],e._candidate_gain(b[:2],b[2]),info
    return None
