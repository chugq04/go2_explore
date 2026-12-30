"""Row-end turns and an inter-row pass from the current MID-360 masks.

No reference trace, furniture identity or privileged waypoints. The rectangles
are *sampling hints only*, including holes closed by the image operator.
"""
import math
import numpy as np
from scipy import ndimage as ndi
from . import aisle
from .search import wrap


def _strips(e):
    """Measure the dominant extent of dense overhead returns."""
    m=e.map
    roof=e.grid['overhead']
    # Ignore sparse protrusions when estimating row edges. All original
    # returns, chairs, unobserved space and support remain in e.valid.
    n=max(1,round(.24/m.resolution))
    dense=ndi.uniform_filter(roof.astype(float),size=n)>.48
    regions,_=ndi.label(ndi.binary_closing(dense,iterations=max(1,n//2)))
    strips=[]
    for i,slices in enumerate(ndi.find_objects(regions),1):
        p=np.argwhere(regions[slices]==i)+[s.start for s in slices]
        if len(p)*m.resolution**2<1.1:
            continue
        xy=m.grid_to_world(p)
        lo,hi=np.percentile(xy,[2,98],axis=0)
        axis=int(np.argmax(hi-lo))
        width=(hi-lo)[1-axis]
        length=(hi-lo)[axis]
        if length>=2.6 and .50<width<2.45 and length>=2.*width:
            strips.append((axis,lo,hi))
    return strips


def rows(e,strips=None):
    """Locate overlapping long, dense overhead strips and their clear interval."""
    m=e.map
    if strips is None:strips=_strips(e)
    pairs=[]
    for axis,lo,hi in strips:
        k=1-axis
        for j,b,c in strips:
            if j!=axis or b[k]-hi[k]<2*min(m.half_extents)+.12:
                continue
            overlap=min(hi[axis],c[axis])-max(lo[axis],b[axis])
            if overlap<2.1:
                continue
            center=.5*(hi[k]+b[k])
            gap=b[k]-hi[k]
            if lo[k]<e.start[k]<c[k] or gap>3.:
                continue
            u=np.eye(2)[axis]*np.sign((lo[axis]+hi[axis]+b[axis]+c[axis])/4.-e.start[axis])
            v=np.eye(2)[k]*np.sign(center-e.start[k])
            if not np.any(u):continue
            ends=[p@u for p in (lo,hi,b,c)]
            pairs.append((overlap,(u,v,min(ends),max(ends),center*v[k],gap)))
    return max(pairs,key=lambda pair:pair[0])[1] if pairs else None


def approaching_gap(e):
    """Request a preview before passing a possible transverse opening."""
    if (not e.cfg.get('row_sweeps') or not e.boundary_trusted or e.goal is None
            or e.last_plan_info.get('search_space')!='forward_corridor'
            or e.last_plan_info.get('survey_exit') or e.follower.index<1
            or e.follower.index!=len(e.follower.path)-1):
        return False
    if e.last_plan_info.get('row_pass',{}).get('stage') in ('connector','edge_probe'):
        return True
    # A coarse approach cue only. Avoid segmenting the map on control ticks.
    d=e.goal[:2]-e.start[:2]
    tangent=np.array([math.cos(e.goal[2]),math.sin(e.goal[2])])
    return abs(d@[-tangent[1],tangent[0]])>3. and d@tangent>1.5


def refresh_probe(e,info):
    """A single-strip probe earns a fresh scan before passing the opening.

    A generic long preview may predate the first view of the second strip.
    Drop only these speculative results. A verified crossing, committed
    observation or a selection starting from the actual station is unaffected.
    """
    if (not e.cfg.get('row_sweeps') or not e.boundary_trusted or e.goal is None
            or info.get('search_space')!='forward_corridor'
            or any(info.get(k) for k in ('row_pass','portal','survey_exit','survey_followup'))
            or aisle.budget_left(e)<=45.):
        return False
    if e.last_plan_info.get('row_pass',{}).get('stage') in ('edge_probe','connector'):
        return True
    if not approaching_gap(e):return False
    pair=rows(e)
    if pair is None:return False
    u,v,lo,hi,center,gap=pair
    axis=np.array([math.cos(e.goal[2]),math.sin(e.goal[2])])
    # Check the actual route and the latest measured pair. An ordinary
    # forward leg can reach the same mouth without a row-planner label.
    return bool(axis@v>.90 and hi+.2<e.goal[:2]@u<hi+2.25
                and center-.9<e.goal[:2]@v<center+1.45)


def _cut(e,clear,pair):
    """Test the aisle centre before an overshooting preview vertex."""
    from copy import copy
    u,v,lo,hi,center,gap=pair
    f=e.follower
    if (getattr(e,'_prefetch_anchor',None) is None or not approaching_gap(e)
            or e.pose[:2]@u<hi+.2 or e.pose[:2]@v<center+.20):
        return None
    axis=np.array([math.cos(e.pose[2]),math.sin(e.pose[2])])
    if axis@v<.96:return None
    cut=(e.pose[:2]@v-center)/(axis@v)
    point=(*(e.pose[:2]-cut*axis),e.pose[2])
    if ((np.asarray(point[:2])-e._physical_pose[:2])@axis<.55
            or math.dist(e.pose[:2],f.path[-2][:2])<cut+.8
            or not e.valid(point,point)):
        return None
    trial=copy(e)
    trial.pose=trial._prefetch_anchor=np.asarray(point)
    trial.follower=copy(f)
    trial.follower.path=f.path[:-1]+[point]
    proposal=_pass(trial,clear,pair)
    if proposal and len(proposal[0])==3:
        proposal[2].update(earlier_bend_m=float(cut),original_vertex=e.pose.tolist())
        e.pose=e._prefetch_anchor=trial.pose
        return proposal
    return None


def propose(e,clear):
    """Prefer a fresh lengthwise pass after rounding the outside of the rows."""
    if (not e.boundary_trusted or not e.grid['overhead'].any() or aisle.budget_left(e)<45.
            or e.last_plan_info.get('survey_exit') or e.last_plan_info.get('portal')):
        return None
    strips=_strips(e)
    pair=rows(e,strips)
    if pair is None:
        e.selection_stats['row_check']=dict(strips=len(strips),paired=False)
        return _single_end(e,clear,strips)
    u,v,lo,hi,center,gap=pair
    e.selection_stats['row_check']=dict(center=center,gap=gap,span=[lo,hi],
        along=float(e.pose[:2]@u),across=float(e.pose[:2]@v))
    return (_cut(e,clear,pair) or _align(e,clear,pair) or _pass(e,clear,pair)
            or _round_end(e,clear,pair) or _back_view(e,clear,pair)
            or (_single_end(e,clear,strips) if e.pose[:2]@v<center-1. else None))


def _single_end(e,clear,strips):
    """After an outward approach, look along one measured edge for more rows.

    Do not infer a second strip or a usable passage. Only consider a new
    observation with a complete stopping and turning area of its own.
    """
    from .home_field import pivot_safe
    from .residual_views import route_gains,useful
    if not e.last_plan_info.get('shallow_entry') or not strips:return None
    a=tuple(e.pose)
    heading=np.array([math.cos(a[2]),math.sin(a[2])])
    memory=aisle.trail(e)
    options=[]
    for axis,lo,hi in strips:
        k=1-axis
        if lo[k]<=e.start[k]<=hi[k]:continue
        u=np.eye(2)[axis]*np.sign(heading[axis])
        v=np.eye(2)[k]*np.sign((lo[k]+hi[k])/2.-e.start[k])
        end=max(hi@u,lo@u)
        outer=max(hi@v,lo@v)
        x=e.pose[:2]@u
        if (heading@u<.88 or not .55<x-end<1.65 or outer-e.pose[:2]@v<.85
                or outer-e.pose[:2]@v>3.):continue
        for offset in (1.,.8,.6,.4,.2,0.):
            for side in (x,end+1.05,end+.9):
                xy=side*u+(outer+offset)*v
                cell=e.map.world_to_grid(xy)
                if (not e.map._valid(cell) or clear[tuple(cell)]<e.map.radius+.12
                        or memory.query(xy)[0]<.75):continue
                h=math.atan2(xy[1]-a[1],xy[0]-a[0])
                if abs(wrap(h-a[2]))>1.72:continue
                b=(*xy,h)
                leg=[a,(*a[:2],h),b]
                if math.dist(a[:2],b[:2])<1.4 or not aisle.open_leg(e,leg):continue
                options.append((offset-2.*abs(x-side),leg))
    valid=[]
    for _,leg in sorted(options,key=lambda q:-q[0])[:8]:
        b=leg[-1]
        tail=(*(np.asarray(b[:2])+.15*e.follower.horizon*np.array([math.cos(b[2]),math.sin(b[2])])),b[2])
        if (aisle.open_leg(e,[b,tail]) and all(e.valid(p,q) for p,q in zip(leg,leg[1:]+[tail]))
                and pivot_safe(e,b)):
            valid.append(leg)
            if len(valid)>=2:break
    if not valid:return None
    for leg,hits in zip(valid,route_gains(e,a,valid)):
        if not useful(hits):continue
        n,floor,low,_=hits
        b=leg[-1]
        e.selection_stats.update(status='SELECTED_ROW_PROBE')
        return leg,float(n),dict(search_space='forward_corridor',reason='clear',travel_yaw=b[2],
            length_m=math.dist(a[:2],b[:2]),row_pass=dict(stage='edge_probe',
            estimated_gap_m=None,predicted_targets=n,floor=floor,low=low))
    return None


def _align(e,clear,pair):
    """Join the observed centre on the same tangent before the next fillet."""
    if e.last_plan_info.get('row_pass',{}).get('stage')!='edge_probe':
        return None
    from .residual_views import route_gains
    u,v,lo,hi,center,gap=pair
    a=tuple(e.pose)
    axis=np.array([math.cos(a[2]),math.sin(a[2])])
    if axis@v<.96 or e.pose[:2]@u<hi+.40:return None
    ahead=(center-e.pose[:2]@v)/(axis@v)
    if not .25<ahead<1.35:return None
    memory=aisle.trail(e)
    for extra in (0.,.12,-.12):
        d=ahead+extra
        if d<.25:continue
        xy=e.pose[:2]+d*axis
        b=(*xy,a[2])
        cell=e.map.world_to_grid(xy)
        if not e.map._valid(cell) or clear[tuple(cell)]<e.map.radius+.10:continue
        leg=[a,b]
        end=xy-1.5*u
        if (memory.query(end)[0]<.60 or not aisle.open_leg(e,leg) or not e.valid(a,b)
                or not aisle.pair_clear(e,leg,dict(end=end))):continue
        n,floor,low,_=next(iter(route_gains(e,a,[leg])))
        if not n:continue
        e.selection_stats.update(status='SELECTED_ROW_ALIGNMENT')
        return leg,float(n),dict(search_space='forward_corridor',reason='clear',travel_yaw=a[2],
            length_m=float(d),row_pass=dict(stage='connector',axis=u.tolist(),normal=v.tolist(),
            center=center,estimated_gap_m=gap,span=[lo,hi],predicted_targets=n,floor=floor,low=low))
    return None


def _pass(e,clear,pair):
    u,v,lo,hi,center,gap=pair
    a=tuple(e.pose)
    x,y=e.pose[:2]@u,e.pose[:2]@v
    if x<lo+.55 or y>center+.90:
        return None
    memory=aisle.trail(e)
    # Once a substantial portion of this aisle has actually been walked,
    # leave residual selection to the camera planner. Never count predictions.
    trace=np.asarray(e.history)[:,1:3] if e.history else np.empty((0,2))
    mid=(np.abs(trace@v-center)<.48)&(trace@u<hi-.65)&(trace@u>lo+.3)
    if mid.any() and (trace[mid]@u).min()<x-.7:
        return None
    approach=x>hi+.20 and y<center-.6
    crossing=abs(y-center)<=.90
    if not approach and not crossing:
        return None
    stage='connector' if approach else 'middle'
    options=[]
    from .home_field import pivot_safe
    from .residual_views import route_gains
    # One new segment at a time. Preserve the forward-only yaw primitive
    # required by Corners and leave every previous segment intact.
    if approach:
        targets=[xx*u+(center+shift)*v for xx in (x,hi+.95,hi+1.15,hi+.8)
                 for shift in (0.,.12,-.12,.23,-.23)]
        heading=math.atan2(v[1],v[0])
    else:
        ends=[lo-.75,lo-.55,lo-.95,x-4.5,x-3.5,x-2.5,x-1.5]
        targets=[xx*u+(center+shift)*v for xx in ends if lo-1.1<=xx<x-.85
                 for shift in (0.,y-center,.14,-.14,.25,-.25)]
        heading=math.atan2(-u[1],-u[0])
    for xy in targets:
        d=float(np.linalg.norm(xy-e.pose[:2]))
        if d<.85 or d>5.0 or memory.query(xy)[0]<.60:
            continue
        cell=e.map.world_to_grid(xy)
        if not e.map._valid(cell) or clear[tuple(cell)]<e.map.radius+.10:
            continue
        h=math.atan2(xy[1]-a[1],xy[0]-a[0])
        turn=abs(wrap(h-a[2]))
        if abs(wrap(h-heading))>.29 or turn>1.86:
            continue
        if turn<1.e-7:h=a[2]
        p=(*a[:2],h)
        b=(*xy,h)
        leg=[a,b] if h==a[2] else [a,p,b]
        tail=(*(xy+.15*e.follower.horizon*np.array([math.cos(h),math.sin(h)])),h)
        if not aisle.open_leg(e,leg+[tail]) or aisle.path_stats(leg,memory)[1]>.30:
            continue
        useful_span=d if not approach else 0.
        score=useful_span-1.8*abs(xy@v-center)-2.*abs(wrap(h-heading))-.45*turn
        options.append((score,leg,tail))
    valid=[]
    for score,leg,tail in sorted(options,key=lambda q:-q[0])[:14]:
        b=leg[-1]
        if not all(e.valid(p,q) for p,q in zip(leg,leg[1:]+[tail])):
            continue
        if approach:
            angle=math.atan2(-u[1],-u[0])
            pivot=(*b[:2],angle)
            end=(*(np.asarray(b[:2])-1.5*u),angle)
            if (not aisle.open_leg(e,[pivot,end]) or memory.query(end[:2])[0]<.60
                    or not e.valid(b,pivot) or not e.valid(pivot,end)):
                continue
        elif not pivot_safe(e,b):
            continue
        valid.append(leg)
        if len(valid)>=3:break
    if not valid:return None
    for leg,(n,floor,low,_) in zip(valid,route_gains(e,a,valid)):
        if not n:continue
        b=leg[-1]
        e.selection_stats.update(status='SELECTED_ROW_PASS')
        return leg,float(n),dict(search_space='forward_corridor',reason='clear',travel_yaw=b[2],
             length_m=math.dist(a[:2],b[:2]),row_pass=dict(stage=stage,axis=u.tolist(),normal=v.tolist(),
             center=center,estimated_gap_m=gap,span=[lo,hi],predicted_targets=n,floor=floor,low=low))
    return None


def _round_end(e,clear,pair):
    """Turn out of the walked middle aisle toward the unsurveyed far side."""
    from .home_field import pivot_safe
    from .residual_views import route_gains,useful
    u,v,lo,hi,center,gap=pair
    a=tuple(e.pose)
    x,y=e.pose[:2]@u,e.pose[:2]@v
    continuing=e.last_plan_info.get('row_pass',{}).get('stage')=='near_probe'
    if (not lo-1.65<x<lo-.18 or (not continuing and abs(y-center)>.65)
            or aisle.budget_left(e)<66. or not e.history
            or (not continuing and np.array([math.cos(a[2]),math.sin(a[2])])@u>-.80)):
        return None
    trace=np.asarray(e.history)[:,1:3]
    along,across=trace@u,trace@v
    mid=along[(abs(across-center)<.55)&(along<hi)&(along>lo)]
    if len(mid)<2 or mid[0]-mid[-1]<.35*(hi-lo):return None
    # Estimate the far edge of the *observed* roof. Ignore the end caps
    # for this statistic only. All original voxels remain in every check.
    points=e.map.grid_to_world(np.argwhere(e.grid['overhead']))
    deeper,side=points@v,points@u
    inner=center+.5*gap
    edge=deeper[(side>lo+.3)&(side<hi-.3)&(deeper>inner)&(deeper<inner+2.45)]
    if not len(edge):return None
    far=float(np.percentile(edge,95))
    if (across>far+.3).any():return None
    memory=aisle.trail(e)
    choices=[]
    for inset in (1.12,1.,.86,.72):
        for offset in (.76,.66,.85,.97):
            xy=(lo-inset)*u+(far+offset)*v
            cell=e.map.world_to_grid(xy)
            if (not e.map._valid(cell) or clear[tuple(cell)]<e.map.radius+.08
                    or memory.query(xy)[0]<.85):continue
            yaw=math.atan2(xy[1]-a[1],xy[0]-a[0])
            angle=abs(wrap(yaw-a[2]))
            if continuing:
                if xy@v-y<.8 or angle>.35:continue
            elif not 1.05<angle<1.86:continue
            b=(*xy,yaw)
            path=[a,(*a[:2],yaw),b]
            if not aisle.open_leg(e,path) or aisle.path_stats(path,memory)[1]>.35:continue
            score=abs(angle-math.pi/2)+abs(offset-.76)+.3*abs(1.1-inset)-.2*clear[tuple(cell)]
            choices.append((score,path))
    valid=[]
    for _,path in sorted(choices,key=lambda q:q[0])[:10]:
        b=path[-1]
        # The side view is deferred until a fresh map is available. Require
        # a turn, a new baseline and both braking margins on this map too.
        onward=dict(end=(np.asarray(b[:2])+1.35*u).tolist())
        if (all(e.valid(p,q) for p,q in zip(path,path[1:]))
                and aisle.pair_clear(e,path,onward) and pivot_safe(e,b)):
            valid.append(path)
            if len(valid)==2:break
    stage='near_end'
    if not valid and not continuing:
        # A distant rear corner may still be occluded. Approach only a
        # separately safe observation station outside the roof. Prove its
        # braking tail, full turnaround and a return to the aisle now.
        stage='near_probe'
        for depth in (1.65,1.4,1.9,1.15):
            for inset in (1.04,.90,.76):
                xy=(lo-inset)*u+(center+depth)*v
                cell=e.map.world_to_grid(xy)
                if (not e.map._valid(cell) or clear[tuple(cell)]<e.map.radius+.08
                        or memory.query(xy)[0]<.75 or xy@v-y<.95):continue
                yaw=math.atan2(xy[1]-a[1],xy[0]-a[0])
                if not .95<abs(wrap(yaw-a[2]))<1.86:continue
                b=(*xy,yaw)
                path=[a,(*a[:2],yaw),b]
                if (aisle.open_leg(e,path) and aisle.path_stats(path,memory)[1]<=.35
                        and all(e.valid(p,q) for p,q in zip(path,path[1:]))
                        and pivot_safe(e,b) and aisle.pair_clear(e,path,dict(end=a[:2]))):
                    valid.append(path)
                    break
            if len(valid)>=2:break
    if not valid:return None
    for leg,hits in zip(valid,route_gains(e,a,valid)):
        if not useful(hits):continue
        n,floor,low,_=hits
        b=leg[-1]
        e.selection_stats.update(status='SELECTED_ROW_END')
        return leg,float(n),dict(search_space='forward_corridor',reason='clear',travel_yaw=b[2],
            length_m=math.dist(a[:2],b[:2]),row_pass=dict(stage=stage,axis=u.tolist(),normal=v.tolist(),
            center=center,estimated_gap_m=gap,span=[lo,hi],predicted_targets=n,floor=floor,low=low))
    return None


def _back_view(e,clear,pair):
    """Short inspection beyond the far strip, with a checked way back.

    Allow a bounded overlap on the short inspection spur. The longer side
    aisle should be offset from the incoming track. Each edge, including
    the forward-facing turn across the desks, is part of the nominal path.
    This remains an exploration view. It cannot initiate or end homing.
    """
    from .residual_views import route_gains,useful
    u,v,lo,hi,center,gap=pair
    x,y=e.pose[:2]@u,e.pose[:2]@v
    left=aisle.budget_left(e)
    if (not lo-1.65<x<lo+.55 or y<center+gap/2+1.15 or left<48.
            or not e.history or e.last_plan_info.get('row_pass',{}).get('stage')=='back_view'):
        return None
    trace=np.asarray(e.history)[:,1:3]
    along,across=trace@u,trace@v
    mid=along[(abs(across-center)<.55)&(along<hi)&(along>lo)]
    if not len(mid) or np.ptp(mid)<.55*(hi-lo):
        return None
    a=tuple(e.pose)
    memory=aisle.trail(e)
    toward=math.atan2(-v[1],-v[0])
    # Sample across a narrow back aisle. Distance transform only ranks
    # candidates. No pixel, including a filled hole, authorizes a sweep.
    choices=[]
    for depth in (1.05,.75,1.35,.5):
        for dy in (0.,.10,-.10,.20,-.20):
            far=(lo+depth)*u+(y+dy)*v
            length=math.dist(far,a[:2])
            if not .85<=length<=2.35 or memory.query(far)[0]<.75:continue
            h=math.atan2(far[1]-a[1],far[0]-a[0])
            if abs(wrap(h-a[2]))>1.85:continue
            for inset in (.6,.75,.9,1.05):
                join=(lo-inset)*u+y*v
                end=(lo-inset)*u+(e.start[:2]@v+1.1)*v
                ids=e.map.world_to_grid(np.array([far,join,end]))
                if not e.map._valid(ids).all():continue
                margins=clear[tuple(ids.T)]
                if min(margins)<e.map.radius+.04:continue
                back=math.atan2(join[1]-far[1],join[0]-far[0])
                leg=[a,(*a[:2],h),(*far,h),(*far,toward),(*far,back),
                     (*join,back),(*join,toward),(*end,toward)]
                if not aisle.open_leg(e,leg):continue
                dist,_,angle,_=aisle.path_stats(leg,memory)
                eta=5.+dist/.25+angle/.2
                if eta>left:continue
                repeat=aisle.path_stats(leg[-2:],memory)[1]
                cost=dist+.8*angle+1.5*repeat-2.*min(margins)+abs(dy)
                choices.append((cost,leg,eta,repeat))
    # Bound the trial count, reuse common edges, and reserve stopping room
    # even at the two intermediate turns.
    tested={}
    ranked=[]
    for cost,leg,eta,repeat in sorted(choices,key=lambda q:q[0]):
        if len(tested)>65 or len(ranked)>=4:break
        edges=list(zip(leg,leg[1:]))
        for p in leg[2::3]+[leg[-1]]:
            stop=(*(np.asarray(p[:2])+.15*e.follower.horizon*np.array([math.cos(p[2]),math.sin(p[2])])),p[2])
            edges.append((p,stop))
        for p,q in edges:
            if (p,q) not in tested:
                tested[p,q]=aisle.open_leg(e,[p,q]) and e.valid(p,q)
            if not tested[p,q]:break
        else:
            ranked.append((cost,leg,eta,repeat))
    if not ranked:return None
    results=[]
    for item,hits in zip(ranked,route_gains(e,a,[leg for _,leg,_,_ in ranked])):
        cost,leg,eta,repeat=item
        if not useful(hits):continue
        n,floor,low,weak=hits
        score=(n+2*floor+3*low+weak)/cost
        data=dict(stage='back_view',axis=u.tolist(),normal=v.tolist(),center=center,
            estimated_gap_m=gap,span=[lo,hi],predicted_targets=n,floor=floor,low=low,
            estimated_s=eta,side_overlap_m=repeat,inspection=list(leg[2]),join=list(leg[5]))
        results.append((score,leg,float(n),dict(search_space='row_inspection',row_pass=data)))
    if not results:return None
    e.selection_stats.update(status='SELECTED_BACK_VIEW')
    return max(results,key=lambda item:item[0])[1:]
