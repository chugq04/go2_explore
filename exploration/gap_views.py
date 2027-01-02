"""Inspect connected floor deficits from outside or across furniture.

Only proposes viewpoints. No geometry or predicted ray becomes a camera vote.
"""
import math
import numpy as np
from scipy import ndimage as ndi

from .guidance import route_with_start_connectors
from .search import wrap
from . import aisle


def floor_components(e, limit=8):
    """Split overhead and open floor, keeping small residuals and border cells."""
    if not e.boundary_trusted or e.camera_coverage is None:
        return []
    m, ledger = e.map, e.camera_coverage
    fine = np.argwhere((m.support_hits >= 3) & e.task() & ~e.grid['obstacle'])
    if not len(fine):
        return []
    xy = m.grid_to_world(fine)
    bins = np.floor(xy/ledger.resolution).astype(int)
    lo = bins.min(axis=0)
    ids = bins-lo
    shape = tuple(ids.max(axis=0)+1)
    covered = np.zeros(shape,bool)
    observed = np.array([k[:2] for k,v in ledger.floor_records.items()
                         if v >= ledger.required_frames],int).reshape(-1,2)-lo
    valid = ((observed>=0)&(observed<shape)).all(axis=1)
    covered[tuple(observed[valid].T)] = True
    missing = np.zeros(shape,bool)
    missing[tuple(ids.T)] = True
    missing &= ~covered
    roofs = np.zeros(shape,bool)
    roofs[tuple(ids[e.grid['overhead'][tuple(fine.T)]].T)] = True
    # Choose an actual support cell, never an interpolated roof or a bin centre
    # that may be on the far side of a thin leg.
    index = np.zeros(shape,int)
    index[tuple(ids.T)] = np.arange(len(ids))
    l,r,b,t = e.inferred_bounds if e.inferred_bounds is not None else e.cfg['task_bounds']
    center = np.array([(l+r)/2,(b+t)/2])
    result = []
    for overhead, mask in ((False,missing & ~roofs),(True,missing & roofs)):
        labels, n = ndi.label(mask)
        if not n:
            continue
        sizes = np.bincount(labels.ravel())[1:]
        depth = ndi.distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
        for group in np.argsort(-sizes)[:limit]:
            cells = np.argwhere(labels==group+1)
            points = xy[index[tuple(cells.T)]]
            radius = depth[tuple(cells.T)]*ledger.resolution
            distance = np.linalg.norm(points-center,axis=1)
            k = int(np.argmax(radius-.16*distance))
            # Size, depth and distance from the room centre are priorities,
            # never conditions that can exempt a deficit from the audit.
            priority = math.sqrt(len(cells))*(.5+radius[k])/(1.+.32*distance[k])
            result.append(dict(target=points[k].tolist(), radius_m=float(radius[k]),
                               cells=len(cells), overhead=overhead, priority=float(priority)))
    return sorted(result,key=lambda q:-q['priority'])[:limit]


def clear_ray(m, origin, endpoint):
    """Traverse every positive-length voxel interval, including the near field."""
    a = (np.asarray(origin)-m.origin)/m.resolution
    b = (np.asarray(endpoint)-m.origin)/m.resolution
    if (np.minimum(a,b)<0).any() or (np.maximum(a,b)>=m.shape).any():
        return False
    delta = b-a
    crossings = [[0.,1.]]
    for x,y,d in zip(a,b,delta):
        if abs(d)>1e-12:
            edges = np.arange(math.floor(min(x,y))+1,math.ceil(max(x,y)))
            crossings.append((edges-x)/d)
    times = np.unique(np.concatenate(crossings))
    centers = (times[1:]+times[:-1])*.5
    cells = np.floor(a+centers[:,None]*delta).astype(int)
    ix = tuple(cells.T)
    return bool(m._valid(cells).all() and not m.hits[ix].any() and m.free[ix].all())


def visible_floor(e, xy, yaw, target):
    m, ledger = e.map,e.camera_coverage
    c,s = math.cos(yaw),math.sin(yaw)
    rot = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    rig = e.camera_extrinsic
    origin = np.r_[xy,e.base_height] + rot @ rig[:3,3]
    endpoint = np.r_[target,m.ground_z]
    optical = (endpoint-origin) @ (rot @ rig[:3,:3])
    if optical[2] <= 0 or not ledger.min_range<=np.linalg.norm(optical)<=ledger.max_range:
        return False
    uv = optical[:2]/optical[2]
    if (uv<e.camera_fov_min).any() or (uv>e.camera_fov_max).any():
        return False
    return clear_ray(m,origin,endpoint)


def inspection_order(e,choices):
    """Retain measured arrival direction across a stationary camera sweep.

    Prefer a different departure among the same top six gap poses. A
    necessary return out of a dead end remains eligible. This screen does
    not replace the actual connector, reserve or live retrace checks.
    """
    ranked=sorted(choices,key=lambda p:-p[0])[:6]
    if (not e.cfg.get('local_navigation') or e.cfg.get('camera_route')!='adaptive'
            or not e.cfg.get('penalize_retrace') or not ranked):
        return ranked
    from .mission_progress import corridor_retrace
    fresh=[]
    retrace=[]
    for item in ranked:
        xy=item[1][:2]
        a=tuple(e.pose)
        yaw=math.atan2(xy[1]-a[1],xy[0]-a[0])
        path=[a,(*a[:2],yaw),(*xy,yaw)]
        (retrace if corridor_retrace(e,path) else fresh).append(item)
    e.selection_stats['gap_departures']=dict(retrace=len(retrace),other=len(fresh),
        reordered=bool(fresh and fresh[0] is not ranked[0]))
    return fresh+retrace


def inspection(e, clear):
    from .local_route import reserved_approach
    if e.now-e.began < 22.:
        return None
    gaps = floor_components(e)
    e.selection_stats['floor_components'] = gaps
    m = e.map
    choices = []
    memory = aisle.trail(e) if aisle.enabled(e) else None
    home = getattr(e,'_home_field',None)
    for gap in gaps:
        target = np.asarray(gap['target'])
        for angle in np.arange(24)*math.pi/12:
            u = np.array([math.cos(angle),math.sin(angle)])
            for distance in (1.65,2.3,3.,3.8,4.5):
                xy = target-distance*u
                cell = m.world_to_grid(xy)
                if not m._valid(cell) or clear[tuple(cell)] < m.radius+.12:
                    continue
                if not e.grid['supported'][tuple(cell)] or e.grid['overhead'][tuple(cell)]:
                    continue
                travel = math.dist(e.pose[:2],xy)
                if travel > 4.6 or travel < .25:
                    continue
                if any(e.now-q[3]<18 and math.dist(xy,q[:2])<.35 for q in e.failed):
                    continue
                if not visible_floor(e,xy,angle,target):
                    continue
                bearing = math.atan2(xy[1]-e.pose[1],xy[0]-e.pose[0])
                turn = abs(wrap(bearing-e.pose[2]))+abs(wrap(angle-bearing))
                remaining = home.estimate(xy) if home else math.dist(xy,e.start[:2])
                cost = 2.+(travel+.35*remaining)/e.cfg['speed_mps']+turn/e.cfg['yaw_speed_rps']
                if memory is not None:
                    heading=wrap(bearing)
                    path=[tuple(e.pose),(*e.pose[:2],heading),(*xy,heading),(*xy,wrap(angle))]
                    penalty=aisle.inspection_cost(e,path,memory)
                    if penalty is None or not aisle.open_leg(e,path):
                        continue
                    cost*=penalty
                choices.append((gap['priority']/cost,(*xy,wrap(angle)),gap))
    e.selection_stats['visible_floor_views'] = len(choices)
    if e.cfg.get('camera_route') and choices:
        from .visual_route import predict,target_keys,deficits
        choices=sorted(choices,key=lambda p:-p[0])[:64]
        views=predict(e,[goal for _,goal,_ in choices],stride=5)
        missing=deficits(e.camera_coverage,target_keys(e,set().union(*views)))
        def priority(item,view):
            score,goal,gap=item
            keys=view & missing.keys()
            floor=sum(z==-1 for x,y,z in keys)
            bonus=(len(keys)+floor)/70.
            return score*(1.+bonus)*(.95+.4*gap['overhead']),goal,gap
        choices=[priority(item,view) for item,view in zip(choices,views)]
    for score,goal,gap in inspection_order(e,choices):
        if not e.valid(goal,goal):
            continue
        path,info = route_with_start_connectors(m,e.grid,e.pose,goal,clear,e.valid,
            None if e.start_region is None else e.start_region.support,allow_reverse=False,max_wall_s=.35)
        if len(path)<2:
            continue
        if memory is not None and (aisle.inspection_cost(e,path,memory) is None or not aisle.open_leg(e,path)):
            continue
        path=reserved_approach(e,path,info)
        if not path:
            continue
        info.update(search_space='interior_camera_gap',gap=gap,score=score,
                    visible_floor_views=e.selection_stats['visible_floor_views'],component_inspection=True)
        return path,e._candidate_gain(goal[:2],goal[2]),info
    return None
