"""Find camera floor gaps on sensed support, never a scene or coverage prior."""
import math
import numpy as np
from scipy import ndimage as ndi
from .guidance import route_with_start_connectors
from .search import wrap


def floor_gap(e):
    if not e.boundary_trusted or e.inferred_bounds is None or e.camera_coverage is None:return None
    m=e.map;ledger=e.camera_coverage;l,r,b,t=e.inferred_bounds
    mask=(m.support_hits>=3)&~e.grid['obstacle']&~e.grid['overhead']
    ids=np.argwhere(mask);xy=m.grid_to_world(ids)
    inside=(abs(xy[:,0]-(l+r)/2)<.31*(r-l))&(abs(xy[:,1]-(b+t)/2)<.31*(t-b))
    if not inside.any():return None
    ids=ids[inside];xy=xy[inside]
    floor=np.array([k[:2] for k,n in ledger.records.items() if n>=ledger.required_frames and abs((k[2]+.5)*ledger.resolution-m.ground_z)<=.10]).reshape(-1,2)
    observed=np.zeros_like(mask);cells=m.world_to_grid((floor+.5)*ledger.resolution)
    cells=cells[((cells>=0)&(cells<mask.shape)).all(1)];observed[tuple(cells.T)]=True
    distance=ndi.distance_transform_edt(~observed)*m.resolution if len(cells) else np.full(mask.shape,5.)
    gap=distance[tuple(ids.T)];center=np.linalg.norm(xy-[(l+r)/2,(b+t)/2],axis=1)
    k=int(np.argmax(np.minimum(gap,2.)-.42*center))
    if gap[k]<.55:return None
    return dict(target=xy[k].tolist(),radius_m=float(gap[k]),unseen_samples=int((gap>.25).sum()))


def inspection(e,clear):
    gap=floor_gap(e);e.selection_stats['floor_gap']=gap
    if not gap or e.now-e.began<22:return None
    target=np.array(gap['target']);m=e.map;choices=[]
    for angle in np.arange(24)*math.pi/12:
        u=np.array([math.cos(angle),math.sin(angle)])
        for d in (1.9,2.6,3.3,4.):
            xy=target-d*u;cell=m.world_to_grid(xy)
            if not m._valid(cell) or clear[tuple(cell)]<m.radius+.08 or not e.grid['supported'][tuple(cell)]:continue
            if e.grid['overhead'][tuple(cell)]:continue
            if any(e.now-q[3]<18 and math.dist(xy,q[:2])<.35 for q in e.failed):continue
            # Optical axis aimed at the gap. Visibility is a prediction only.
            origin=np.r_[xy,e.base_height]+np.array([*u*.21,.11])
            ray=m.world_to_grid(np.linspace(origin,np.r_[target,m.ground_z],100)[2:-3])
            if ((ray<0)|(ray>=m.shape)).any() or m.hits[tuple(ray.T)].any():continue
            travel=math.dist(e.pose[:2],xy)
            if travel>4.6:continue
            bearing=math.atan2(xy[1]-e.pose[1],xy[0]-e.pose[0])
            turn=abs(wrap(bearing-e.pose[2]))+abs(wrap(angle-bearing))
            choices.append((travel+1.1*turn+.25*math.dist(xy,e.start[:2]),(*xy,wrap(angle))))
    for _,goal in sorted(choices)[:4]:
        if not e.valid(goal,goal):continue
        path,info=route_with_start_connectors(m,e.grid,e.pose,goal,clear,e.valid,
            None if e.start_region is None else e.start_region.support,allow_reverse=False,max_wall_s=.45)
        if len(path)<2:continue
        info.update(search_space='interior_camera_gap',gap=gap)
        return path,e._candidate_gain(goal[:2],goal[2]),info
    return None
