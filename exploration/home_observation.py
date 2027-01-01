"""One measured, reversible observation leg if low returns block home.

This module may request a better lidar baseline. Only the existing mapper
can change occupancy. The observation stop is never a return destination.
"""
import math
import time
import numpy as np

from .aisle import home_hits
from .adaptive_route import reserve as adaptive_reserve
from .gap_views import clear_ray
from .local_route import reserve
from .search import wrap


def unresolved(e):
    """Read raw metadata only on the live side, before snapshot pruning."""
    if (not e.cfg.get('local_navigation') or e.cfg.get('camera_route')!='adaptive'
            or not e.boundary_trusted or not e.map.outlier_cleanup
            or e.cfg.get('planning_interpolation_m')!=0. or e.follower.allow_reverse
            or e.now<getattr(e,'_moving_until',-math.inf)):
        return []
    hits=home_hits(e)
    if not len(hits):
        return []
    records=e.map.conflict_evidence(hits)
    for rec in records:
        if (not rec.get('metadata_available') or rec['frame_count']!=1
                or rec['prior_free_scans']<3 or not rec['floor_support']
                or rec['structure_size']>=3 or rec['cleared']
                or not e.map.ground_z+e.map.floor_tolerance<rec['centroid'][2]<e.map.ground_z+.15):
            return []
    return [tuple(map(int,hit)) for hit in hits]


def visible(e,end,cells):
    """Screen the proposed lidar view only. No counterevidence is inferred."""
    c,s=math.cos(end[2]),math.sin(end[2])
    dx,dy,dz=e.lidar_mount[:3,3]
    origin=np.array([end[0]+dx*c-dy*s,end[1]+dx*s+dy*c,e.base_height+dz])
    for target in e.map.grid_to_world(cells):
        ray=target-origin
        length=np.linalg.norm(ray)
        if (.10<length<=e.map.max_range and
                clear_ray(e.map,origin,target-.10*ray/length)):
            return True
    return False


def valid(e,path,cells):
    # Require a single in-place pivot, followed by a forward observation.
    if np.shape(path)!=(3,3) or not np.isfinite(path).all() or not cells:
        return False
    start,pivot,end=path
    distance=math.dist(end[:2],e.start[:2])
    return (math.dist(start[:2],pivot[:2])<1.e-8 and distance>=1.35
            and distance+.55<math.dist(start[:2],e.start[:2])
            and abs(wrap(start[2]-end[2]))<=1.75
            and visible(e,end,cells) and reserve(e,path) and adaptive_reserve(e,path))


def propose(e,cells,deadline):
    """Aim a single forward observation at a stand-off, not the obstacle."""
    start=tuple(e.pose)
    distance=math.dist(start[:2],e.start[:2])
    if not cells or not 2.<=distance<=e.map.max_range:
        return []
    direct=math.atan2(e.start[1]-start[1],e.start[0]-start[0])
    for stand in (1.45,1.85,2.35):
        if distance-stand<.6:
            continue
        for offset in (0.,.10,-.10,.20,-.20):
            if time.perf_counter()>=deadline:
                return []
            yaw=wrap(direct+offset)
            xy=np.asarray(start[:2])+(distance-stand)*np.array([math.cos(yaw),math.sin(yaw)])
            path=[start,(*start[:2],yaw),(*xy,yaw)]
            if valid(e,path,cells) and time.perf_counter()<deadline:
                return path
    return []
