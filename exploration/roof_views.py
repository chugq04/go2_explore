"""Conservative side inspections of remaining floor below measured overhead.

A visible low roof need not be a table. A useful camera sweep never grants
permission to translate beneath it. All predictions remain outside the ledger.
"""
import math
import numpy as np

from .search import wrap
from .visual_route import deficits, path_samples, predict, target_keys


def floor_gain(e,paths):
    """Count only missing, supported low-roof ground beyond the current view."""
    samples=[path_samples(path) for path in paths]
    poses=list(dict.fromkeys([paths[0][0]]+[p for points in samples for p in points]))
    views=dict(zip(poses,predict(e,poses)))
    floor={k for view in views.values() for k in view if k[2]==-1}
    floor.difference_update(views[paths[0][0]])
    missing=deficits(e.camera_coverage,target_keys(e,floor))
    roof=set()
    for key in missing:
        xy=(np.array(key[:2])+.5)*e.camera_coverage.resolution
        cell=e.map.world_to_grid(xy)
        if e.map._valid(cell) and e.grid['overhead'][tuple(cell)]:
            roof.add(key)
    return [len(set().union(*(views[p] for p in batch)) & roof) for batch in samples]


def propose(e):
    """Pick a lateral turn when many low-roof deficits are visible en route."""
    start=tuple(e.pose)
    paths=[[start,(*start[:2],wrap(start[2]+sign*angle))]
           for angle in (math.pi/3,math.pi/2) for sign in (-1,1)]
    options=[]
    for path,count in zip(paths,floor_gain(e,paths)):
        if count<32:
            continue
        turn=abs(wrap(path[-1][2]-start[2]))
        score=count/(2.+turn/e.cfg['yaw_speed_rps'])
        options.append((score,path,count))
    for score,path,count in sorted(options,key=lambda p:-p[0]):
        if e.valid(*path):
            e.selection_stats.update(status='SELECTED_ROOF_VIEW')
            return path,float(count),dict(search_space='interior_camera_gap',reason='clear',
                    roof_turn=True,predicted_low_roof_floor=count,score=score)
    return None


def still_useful(e,path):
    """Live pose and current floor votes can invalidate an earlier plan."""
    start=tuple(e.pose)
    if len(path)!=2 or math.dist(path[0][:2],path[-1][:2])>1e-7:
        return False
    current=[start,(*start[:2],path[-1][2])]
    return floor_gain(e,[current])[0]>=32 and e.valid(*current)
