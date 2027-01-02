"""Short-lived ordering of untested camera poses for a stationary selector.

Only the worker carries this state. Neither visibility, occupancy, cost,
nor a rejected or accepted path is cached across measurements.
"""
import math
from dataclasses import dataclass, replace

import numpy as np

from . import aisle
from .search import wrap


def enabled(e):
    return (e.cfg.get('camera_route')=='adaptive' and e.cfg.get('local_navigation')
            and e.boundary_trusted and e.camera_coverage is not None)


def footprint(e,anchor):
    radius=math.ceil(2*e.map.radius/e.map.resolution)
    cell=e.map.world_to_grid(anchor[:2])
    lo=np.maximum(cell-radius,0)
    hi=np.minimum(cell+radius+1,e.map.shape[:2])
    area=np.s_[lo[0]:hi[0],lo[1]:hi[1]]
    return tuple(np.packbits(e.grid[name][area]).tobytes()
                 for name in ('obstacle','overhead','supported'))


@dataclass(frozen=True)
class Page:
    epoch:int
    mode:str
    anchor:tuple
    born:float
    revision:int
    neighbourhood:tuple
    pending:tuple=()

    @classmethod
    def start(cls,e):
        anchor=tuple(e.pose)
        return cls(e._route_epoch,e._selection_mode,anchor,e.now,e.map.revision,footprint(e,anchor))

    def current(self,e):
        return (self.epoch==e._route_epoch and self.mode==e._selection_mode
                and self.revision<=e.map.revision and 0.<=e.now-self.born<=8.
                and self.born>=getattr(e,'_moving_until',-math.inf)
                and math.dist(e.pose[:2],self.anchor[:2])<=.12
                and abs(wrap(e.pose[2]-self.anchor[2]))<=.12
                and self.neighbourhood==footprint(e,self.anchor))

    def after(self,ordered,checked):
        if 0<checked<len(ordered):
            return replace(self,pending=tuple((*p,yaw) for _,_,p,yaw in ordered[checked:]))


def possible(e,xy,yaw=None):
    """Cheap necessary screening for the remaining survey, never for return.

    Give a lattice endpoint the full goal tolerance and allow the follower
    to stop early. Ignore all intervening turns and acceleration. Near home,
    avoid searches which the live detour check would reject even at the
    closest point in that tolerance disk.
    """
    left=aisle.budget_left(e)
    tolerance=max(.16,e.cfg.get('deep_goal_tolerance_m',.12))
    reason=None
    if (left<=22. and math.dist(e.pose[:2],e.start[:2])<=1.75
            and math.dist(xy,e.start[:2])>math.dist(e.pose[:2],e.start[:2])+.06+tolerance):
        reason='late_outward'
    travel=max(0.,math.dist(xy,e.pose[:2])-tolerance-.12)/e.cfg['speed_mps']
    turn=0. if yaw is None else max(0.,abs(wrap(yaw-e.pose[2]))-.08-.12)/e.cfg['yaw_speed_rps']
    if max(travel,turn)>left:
        reason='time_lower_bound'
    if reason is None:
        return True
    stats=e.selection_stats['rejections']
    stats[reason]=stats.get(reason,0)+1
    return False


def remaining(e,page,xy):
    allowed=set(map(tuple,xy))
    return [(0.,None,np.array([x,y]),a) for x,y,a in page.pending
            if (x,y) in allowed and not e._preview_returns_to_committed_leg((x,y))
            and possible(e,(x,y),a)
            and not any(len(f)==4 and math.dist((x,y),f[:2])<.25
                        and abs(wrap(a-f[2]))<.20 and e.now-f[3]<8. for f in e.failed)]
