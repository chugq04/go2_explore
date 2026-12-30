"""Bound exploratory travel without issuing a coverage certificate."""
from collections import deque
import math

class MissionProgress:
    def __init__(self,cfg):
        self.cfg=cfg;self.anchor=None;self.distance=0.;self.history=deque();self.reason=None
        self.window_gain=None;self.window_retrace=None;self.visits={};self.repeated=0.

    def update(self,now,pose,count):
        if self.reason:return self.reason
        x,y=map(float,pose[:2]);point=(x,y)
        if self.anchor is None:self.anchor=point
        step=math.dist(point,self.anchor)
        if step>=.055:
            self.distance+=step;self.anchor=point
            cell=(math.floor(x/.35),math.floor(y/.35))
            if self.distance-self.visits.setdefault(cell,self.distance)>1.5:self.repeated+=step
        self.history.append((now,self.distance,count,self.repeated))
        while len(self.history)>1 and self.distance-self.history[1][1]>=4.:self.history.popleft()
        while len(self.history)>1 and now-self.history[1][0]>90:self.history.popleft()
        _,d,n,r=self.history[0];length=self.distance-d
        if length>=4.:
            self.window_gain=(count-n)/length;self.window_retrace=(self.repeated-r)/length
        if self.distance>=self.cfg.get('exploration_distance_limit_m',math.inf):self.reason='exploration_distance_budget'
        return self.reason

    def report(self):
        return dict(exploration_m=self.distance,repeated_m=self.repeated,confirmed_cells_per_m=self.window_gain,
                    repeated_fraction=self.window_retrace,trigger=self.reason)


def doubles_back(history,pose,path):
    """Reject an immediate U-turn down the same aisle, never used for home."""
    if len(history)<4:return False
    import numpy as np
    for a,b in zip(path,path[1:]):
        distance=math.dist(a[:2],b[:2])
        if distance<.05:continue
        angle=math.atan2(b[1]-a[1],b[0]-a[0])
        if abs(math.remainder(angle-pose[2],2*math.pi))<2.35:return False
        trail=np.asarray(history[-600:])[:,1:3]
        samples=np.linspace(a[:2],b[:2],12)[2:]
        nearest=np.linalg.norm(samples[:,None,:]-trail[None,:,:],axis=2).min(axis=1)
        return float((nearest<.75).mean())>=.6
    return False


def corridor_retrace(e,path,info=None):
    """Retain the incoming direction across observation-only yaw changes.

    Only the measured trace contributes overlap. A distant future anchor
    has no measured arrival yet, so defer the extra check to handoff.
    """
    if doubles_back(e.history,e.pose,path):
        return True
    if (e.cfg.get('camera_route') not in ('glide','adaptive') or len(e.history)<4
            or (info is not None and (info.get('search_space')!='forward_corridor'
                or info.get('survey_followup') or info.get('merged_straight')
                or info.get('portal')))):
        return False
    x,y=e.history[-1][1:3]
    if math.dist((x,y),e.pose[:2])>.20:
        return False
    for a,b in zip(path,path[1:]):
        d=math.dist(a[:2],b[:2])
        if d<.05:
            continue
        if d<.85:
            return False
        # Chord distance ignores the spin and centimetric stance jitter.
        for row in reversed(e.history[-600:]):
            dx,dy=x-row[1],y-row[2]
            if math.hypot(dx,dy)>=.60:
                return doubles_back(e.history,(x,y,math.atan2(dy,dx)),[a,b])
        break
    return False
