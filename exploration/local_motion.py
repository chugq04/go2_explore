"""Sensor-only, veto-only motion prediction in the FAST-LIO world frame.

A moving cluster is additional risk, never clearance. The normal voxel map,
the stopping sweeps and all camera obligations remain in force. Stale tracks
can expire here but cannot delete anything from the map.
"""
import math

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

ZERO = (0., 0., 0.)
NEIGHBOURS = np.indices((3,3,3)).reshape(3,-1).T-1


def changes(m, points, sensor):
    """Connected vertical structures appearing in repeatedly traversed space."""
    p = np.asarray(points)
    keep = (np.isfinite(p).all(1) & (p[:,2] > .085) & (p[:,2] < 1.95)
            & (np.linalg.norm(p[:,:2]-sensor[:2], axis=1) < 4.0))
    p = p[keep]
    ijk = m.world_to_grid(p)
    good = m._valid(ijk)
    p, ijk = p[good], ijk[good]
    key = tuple(ijk.T)
    # A previously occupied surface does not become novel when it is viewed
    # from a new angle. Require several independent free scans before a hit.
    novel = (m.free_scan_counts[key] >= 3) & (m.raw_hit_history[key] < 3)
    cells = ijk[novel,None,:]+NEIGHBOURS
    # Varying scan angle often lights up the neighbour of a known wall.
    # Do not call these returns moving. They still block the voxel map.
    near_static = (m.raw_hit_history[tuple(np.moveaxis(
        cells.clip(0,np.asarray(m.shape)-1),-1,0))] >= 3).any(axis=1)
    p = p[novel][~near_static]
    if len(p) < 6:
        return []
    xy = np.floor((p[:,:2]-sensor[:2]+4.1)/.105).astype(int)
    grid = np.zeros((80,80),bool)
    grid[tuple(xy.T)] = True
    ids = ndi.label(grid, structure=np.ones((3,3)))[0][tuple(xy.T)]
    result = []
    for i in np.flatnonzero(np.bincount(ids) >= 6):
        q = p[ids == i]
        span = np.ptp(q,axis=0)
        if span[2] < .34 or max(span[:2]) > .95 or q[:,2].min() > .65:
            continue
        centre = (q[:,:2].min(0)+q[:,:2].max(0))/2
        radius = max(.26, np.linalg.norm(span[:2])*.5+.09)
        result.append((centre, radius))
    return result


class Track:
    """Constant velocity Kalman filter with acceleration process noise."""
    def __init__(self, number, z, radius, t):
        self.number = number
        self.x = np.r_[z,0.,0.]
        self.P = np.diag([.0036,.0036,1.,1.])
        self.radius = radius
        self.start = z.copy()
        self.previous_detection = None
        self.detection = (t,z.copy())
        self.time = self.last = self.born = t
        self.count = 1
        self.moving = False

    def predict(self,t):
        dt = t-self.time
        F = np.eye(4)
        F[0,2] = F[1,3] = dt
        B = np.vstack((np.eye(2)*(.5*dt**2),np.eye(2)*dt))
        self.x = F@self.x
        self.P = F@self.P@F.T + B@B.T*1.44
        self.time = t

    def update(self,z,radius):
        K = np.linalg.solve(self.P[:2,:2]+np.eye(2)*.0025,self.P[:2,:]).T
        self.x += K@(z-self.x[:2])
        self.P -= K@self.P[:2,:]
        self.previous_detection = self.detection
        self.detection = (self.time,z.copy())
        self.last = self.time
        self.count += 1
        self.radius = max(radius,self.radius*.94)
        if (self.count >= 3 and np.linalg.norm(z-self.start) >= .105
                and .19 <= np.linalg.norm(self.x[2:]) <= 2.5):
            self.moving = True


class MotionGuard:
    def __init__(self):
        from .transient import TransientLayer
        self.layer = TransientLayer()
        self.tracks = []
        self.seq = self.frames = self.masked = 0
        self.last = None
        self.events = []
        self.hold_until = -math.inf
        self.restart = None
        self.blockers = []
        self.status = 'clear'
        self.counts = {}

    def observe(self,m,world,sensor,t):
        if self.last is not None and t <= self.last:
            return
        self.last = t
        self.frames += 1
        self.associate(changes(m,world,sensor), t)

    def associate(self,detections,t):
        self.tracks = [a for a in self.tracks if t-a.last <= .55]
        for a in self.tracks:
            a.predict(t)
        used = set()
        if detections and self.tracks:
            centres = np.array([z for z,_ in detections])
            cost = np.array([np.linalg.norm(centres-a.x[:2], axis=1) for a in self.tracks])
            limits = np.array([.14+2.*(t-a.last) for a in self.tracks])
            cost[cost>limits[:,None]] = 1e4
            for i,j in zip(*linear_sum_assignment(cost)):
                if cost[i,j] >= 1e4:
                    continue
                used.add(j)
                a = self.tracks[i]
                moving = a.moving
                a.update(*detections[j])
                if a.moving and not moving:
                    self.events.append(dict(t=t,event='moving',track=a.number,
                                            state=a.x.tolist()))
        for j,(z,r) in enumerate(detections):
            if j not in used:
                self.seq += 1
                self.tracks.append(Track(self.seq,z,r,t))

    def camera_mask(self,world,t):
        # Remove votes near changing surfaces, never project a ray through
        # them. The caller retains the withheld endpoints as obligations.
        keep = np.ones(len(world),bool)
        for a in self.tracks:
            dt = t-a.time
            if abs(dt) > .6:
                continue
            centre = a.x[:2]+a.x[2:]*dt
            keep &= np.linalg.norm(world[:,:2]-centre,axis=1) > a.radius+.15+abs(dt)*.6
        self.masked += int((~keep).sum())
        return keep

    def conflict(self,e,cmd):
        v,vy,w = cmd
        # Circumscribed 3-D envelope projection is deliberately conservative.
        # Include the approach to rest, sample interval and localization lag.
        times = np.arange(0.,1.81,.10)
        yaw = e.pose[2]
        if abs(w) < 1e-8:
            c,s=math.cos(yaw),math.sin(yaw)
            path = e.pose[:2] + times[:,None]*[v*c-vy*s,v*s+vy*c]
        else:
            angle = yaw+w*times
            path = e.pose[:2]+v/w*np.column_stack((
                np.sin(angle)-math.sin(yaw),math.cos(yaw)-np.cos(angle)))
        for a in self.tracks:
            if not a.moving:
                continue
            centre = a.x[:2]+times[:,None]*a.x[2:]
            speed = np.linalg.norm(a.x[2:])
            margin = (.07 + .11*times + .05*(math.hypot(v,vy)+speed)
                      + 2.*math.sqrt(max(0.,np.trace(a.P[:2,:2]))) + (a.time-a.last)*.5)
            distance = np.linalg.norm(path-centre,axis=1)
            if (distance <= e.map.radius + a.radius + margin).any():
                return a.number
        return None

    def filter(self,e,cmd,t,clock,home=None):
        result = tuple(cmd)
        state = 'clear'
        track = None
        # A new goal on the same bearing can still point into the last
        # obstruction. The measured corridor check survives route changes.
        if self.last is None or not (0 <= t-self.last <= .25 and -.02 <= clock-t <= .35):
            state,result = 'stale_stop',ZERO
        elif any(cmd):
            track = self.conflict(e,cmd)
            if track is not None:
                state,result = 'yield',ZERO
                if cmd[0] > .15 and cmd[1] == cmd[2] == 0. and t >= self.hold_until:
                    slow = (.15,0.,0.)
                    x,y,yaw = e.pose
                    d = .15*e.follower.horizon
                    end = (x+d*math.cos(yaw),y+d*math.sin(yaw),yaw)
                    if self.conflict(e,slow) is None and e.valid(e.pose,end):
                        state,result = 'slow',slow
                if state == 'yield':
                    self.hold_until = t+.55
                    # An encounter during a pivot can obstruct the outgoing
                    # leg. Count a blockage there only from the first attempted
                    # translation, not from time spent turning in place.
                    self.restart = (t if cmd[0] > 0. else None,float(e.pose[2]))
                    e._moving_until = t+2.8
        if state == 'clear' and t < self.hold_until:
            state,result = 'hold',ZERO
        if cmd[1] and self.restart is not None:
            # A side step cannot spend a pending forward restart proof.
            if state=='clear':state,result='recheck',ZERO
        if state == 'clear' and self.restart is not None and cmd[0]>0.:
            # A disappearing track is not a clear lane. Recheck more than
            # the minimum slow stop before walking into a possible cul-de-sac.
            since,heading = self.restart
            x,y,yaw = e.pose
            if since is not None and abs(math.remainder(yaw-heading,2*math.pi)) > .55:
                self.restart = None
            elif cmd[2]:
                # A forward arc cannot inherit a straight restart proof.
                # The ordinary motion veto below cancels the arc.
                state,result = 'recheck',ZERO
            else:
                if since is None:
                    since=t
                    self.restart=(t,float(yaw))
                end = (x+.72*math.cos(yaw),y+.72*math.sin(yaw),yaw)
                if e.valid(e.pose,end):
                    self.restart = None
                else:
                    state,result = 'recheck',ZERO
                    rejection = getattr(e,'last_rejection',None) or {}
                    voxel = rejection.get('details',{}).get('voxel')
                    if voxel is not None and (not self.blockers or
                            self.blockers[-1]['voxel']!=list(voxel)):
                        k = np.ravel_multi_index(voxel,e.map.shape)
                        proof = self.layer.pending.get(k)
                        self.blockers.append(dict(t=t,voxel=list(voxel),
                            reason=rejection.get('reason'),evidence=e.map.conflict_evidence([voxel])[0],
                            first_seen=e.map._hit_meta.get(int(k),{}).get('first_seen'),
                            tracked_counterframes=proof[3] if proof else None))
                    if t-since >= 3.5:
                        if home is not None:
                            home.obstructed(t)
                        elif getattr(e,'goal',None) is not None:
                            e.follower.reason = 'unsafe_swept_horizon'
                            if rejection.get('reason')=='occupied' and getattr(e,'camera_objective',None) is not None:
                                from .aisle import budget_left
                                # Do not spend the last turning opportunity on
                                # another stationary view of a blocked lane.
                                dx,dy=e.start[:2]-e.pose[:2]
                                turn=abs(math.remainder(math.atan2(dy,dx)-yaw,2*math.pi))
                                home_time=turn/e.follower.yaw_speed+math.hypot(dx,dy)/.15
                                if budget_left(e)<=home_time:
                                    e._blocked_return=True
                        state = 'reselect'
                        self.restart = None
        if (home is None and result[0]>0. and getattr(e,'goal',None) is not None
                and getattr(e,'start_region',None) is not None):
            from .local_route import guard_departure
            result=guard_departure(e,result)
            if result==ZERO:
                state='turnaround_stop'
        if state != self.status:
            self.events.append(dict(t=t,event=state,track=track,requested=list(cmd),
                                    issued=list(result),pose=e.pose.tolist()))
        self.status = state
        self.counts[state] = self.counts.get(state,0)+1
        if result != tuple(cmd):
            if cmd[1] and getattr(e,'last_plan_info',{}).get('lateral'):
                e.last_plan_info['lateral'].update(end_s=t,result='motion_veto')
            e.last_reason = 'local_'+state
            e.last_command = np.asarray(result)
            if e.corners is not None:
                # A veto interrupts the measured speed sequence. Restart
                # qualification and never resume a partly executed arc.
                if e.corners.active is not None:
                    e.corners.stop(e,'motion_veto')
                e.corners.slow_since = None
        return result

    def report(self):
        return dict(blockers=self.blockers,transient=self.layer.report(),scans=self.frames,clusters_started=self.seq,masked_camera_hits=self.masked,
                    decisions=self.counts,events=self.events)
