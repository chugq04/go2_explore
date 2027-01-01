"""Heading-lattice search and safe path following. No simulator dependencies."""
import heapq
import math
import time
import numpy as np


def wrap(angle):
    return (angle+math.pi) % (2*math.pi)-math.pi


def astar(start, goal, valid, resolution=.1, headings=8, max_expansions=40000,
          tolerance=.16,max_seconds=None,allow_reverse=True):
    """Hybrid SE(2) search with continuous, swept-checked motion primitives.

    The exact starting heading is retained; no in-place heading snap is required.
    Uniform headings, the exact start and requested goal heading are all available.
    XY bins merge search states only: every returned pose and parent edge remains
    the actual continuously reached pose, never an unchecked rounded cell centre.
    This is a bounded approximate search, not proof of global unreachability.
    """
    if headings<4 or resolution<=0:raise ValueError('Invalid search discretization')
    start=tuple(map(float,start));gx,gy,ga=goal
    if not valid(start,start):return [],{'reason':'unsafe_start','expanded':0}
    values=[wrap(i*2*math.pi/headings) for i in range(headings)]+[wrap(start[2])]
    if ga is not None:values.append(wrap(ga))
    angles=[]
    for a in sorted(values):
        if not angles or abs(wrap(a-angles[-1]))>1e-8:angles.append(a)
    h0=min(range(len(angles)),key=lambda h:abs(wrap(angles[h]-start[2])))
    bins=resolution*.5
    def key(p,h):return (int(round((p[0]-start[0])/bins)),int(round((p[1]-start[1])/bins)),h)
    def heuristic(p):return math.hypot(gx-p[0],gy-p[1])
    # Nodes are immutable. Replacing a best bin must not alter an older child's
    # parent geometry or create a path edge that was never collision-checked.
    nodes=[(start,h0,0.,None)]
    best={key(start,h0):0.};queue=[(heuristic(start),0.,0)]
    expanded=0;end=None
    deadline=float('inf') if max_seconds is None else time.perf_counter()+max_seconds
    while queue and expanded<max_expansions:
        if time.perf_counter()>deadline:break
        _,g,index=heapq.heappop(queue);p,h,_,parent=nodes[index]
        if g>best[key(p,h)]+1e-8:continue
        expanded+=1
        if heuristic(p)<=tolerance and (ga is None or abs(wrap(p[2]-ga))<.08):
            end=index;break
        dx,dy=resolution*math.cos(p[2]),resolution*math.sin(p[2])
        choices=[((p[0]+dx,p[1]+dy,p[2]),h,resolution)]
        if allow_reverse:choices.append(((p[0]-dx,p[1]-dy,p[2]),h,resolution*1.25))
        for nh in ((h+1)%len(angles),(h-1)%len(angles)):
            angle=angles[nh];turn=abs(wrap(angle-p[2]))
            choices.append(((p[0],p[1],angle),nh,.005+.12*turn/(math.pi/4)))
        for q,nh,cost in choices:
            ng=g+cost;k=key(q,nh)
            if ng>=best.get(k,float('inf')):continue
            if not valid(p,q):continue
            best[k]=ng;nodes.append((q,nh,ng,index));child=len(nodes)-1
            heapq.heappush(queue,(ng+heuristic(q),ng,child))
    if end is None:return [],{'reason':'no_safe_path' if not queue else 'search_budget','expanded':expanded,
                             'search_space':'hybrid_approximate'}
    path=[];cursor=end
    while cursor is not None:
        p,_,_,parent=nodes[cursor];path.append(p);cursor=parent
    return list(reversed(path)),{'reason':'clear','expanded':expanded,'cost':nodes[end][2],
                                'search_space':'hybrid_approximate'}


class PathFollower:
    """Conservative forward/reverse/turn primitives; no free-joint writes.

    Rechecks a velocity stopping horizon through `valid`. `valid` returns bool.
    Integration must enforce command age separately. Losing a path is a stop.
    """
    def __init__(self, speed=.18, yaw_speed=.30, horizon=.8,separate_turns=False,allow_reverse=False,
                 heading_tolerance=.12,turn_threshold=.18,turn_release=.06):
        self.speed,self.yaw_speed,self.horizon=speed,yaw_speed,horizon
        self.separate_turns=bool(separate_turns)
        self.allow_reverse=bool(allow_reverse)
        self.heading_tolerance=float(heading_tolerance)
        self.turn_threshold=float(turn_threshold);self.turn_release=float(turn_release)
        self.last_speed_mode='stopped'
        self.brake_offset=0.
        self.smooth_approach=False
        self.guard_slow_drift=False
        self.guard_pivot_rate=False
        self.final_position_limit=.12
        if not 0<self.turn_release<self.turn_threshold or self.heading_tolerance<=0:
            raise ValueError('Invalid heading hysteresis')
        self.path=[];self.index=0;self.reason='idle'
        self.refuge_index=None
        self.tight_pivots=()
        self.turning=False
        self._settling_index=None

    def set_path(self,path,*,refuge_index=None,tight_pivots=()):
        self.path=list(path);self.index=1 if len(path)>1 else 0
        self.refuge_index=refuge_index
        self.tight_pivots=tuple(tight_pivots)
        self.brake_offset=0.
        self._settling_index=None;self.turning=False
        self.reason='tracking' if len(path)>1 else 'idle'

    def command(self,pose,valid,cruise_ok=None):
        x,y,yaw=pose
        while self.index<len(self.path):
            tx,ty,ta=self.path[self.index]
            dist=math.hypot(tx-x,ty-y)
            previous=self.path[max(0,self.index-1)]
            segment_length=math.hypot(tx-previous[0],ty-previous[1])
            is_turn=segment_length<1e-7
            position_tolerance=min(.12,max(.035,segment_length*.35))
            # Ordinary arrival tolerance can end the approach short of the
            # measured turning site. Only tighten it on this particular leg.
            if self.index==self.refuge_index:
                position_tolerance=min(position_tolerance,.06)
            if self.index in self.tight_pivots:
                position_tolerance=min(position_tolerance,.04)
            if self.index==len(self.path)-1:position_tolerance=min(position_tolerance,self.final_position_limit)
            if not is_turn and dist<position_tolerance:self._settling_index=self.index
            settling=self._settling_index==self.index
            # Pure-turn primitives track yaw, not a stale centimetric XY point.
            # The independent swept safety checker still validates actual motion.
            if (is_turn or settling) and dist>.25:
                self.reason='path_tracking_deviation';return (0.,0.,0.)
            if (is_turn or settling) and abs(wrap(ta-yaw))<self.heading_tolerance:
                self.index+=1;self._settling_index=None;continue
            break
        if self.index>=len(self.path):self.reason='arrived';return (0.,0.,0.)
        tx,ty,ta=self.path[self.index];dist=math.hypot(tx-x,ty-y)
        previous=self.path[max(0,self.index-1)]
        is_turn=math.hypot(tx-previous[0],ty-previous[1])<1e-7
        if self._settling_index==self.index or is_turn:
            v=0.;w=float(np.clip(1.2*wrap(ta-yaw),-self.yaw_speed,self.yaw_speed))
        else:
            bearing=math.atan2(ty-y,tx-x);err=wrap(bearing-yaw)
            planned=np.array([tx-previous[0],ty-previous[1]])
            reverse=float(planned @ [math.cos(ta),math.sin(ta)])<0.
            if reverse and not self.allow_reverse:
                # Exploration must never oscillate by reversing to a stale local
                # target. Request a new forward-facing observation path instead.
                self.reason='reverse_primitive_requires_replan';return (0.,0.,0.)
            if reverse:err=wrap(err-math.pi)
            if not reverse and not self.allow_reverse and abs(err)>math.pi/2 and dist<.35:
                # A passed waypoint is not a request for a 180 degree spin.
                self.reason='path_tracking_deviation';return (0.,0.,0.)
            # Hysteresis avoids repeatedly starting/stopping the learned gait at
            # one angular threshold. Direction comes from the planned primitive,
            # not a noisy near-waypoint bearing that can flip forward/reverse.
            # A small off-axis miss near a goal amplifies the bearing error.
            # Only omit the correction if this ray enters the existing arrival
            # disk with reserve. Never enlarge the disk or skip a yaw goal.
            # In the final slow stopping horizon the bearing to a nearby
            # point is ill-conditioned. The closest point on the forward
            # segment must fall inside the same 75% arrival disk. The
            # follower still needs a measured arrival and a full live stop.
            intercept=(self.guard_slow_drift and self.separate_turns and cruise_ok is not None
                       and dist<.48 and 0.<math.cos(err)*dist<=.15*self.horizon)
            projected=(self.smooth_approach and not reverse and .12<=dist<.65
                       and (abs(err)<.55 or intercept) and abs(math.sin(err))*dist<.75*position_tolerance
                       and abs(wrap(yaw-ta))<self.heading_tolerance)
            if projected:err=0.
            threshold=self.turn_release if self.turning else self.turn_threshold
            if (self.guard_slow_drift and not reverse and not self.turning and dist>1.2
                    and self.last_speed_mode in ('approach','slow_guard')):
                # Slow beside clutter, a small yaw bias can accumulate over a
                # long merged leg. Correct before the remaining angle grows
                # too large to pivot. Do not chase an error already shrinking.
                ux,uy=planned/math.hypot(*planned)
                cross=(y-previous[1])*ux-(x-previous[0])*uy
                slope=math.sin(yaw)*ux-math.cos(yaw)*uy
                if abs(cross)>.08 and cross*slope>0. and abs(cross+.8*slope)>.10:
                    threshold=min(threshold,.065)
            self.turning=abs(err)>threshold
            w=float(np.clip(1.6*err,-self.yaw_speed,self.yaw_speed)) if self.turning else 0.
            # CTS has a low-speed deadband: small position errors must not request
            # arbitrarily tiny walking speeds. Plant feet at the arrival threshold.
            v=(self.speed if abs(err)<.22 else 0.)*(-1 if reverse else 1)
        if self.separate_turns and abs(w)>1e-8:v=0.
        if v>.15 and cruise_ok is not None:
            # Only the calibrated forward command on a long, open leg may
            # accelerate. Brake well ahead of the turn/portal, not inside it.
            if dist-self.brake_offset<.48 or abs(err)>.12 or not cruise_ok(pose):v=.15
        if v>.25:
            if cruise_ok is None or not self.separate_turns:v=.15
            elif dist-self.brake_offset<1.05 or abs(err)>.075:v=.25
            else:
                # Require the entire fast stop corridor, including lateral
                # tracking reserve. A failed fast screen never authorizes motion.
                c,s=math.cos(yaw),math.sin(yaw)
                for offset in (0.,-.045,.045):
                    a=(x-offset*s,y+offset*c,yaw)
                    b=(a[0]+.80*c,a[1]+.80*s,yaw)
                    if not valid(a,b):v=.25;break
                else:
                    self.last_speed_mode='fast';self.reason='tracking';return (.50,0.,0.)
        horizon=max(self.horizon,1.20) if v>.15 and cruise_ok is not None else self.horizon
        if self.separate_turns:
            # valid() already sweeps at <=.4 voxel translation/corner travel.
            # One full primitive includes the EXACT braking horizon endpoint.
            q=(x+v*horizon*math.cos(yaw),y+v*horizon*math.sin(yaw),wrap(yaw+w*horizon))
            if not valid(pose,q):
                if self.guard_pivot_rate and is_turn and v==0. and w:
                    # If the nominal rate projects past the pivot, try the
                    # rate that reaches the target over the *full* horizon.
                    # Never clip a sweep and keep the original command.
                    rate=wrap(ta-yaw)/horizon
                    if 0.<rate/w<1.:
                        end=(x,y,wrap(yaw+rate*horizon))
                        if valid(pose,end):
                            self.last_speed_mode='guarded_pivot'
                            self.reason='tracking'
                            return (0.,0.,rate)
                if v>.15 and cruise_ok is not None:
                    # A shorter, measured slow stopping sweep may remain safe.
                    # Never shorten the fast horizon while keeping fast speed.
                    slow=(x+.15*self.horizon*math.cos(yaw),y+.15*self.horizon*math.sin(yaw),yaw)
                    if valid(pose,slow):
                        self.last_speed_mode='slow_guard';self.reason='tracking';return (.15,0.,0.)
                self.last_speed_mode='blocked';self.reason='unsafe_swept_horizon';return (0.,0.,0.)
            self.last_speed_mode='cruise' if v>.15 else 'approach' if v else 'turn' if w else 'stopped'
            self.reason='tracking';return (v,0.,w)
        prev=pose
        for t in np.arange(.08,horizon+.04,.08):
            if abs(w)<1e-8:q=(x+v*t*math.cos(yaw),y+v*t*math.sin(yaw),yaw)
            else:q=(x+v/w*(math.sin(yaw+w*t)-math.sin(yaw)),y-v/w*(math.cos(yaw+w*t)-math.cos(yaw)),wrap(yaw+w*t))
            if not valid(prev,q):self.reason='unsafe_swept_horizon';return (0.,0.,0.)
            prev=q
        self.reason='tracking';return (v,0.,w)
