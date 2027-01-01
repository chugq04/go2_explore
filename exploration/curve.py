"""Low-speed circular fillets for two open, forward camera survey legs.

The original box union and straight/turn validator stay intact. An arc has
its own, stricter continuous outer bound including stopping and tracking
reserve. No start prior, interpolation, or current-body exemptions here.
"""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from .search import wrap

SPEED=.12
RATE=.18
RADIUS=SPEED/RATE
HORIZON=1.4
ZERO=(0.,0.,0.)
TILES='8853128674837362a8339b7c8f8bd879ab0568c08ce8972df232dcd2f80ce6a8'


def qualify(e):
    from .cruise import _digest
    raw=Path(__file__).with_name('corner_tiles.json').read_bytes()
    record=json.loads(raw)
    if (hashlib.sha256(raw).hexdigest()!=TILES or not record['validated']
            or e.map.profile!='general_fast' or e.cfg.get('allow_reverse')
            or e.cfg['planning_interpolation_m']!=0 or e.cfg['speed_mps']!=.5
            or e.cfg['yaw_speed_rps']!=.20 or not e.cfg.get('camera_coverage_enabled')
            or _digest(e.map.envelope.primitives)!=record['expanded_sha256']
            or _digest(e.map.envelope.raw)!=record['raw_sha256']):
        raise ValueError('Unqualified low-speed corner configuration')


def arc_pose(p,w,t):
    a=p[2]+w*t
    return (p[0]+SPEED/w*(math.sin(a)-math.sin(p[2])),
            p[1]+SPEED/w*(math.cos(p[2])-math.cos(a)),wrap(a))


def guard(e,p,w,duration):
    """Bound all intermediate translated and rotated boxes, including braking.

    A point of the full expanded body moves <= v + radius*|w| per second.
    Midpoint boxes grown by that bound times half the interval enclose the
    continuous motion. Also pad position and heading outside the original
    margins. The 2-D known-free mask requires every body-height voxel free.
    """
    if (abs(w)!=RATE or not np.isfinite([*p,w,duration]).all()
            or duration<0 or duration>10 or not e.boundary_trusted):
        return False
    m=e.map
    duration=max(HORIZON,duration)
    n=math.ceil(duration/.20)
    dt=duration/n
    t=(np.arange(n)+.5)*dt
    theta=p[2]+w*t
    c=np.cos(theta);s=np.sin(theta)
    xy=np.column_stack((p[0]+SPEED/w*(s-math.sin(p[2])),p[1]+SPEED/w*(math.cos(p[2])-c)))
    # 6cm extra tracking/stop reserve and 0.10rad heading allowance.
    step=(SPEED+m.radius*RATE)*dt/2
    pad=.06+2*m.radius*math.sin(.10/2)+step+1.e-8
    bounds=e.inferred_bounds
    if bounds is None or (xy[:,0].min()-pad<bounds[0] or xy[:,0].max()+pad>bounds[1]
                          or xy[:,1].min()-pad<bounds[2] or xy[:,1].max()+pad>bounds[3]):
        return False
    lo=m.world_to_grid(xy.min(axis=0)-m.radius-pad)
    hi=m.world_to_grid(xy.max(axis=0)+m.radius+pad)
    if not m._valid(lo) or not m._valid(hi):
        return False
    area=tuple(slice(a,b+1) for a,b in zip(lo,hi))
    g=e.grid
    # No active obstacle, roof, unknown height slice, or unsupported ground.
    bad=~g['known_free'][area] | g['overhead'][area] | ~g['supported'][area]
    if not bad.any():
        return True
    points=m.grid_to_world(np.argwhere(bad)+lo)
    dx=points[:,0,None]-xy[:,0]
    dy=points[:,1,None]-xy[:,1]
    proj=.5*m.resolution*(abs(c)+abs(s))
    hx,hy=m.half_extents
    return not ((abs(dx*c+dy*s)<=hx+pad+proj)&(abs(dy*c-dx*s)<=hy+pad+proj)).any()


def exit_path(p,target):
    angle=math.atan2(target[1]-p[1],target[0]-p[0])
    path=[tuple(p)]
    if abs(wrap(angle-p[2]))>1.e-10:
        path.append((*p[:2],angle))
    path.append((*target[:2],angle))
    return path


def candidate(e):
    r=e._prefetched_result
    f=e.follower
    if (not r or r.get('epoch')!=e._route_epoch or r.get('prefetch_anchor') is None
            or f.reason!='tracking' or f.index!=len(f.path)-1 or f.index<1
            or not e.boundary_trusted or e.last_plan_info.get('search_space')!='forward_corridor'
            or r['info'].get('search_space')!='forward_corridor' or len(r['path'])!=3):
        return None
    a,b,q=r['path']
    if (not np.allclose(a,e.goal,rtol=0,atol=1.e-7) or math.dist(a[:2],b[:2])>1.e-7
            or abs(wrap(q[2]-b[2]))>1.e-7 or math.dist(f.path[-2][:2],a[:2])<.8):
        return None
    angle=wrap(q[2]-a[2])
    if not .22<=abs(angle)<=1.75:
        return None
    trim=RADIUS*math.tan(abs(angle)/2)
    if math.dist(q[:2],a[:2])<trim+.65:
        return None
    return trim,math.copysign(RATE,angle),q


def internal_candidate(e):
    """Only transit pivots within a verified repair, never a view or portal."""
    f=e.follower
    i=f.index
    if (not e.cfg.get('local_navigation') or not e.boundary_trusted
            or e.last_plan_info.get('search_space')!='local_reconnection'
            or f.reason!='tracking' or i<1 or i+2>=len(f.path)):
        return None
    before,a,b,q=f.path[i-1:i+3]
    angle=wrap(b[2]-a[2])
    if (math.dist(before[:2],a[:2])<.8 or math.dist(a[:2],b[:2])>1.e-7
            or abs(wrap(q[2]-b[2]))>1.e-7 or not .22<=abs(angle)<=1.75):
        return None
    trim=RADIUS*math.tan(abs(angle)/2)
    if math.dist(q[:2],a[:2])<trim+.65:
        return None
    return trim,math.copysign(RATE,angle),q


class Corners:
    def __init__(self,e):
        qualify(e)
        self.active=None
        self.events=[]
        self.slow_since=None
        self.cool_until=-math.inf
        self.skipped=-1

    def reset(self):
        self.active=None
        self.slow_since=None

    def event(self,e,name,**kw):
        self.events.append(dict(t=e.now,event=name,pose=list(e.pose),**kw))

    def stop(self,e,reason):
        self.event(e,'stop',reason=reason)
        self.reset()
        self.cool_until=e.now+.9
        e._clear_active_path()
        return ZERO

    def run(self,e):
        from .aisle import open_leg
        f=e.follower
        f.brake_offset=0.
        inside=internal_candidate(e)
        option=inside or candidate(e)
        vertex=f.path[f.index] if inside else e.goal
        if self.active is not None:
            if (option is None or self.active['epoch']!=e._route_epoch
                    or self.active.get('internal',False)!=bool(inside)):
                return self.stop(e,'stale_preview')
            trim,w,q=option
            remaining=wrap(q[2]-e.pose[2])*math.copysign(1,w)
            elapsed=e.now-self.active['time']
            if (elapsed>10. or remaining<-.12 or
                    math.dist(e.pose[:2],arc_pose(self.active['pose'],w,elapsed)[:2])>.12):
                return self.stop(e,'tracking')
            if not guard(e,e.pose,w,max(0.,remaining/RATE)):
                return self.stop(e,'sweep_changed')
            if 'spline' in self.active:
                from .spline import turn_preview
                dt=e.now-self.active['last_t']
                measured=(math.dist(e.pose[:2],self.active['last_position'])/dt if dt>0. else SPEED)
                check=turn_preview(self.active['spline'],elapsed,e.pose,w,measured,
                                   max(HORIZON,remaining/RATE))
                self.active['checks'].append(check)
                self.active.update(last_t=e.now,last_position=tuple(e.pose[:2]))
                if not check['allowed']:
                    return self.stop(e,'spline_tracking')
            if remaining<=.045:
                # Reconnect from measured pose. Do not drive back to the
                # omitted vertex or silently promote a predicted observation.
                path=exit_path(e.pose,q)
                if abs(wrap(path[-1][2]-e.pose[2]))>.18 or not open_leg(e,path):
                    return self.stop(e,'exit_error')
                if inside:
                    from .local_route import reserve
                    # Realign to the outbound transit edge, keeping every
                    # later pivot and the original observation heading.
                    if abs(wrap(path[-1][2]-q[2]))>1.e-7:
                        path.append(tuple(q))
                    path.extend(f.path[f.index+3:])
                    if not reserve(e,path):
                        return self.stop(e,'local_exit_recheck')
                    f.set_path(path)
                    e._route_epoch+=1
                    e._prefetched_result=None
                else:
                    r=e._prefetched_result
                    info=dict(r['info'],fillet_exit=True,travel_yaw=path[-1][2])
                    result=dict(r,path=path,goal=path[-1],pose=list(e.pose),info=info)
                    if not e._apply_selection_result(result):
                        return self.stop(e,'exit_recheck')
                self.event(e,'exit',duration_s=elapsed)
                self.reset()
                self.cool_until=e.now+.9
                e._handoff_counts['accepted']+=1
                return None
            return (SPEED,0.,w)
        if option is None or self.skipped==e._route_epoch or e.now<self.cool_until:
            return None
        trim,w,q=option
        d=math.dist(e.pose[:2],vertex[:2])
        f.brake_offset=trim
        if d>trim+.05:
            return None
        if d<trim-.09 or abs(wrap(vertex[2]-e.pose[2]))>.12:
            self.skipped=e._route_epoch
            return None
        if self.slow_since is None or e.now-self.slow_since<.65:
            return None
        # Start only from a settled slow approach with no recent fast request.
        duration=wrap(q[2]-e.pose[2])/w
        end=arc_pose(e.pose,w,duration)
        path=exit_path(end,q)
        if not inside and e.cfg.get('camera_route') in ('glide','adaptive'):
            from .glide import near_home_detour
            from .residual_views import costly_departure
            if (near_home_detour(e,path,arrival=end,elapsed=duration)
                    or costly_departure(e,path,e._prefetched_result['info'],arrival=end,elapsed=duration)):
                self.skipped=e._route_epoch
                self.event(e,'fallback',turn_rad=duration*w,reason='defer_home_detour')
                return None
        if (duration<.8 or duration>9.8 or abs(wrap(path[-1][2]-q[2]))>.13
                or not guard(e,e.pose,w,duration) or not open_leg(e,path)
                or not all(e.valid(a,b) for a,b in zip(path,path[1:]))):
            self.skipped=e._route_epoch
            self.event(e,'fallback',turn_rad=duration*w)
            return None
        tracking={}
        diagnostics={}
        if e.cfg.get('local_navigation'):
            from .spline import turn_reference,defer_entry
            curve,reference=turn_reference(e.pose,w,duration)
            # A short delay still goes through the straight follower and
            # braking veto. Never wait for a different entry after passing it.
            if defer_entry(curve,e.pose,q,d-trim):
                return None
            checks=[]
            tracking=dict(spline=curve,checks=checks,last_t=e.now,last_position=tuple(e.pose[:2]))
            diagnostics=dict(spline=reference,tracking=checks)
        self.active=dict(epoch=e._route_epoch,time=e.now,pose=tuple(e.pose),internal=bool(inside),**tracking)
        self.event(e,'enter',omega=w,expected_s=duration,target=q,internal=bool(inside),**diagnostics)
        return (SPEED,0.,w)

    def command(self,e):
        f=e.follower
        cmd=self.run(e)
        if cmd is None:
            cmd=f.command(e.pose,e.valid,cruise_ok=lambda p:e.now>=self.cool_until and e._open_straight(p))
            if f.reason=='arrived' and e._prefetched_result is not None and e._consume_prefetch():
                f.brake_offset=0.
                if e.last_plan_info.get('lateral'):
                    return ZERO  # Dedicated side-step controller after settling.
                cmd=f.command(e.pose,e.valid,cruise_ok=lambda p:e.now>=self.cool_until and e._open_straight(p))
        if cmd==(.15,0.,0.):
            if self.slow_since is None:
                self.slow_since=e.now
        else:
            self.slow_since=None
        return cmd
