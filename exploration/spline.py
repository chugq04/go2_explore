"""Planar cubic B-spline proposals and time-indexed turning references.

Inputs are observed columns, an A* guide and estimated poses. Sampled
collisions steer the optimizer only. Motion authority remains with the
continuous primitive guards and the current 3-D map.
"""
import math
import time

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline
from scipy.optimize import minimize

from .glide import BYPASS_RESERVE_M

# Limits for a geometric reference, never additional CTS commands.
SPEED_LIMIT=.50
ACCEL_LIMIT=.40


def describe(curve,times):
    velocity=curve(times,nu=1)
    acceleration=curve(times,nu=2)
    speed=np.linalg.norm(velocity,axis=1)
    if np.min(speed)<1.e-6 or not np.isfinite(speed).all():
        raise ValueError('undefined spline tangent')
    curvature=(velocity[:,0]*acceleration[:,1]-velocity[:,1]*acceleration[:,0])/speed**3
    return dict(degree=curve.k,knots_s=curve.t.tolist(),control_xy_m=curve.c.tolist(),
                duration_s=float(curve.t[-1]),samples_s=times.tolist(),speed_mps=speed.tolist(),
                curvature_pm=curvature.tolist(),acceleration_mps2=np.linalg.norm(acceleration,axis=1).tolist())


def retime(curve):
    """Positive knot scaling bounds velocity and acceleration on every span."""
    def bound(order):
        derivative=curve.derivative(order)
        count=len(derivative.t)-derivative.k-1
        return float(np.max(np.linalg.norm(derivative.c[:count],axis=1)))
    speed,accel=bound(1),bound(2)
    factor=max(1.,speed/SPEED_LIMIT,math.sqrt(accel/ACCEL_LIMIT))
    timed=BSpline(curve.t*factor,curve.c,3,extrapolate=False)
    return timed,dict(speed_bound_mps=speed/factor,acceleration_bound_mps2=accel/factor**2)


def turn_reference(pose,omega,duration):
    """Interpolate a calibrated constant-rate turn with clamped velocities."""
    from .curve import SPEED,arc_pose
    times=np.linspace(0.,duration,max(4,math.ceil(duration/.40)+1))
    poses=np.array([arc_pose(pose,omega,t) for t in times])
    def tangent(angle):
        return [(1,SPEED*np.array([math.cos(angle),math.sin(angle)]))]
    curve=make_interp_spline(times,poses[:,:2],k=3,
                            bc_type=(tangent(poses[0,2]),tangent(poses[-1,2])))
    return curve,describe(curve,times)


def _spans(indices):
    """Contiguous blocked sample runs, including both endpoints."""
    if not len(indices):
        return []
    parts=np.split(indices,np.flatnonzero(np.diff(indices)>1)+1)
    return [(int(i[0]),int(i[-1])) for i in parts]


def _contacts(e,xy,tangents):
    """Padded tangent box against cell squares. Include all unknown columns.

    Projection onto the box axes may overestimate contact. A sampled miss
    proves nothing about a path between samples.
    """
    m=e.map
    g=e.grid
    hx,hy=m.half_extents
    hy+=BYPASS_RESERVE_M
    r=math.hypot(hx,hy)+m.resolution
    lo=m.world_to_grid(xy.min(axis=0)-r)
    hi=m.world_to_grid(xy.max(axis=0)+r)
    if not m._valid(lo) or not m._valid(hi):
        return None
    area=tuple(slice(a,b+1) for a,b in zip(lo,hi))
    bad=~g['known_free'][area] | ~g['supported'][area] | g['overhead'][area] | g['obstacle'][area]
    blocked=m.grid_to_world(np.argwhere(bad)+lo)
    contacts={}
    if not len(blocked):
        return contacts
    speed=np.linalg.norm(tangents,axis=1)
    if np.min(speed)<1.e-7:
        return None
    for i,(p,u) in enumerate(zip(xy,tangents/speed[:,None])):
        axes=np.array([u,[-u[1],u[0]]])
        widths=np.array([hx,hy])+.5*m.resolution*np.abs(u).sum()
        local=(blocked-p)@axes.T
        mask=(np.abs(local)<=widths).all(axis=1)
        if mask.any():
            contacts[i]=(axes,widths,local[mask])
    return contacts


def _rebound(xy,guide,contacts,resolution):
    """Push through the first box face toward the measured detour.

    For each contact, compute how far a translation toward the corresponding
    guide station must go to clear every currently overlapping square. New
    contacts (including changes of tangent) are detected on the next pass.
    """
    planes=[]
    for i,(axes,widths,local) in contacts.items():
        direction=guide[i]-xy[i]
        length=np.linalg.norm(direction)
        if length<1.e-6:
            continue
        direction/=length
        along=axes@direction
        exits=np.full_like(local,np.inf)
        np.divide(widths+local*np.sign(along),np.abs(along),out=exits,where=np.abs(along)>1.e-8)
        distance=float(exits.min(axis=1).max())+1.5*resolution
        planes.append((i,direction,float(xy[i]@direction)+distance))
    return planes


def _fit(basis,times,guide,controls,planes,deadline):
    """Bounded L-BFGS-B, fixed endpoints, analytic control gradients."""
    B=basis(times)
    velocity=basis(times,nu=1)
    accel=basis(times,nu=2)
    jerk=basis(times,nu=3)
    smooth=.22*accel.T@accel+.035*jerk.T@jerk
    if planes:
        indices,normals,offsets=zip(*planes)
        normals=np.array(normals)
        rows=B[list(indices)]
    def objective(x):
        if time.perf_counter()>=deadline:
            raise TimeoutError
        p=controls.copy()
        p[1:-1]=x.reshape(-1,2)
        err=B@p-guide
        grad=smooth@p
        loss=np.sum(grad*p)+np.sum(err**2)
        grad+=B.T@err
        for D,limit in ((velocity,SPEED_LIMIT),(accel,ACCEL_LIMIT)):
            values=D@p
            norm=np.linalg.norm(values,axis=1)
            excess=np.maximum(0.,norm-limit)
            loss+=2.*np.sum(excess**2)
            grad+=2.*D.T@(values*(excess/np.maximum(norm,1.e-8))[:,None])
        if planes:
            violation=np.maximum(0.,offsets-np.sum((rows@p)*normals,axis=1))
            loss+=75.*(violation@violation)
            grad-=75.*rows.T@(violation[:,None]*normals)
        return .5*loss,grad[1:-1].ravel()

    # Keep the search local to the guide's bounding rectangle.
    bounds=list(zip(guide.min(axis=0)-.35,guide.max(axis=0)+.35))*(len(controls)-2)
    result=minimize(objective,controls[1:-1].ravel(),method='L-BFGS-B',jac=True,
                    bounds=bounds,options=dict(maxiter=80,ftol=1.e-8))
    if not np.isfinite(result.x).all() or not np.isfinite(result.fun):
        raise ValueError('nonfinite spline solution')
    controls[1:-1]=result.x.reshape(-1,2)
    return dict(iterations=int(result.nit),cost=float(result.fun),converged=bool(result.success))


def detour(e,guide,deadline):
    """Fit a detour guided by A*, or return no new proposal."""
    stats=dict(passes=[],planes=0,reason='invalid_guide')
    if not math.isfinite(deadline) and deadline!=math.inf:
        return [],stats
    points=np.asarray(guide,float)
    if (points.ndim!=2 or points.shape[1]!=2 or len(points)<3
            or not np.isfinite(points).all()):
        return [],stats
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    length=arc[-1]
    if not .65<=length<=11. or np.min(np.diff(arc))<1.e-7:
        return [],stats
    duration=length/.35
    spans=max(3,math.ceil(length/.38))
    knots=np.r_[[0.]*3,np.linspace(0.,duration,spans+1),[duration]*3]
    n=spans+3
    basis=BSpline(knots,np.eye(n),3,extrapolate=False)
    times=np.linspace(0.,duration,1+math.ceil(2*length/e.map.resolution))
    anchor=np.column_stack([np.interp(times/duration*length,arc,a) for a in points.T])
    # Greville abscissae reproduce the blocked straight exactly.
    tau=np.array([np.mean(knots[i+1:i+4]) for i in range(n)])/duration
    controls=points[0]+tau[:,None]*(points[-1]-points[0])
    controls[-1]=points[-1]
    planes=[]
    try:
        for cycle in range(5):
            if time.perf_counter()>=deadline:
                raise TimeoutError
            xy=basis(times)@controls
            contacts=_contacts(e,xy,basis(times,nu=1)@controls)
            if contacts is None:
                stats['reason']='outside_grid_or_zero_tangent'
                return [],stats
            spans_s=[[float(times[a]),float(times[b])] for a,b in _spans(sorted(contacts))]
            step=dict(blocked_s=spans_s)
            stats['passes'].append(step)
            if not contacts and cycle:
                curve,bounds=retime(BSpline(knots,controls,3))
                samples=np.linspace(0.,curve.t[-1],1+math.ceil(length/.18))
                report=describe(curve,samples)
                if time.perf_counter()>=deadline:
                    raise TimeoutError
                stats.update(reason='proposed',reference=dict(report,**bounds))
                return curve(samples).tolist(),stats
            if 0 in contacts or len(times)-1 in contacts or cycle==4:
                stats['reason']='residual_contact'
                return [],stats
            planes.extend(_rebound(xy,anchor,contacts,e.map.resolution))
            stats['planes']=len(planes)
            step.update(_fit(basis,times,anchor,controls,planes,deadline))
    except TimeoutError:
        stats['reason']='time_budget'
    except (FloatingPointError,ValueError,np.linalg.LinAlgError):
        stats['reason']='numerical_failure'
    return [],stats


def turn_preview(curve,elapsed,pose,omega,measured_speed,checked_s):
    """Compare the one authorized turn against a time-aligned cubic reference.

    The entire remaining arc and braking extension are independently guarded.
    The preview can veto that command, never extend the validated horizon.
    """
    from .curve import arc_pose,HORIZON,SPEED
    from .search import wrap
    end=float(curve.t[-1])
    t=min(max(elapsed,0.),end)
    v,a=curve(t,nu=1),curve(t,nu=2)
    curvature=abs(v[0]*a[1]-v[1]*a[0])/np.linalg.norm(v)**3
    look_m=(.07+.8*min(.5,measured_speed))/(1.+.45*curvature)
    dt=min(max(0.,checked_s),HORIZON,end-t,look_m/SPEED)
    def error(q,station):
        tangent=curve(station,nu=1)
        yaw=math.atan2(tangent[1],tangent[0])
        dx,dy=q[:2]-curve(station)
        return float(dy*math.cos(yaw)-dx*math.sin(yaw)),wrap(q[2]-yaw)
    lateral,yaw=error(pose,t)
    ahead,heading=error(arc_pose(pose,omega,dt),t+dt)
    ok=max(abs(lateral),abs(ahead))<=.06 and max(abs(yaw),abs(heading))<=.10
    return dict(elapsed_s=elapsed,lookahead_s=dt,cross_m=lateral,yaw_rad=yaw,
                projected_cross_m=ahead,projected_yaw_rad=heading,allowed=bool(ok))


def defer_entry(curve,pose,goal,distance_left):
    """Wait one slow control step if it reduces outgoing line error."""
    from .search import wrap
    normal=np.array([-math.sin(goal[2]),math.cos(goal[2])])
    miss=float((curve(curve.t[-1])-goal[:2])@normal)
    step=.15*.10
    next_miss=miss+step*math.sin(wrap(pose[2]-goal[2]))
    return (distance_left>=step and abs(miss)>.035 and abs(next_miss)+.005<abs(miss))
