"""Predict camera return gain from the observed map, never scene geometry.

Unknown stops a prediction ray; only known first returns inside the calibrated
rectangular optical frustum are scored. This prediction creates no observations.
"""
import json,math
from pathlib import Path
import numpy as np


def predicted_returns(e,xy,yaw,stride=1):
    ledger=getattr(e,'camera_coverage',None)
    if ledger is None:return np.empty((0,3))
    T=np.asarray(e.camera_extrinsic)
    c,s=math.cos(yaw),math.sin(yaw)
    R=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    origin=np.r_[xy,e.base_height]+R@T[:3,3]
    directions=e.camera_gain_rays[::stride]@(R@T[:3,:3]).T
    steps=np.arange(.20,5.001,e.map.resolution*.45)
    xyz=origin+directions[:,None,:]*steps[None,:,None]
    ids=e.map.world_to_grid(xyz)
    inside=((ids>=0)&(ids<np.asarray(e.map.shape))).all(axis=-1)
    ids=np.clip(ids,0,np.asarray(e.map.shape)-1);ix=tuple(np.moveaxis(ids,-1,0))
    hit=e.map.hits[ix]>0;unknown=e.map.free[ix]==0
    stop=~inside|hit|unknown
    first=stop.argmax(axis=1);rows=np.arange(len(directions))
    good=stop.any(axis=1)&inside[rows,first]&hit[rows,first]
    points=xyz[rows[good],first[good]]
    if not len(points):return points
    # One reward per surface lattice cell, not per oversampled beam.
    cells=np.floor(points/ledger.resolution).astype(np.int64)
    _,indices=np.unique(cells,axis=0,return_index=True)
    return points[indices]


def predict_camera_gain(e,xy,yaw):
    if e.camera_coverage is None:return 0.
    if e.cfg.get('camera_route'):
        from .visual_route import predict,deficits,target_keys
        keys=predict(e,[(*xy,yaw)],stride=5)[0]
        return float(sum(deficits(e.camera_coverage,target_keys(e,keys)).values()))
    return e.camera_coverage.predict_gain(predicted_returns(e,xy,yaw))


def surface_union(ledger,points):
    """Unique deficit votes, grouped by contiguous visible surface cells."""
    cells=set(map(tuple,np.floor(points/ledger.resolution).astype(int)))
    remaining={k:ledger.required_frames-ledger.records.get(k,0) for k in cells
               if ledger.records.get(k,0)<ledger.required_frames}
    reward=0.;groups=0
    while remaining:
        key,vote=remaining.popitem();stack=[key];size=1;groups+=1
        while stack:
            x,y,z=stack.pop()
            for q in ((x+1,y,z),(x-1,y,z),(x,y+1,z),(x,y-1,z),(x,y,z+1),(x,y,z-1)):
                if q in remaining:
                    vote+=remaining.pop(q);size+=1;stack.append(q)
        reward+=vote*(.65+.35*min(1.,size/4.))
    return reward,groups


def rank_legs(e,items):
    # A bounded second leg is a ranking hypothesis only. No future pose
    # receives the physical pose exemption or a camera observation vote.
    ranked=[];per_yaw={};ledger=e.camera_coverage
    look=e.cfg.get('camera_lookahead',False)
    for score,d,xy,angle,branch in items:
        previous=per_yaw.setdefault(angle,[])
        if len(previous)>=3 or any(abs(d-q)<.65 for q in previous):continue
        previous.append(d)
        positions=np.linspace(e.pose[:2],xy,1+max(2,math.ceil(d/.8)))[1:]
        samples=np.vstack([predicted_returns(e,p,angle,5) for p in positions])
        reward=ledger.predict_gain(samples)
        extra=max(0.,math.dist(xy,e.start[:2])-math.dist(e.pose[:2],e.start[:2]))
        cost=3.+d/e.cfg['speed_mps']+abs(math.remainder(angle-e.pose[2],2*math.pi))/e.cfg['yaw_speed_rps']+.6*extra
        base=score*(1.+min(2.,reward/(12.*cost)))
        if e.cfg.get('home_shortcuts'):
            # Penalize the marginal detour relative to the straight home
            # lower bound, rather than repeatedly rewarding distant new cells.
            detour=max(0.,d+math.dist(xy,e.start[:2])-math.dist(e.pose[:2],e.start[:2]))
            if getattr(e,'_home_field',None) is not None:
                detour=max(0.,d+e._home_field.estimate(xy)-e._home_cost)
            elapsed=max(0.,e.now-(e.began or 0.))
            urgency=min(1.,elapsed/max(1.,e.cfg['max_duration_s']))**2
            base*=(1.+.12*branch)/(1.+urgency*.20*detour)
        ranked.append((base,d,xy,angle,branch,samples,cost))
    ranked.sort(key=lambda q:q[0],reverse=True)
    if not look:return [v[:5] for v in ranked]+items
    out=[]
    for base,d,xy,angle,branch,samples,cost in ranked[:5]:
        reward,groups=surface_union(ledger,samples)
        best=0.;home=e.start[:2];v=e.cfg['speed_mps'];w=e.cfg['yaw_speed_rps']
        for delta in (0.,math.pi/2,-math.pi/2):
            yaw=angle+delta;u=np.array([math.cos(yaw),math.sin(yaw)])
            segment=xy+np.arange(.1,1.51,.1)[:,None]*u
            ids=e.map.world_to_grid(segment)
            if ((ids<0)|(ids>=e.map.shape[:2])).any():continue
            ix=tuple(ids.T)
            if not e.grid['supported'][ix].all() or (e.grid['obstacle'][ix]|e.grid['overhead'][ix]).any():continue
            following=predicted_returns(e,segment[-1],yaw,5)
            union,_=surface_union(ledger,np.vstack((samples,following)))
            future_cost=1.5/v+abs(delta)/w+math.dist(segment[-1],home)/v
            best=max(best,max(0.,union-reward)/(cost+future_cost))
        # Smoothness: penalise yaw reversal and path overlap through the
        # existing sweep score. Home distance is a lower bound, not a path.
        merit=base*(1.+.3*min(1.,reward/(12*cost))+.25*min(1.,best/4.))
        merit/=1.+.06*max(0.,math.dist(xy,home)-math.dist(e.pose[:2],home))
        out.append((merit,d,xy,angle,branch))
    e.selection_stats['lookahead_candidates']=len(out)
    return sorted(out,reverse=True)+[v[:5] for v in ranked[5:]]+items


def optical_rays(width=640,height=480,fx=603.4664916992188,fy=602.9514770507812,
                 cx=317.9573974609375,cy=248.50979614257812):
    u,v=np.meshgrid(np.linspace(0,width-1,24),np.linspace(0,height-1,18))
    rays=np.column_stack(((u.ravel()-cx)/fx,(v.ravel()-cy)/fy,np.ones(u.size)))
    return rays/np.linalg.norm(rays,axis=1)[:,None]
