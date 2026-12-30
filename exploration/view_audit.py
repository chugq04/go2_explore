"""Exhaustive finite pose-lattice audit from ONLINE evidence only.

This slow audit belongs in a worker/offline diagnostic, not the live control
callback. Budget exhaustion is explicitly incomplete. Candidate poses rejected
as UNKNOWN or unsupported remain unresolved; they are never relabelled obstacles.
The pose lattice and swept edges are part of the declared conditional contract.
"""
import hashlib,heapq,math,time,json
from collections import deque
import numpy as np
from .observable_coverage import ViewAudit
from .search import wrap


def qualified_evidence_id(e):
    h=hashlib.sha256()
    for a in (e.map.hits>0,e.map.free>0,e.map.free_scan_counts>=3,
              e.map.raw_hit_history>=3,e.map.support_hits>0):
        h.update(np.packbits(a.ravel()).tobytes())
    h.update(np.asarray(e.inferred_bounds if e.inferred_bounds is not None else e.cfg.get('task_bounds') or [],'<f8').tobytes())
    if hasattr(e.map,'envelope'):h.update(e.map.envelope.primitives.astype('<f8').tobytes())
    h.update(json.dumps(dict(start=e.start.tolist(),known_start=e.cfg.get('known_start_region'),
        support_radius=e.cfg['support_radius_m'],planning_interpolation=e.cfg['planning_interpolation_m'],
        observation_height_band=e.cfg.get('view_height_band_m'),
        gain_rays_sha=hashlib.sha256(e.gain_rays.astype('<f8').tobytes()).hexdigest()),sort_keys=True).encode())
    return h.hexdigest()


def audit_reachable_views(e,contract,max_wall_s=30.):
    started=time.perf_counter();evidence=qualified_evidence_id(e)
    bounds=e.cfg.get('task_bounds') or e.inferred_bounds
    if bounds is None:raise ValueError('Cannot enumerate a task without an enclosing boundary')
    if contract.yaw_bins!=8:raise ValueError('Current swept lattice audit supports exactly eight headings')
    x=np.arange(bounds[0]+contract.pose_spacing_m/2,bounds[1],contract.pose_spacing_m)
    y=np.arange(bounds[2]+contract.pose_spacing_m/2,bounds[3],contract.pose_spacing_m)
    shape=(len(x),len(y),8)
    total=int(np.prod(shape));states=np.zeros(shape,np.uint8)
    # 1 safe, 2 known occupied, 3 outside task, 4 unknown, 5 unsupported, 0 unclassified
    counts=dict(safe=0,occupied=0,outside=0,unknown=0,unsupported=0,errors=0)
    def pose(key):i,j,h=key;return (float(x[i]),float(y[j]),wrap(h*math.pi/4))
    expired=lambda:time.perf_counter()-started>=max_wall_s
    for i in range(len(x)):
        for j in range(len(y)):
            for h in range(8):
                if expired():break
                p=pose((i,j,h))
                try:
                    good=e.valid(p,p)
                    reason='clear' if good else getattr(e,'last_rejection',{}).get('reason','unknown')
                    code={'clear':1,'occupied':2,'outside_task':3,'unknown':4,'unsupported':5}.get(reason,4)
                    states[i,j,h]=code
                except Exception:
                    counts['errors']+=1
            if expired():break
        if expired():break
    counts.update(safe=int((states==1).sum()),occupied=int((states==2).sum()),outside=int((states==3).sum()),
                  unknown=int((states==4).sum()),unsupported=int((states==5).sum()))
    enumeration=not (states==0).any()
    reached={};parents={};queue=[]
    # A collision-checked connection to the actual continuous robot pose is
    # required. Do not teleport/snap the state merely to obtain a component.
    if len(x) and len(y):
        i0=int(np.argmin(abs(x-e.pose[0])));j0=int(np.argmin(abs(y-e.pose[1])))
        for i in range(max(0,i0-1),min(len(x),i0+2)):
            for j in range(max(0,j0-1),min(len(y),j0+2)):
                for h in range(8):
                    k=(i,j,h)
                    if states[k]!=1 or expired():continue
                    p=pose(k)
                    delta=np.array(p[:2])-e.pose[:2];distance=np.linalg.norm(delta)
                    heading=e.pose[2] if distance<1e-8 else math.atan2(delta[1],delta[0])
                    if abs(wrap(heading-e.pose[2]))>math.pi/2:heading=wrap(heading+math.pi)
                    a=(float(e.pose[0]),float(e.pose[1]),heading);b=(p[0],p[1],heading)
                    if not (e.valid(e.pose,a) and e.valid(a,b) and e.valid(b,p)):continue
                    cost=distance+.15*(abs(wrap(heading-e.pose[2]))+abs(wrap(p[2]-heading)))
                    reached[k]=cost;parents[k]=None;heapq.heappush(queue,(cost,k))
    edge_checks=0
    while queue and not expired():
        cost,k=heapq.heappop(queue)
        if cost>reached[k]+1e-9:continue
        i,j,h=k;p=pose(k)
        dx,dy=int(round(math.cos(h*math.pi/4))),int(round(math.sin(h*math.pi/4)))
        choices=[((i+dx,j+dy,h),contract.pose_spacing_m*math.hypot(dx,dy)),
                 ((i-dx,j-dy,h),contract.pose_spacing_m*math.hypot(dx,dy)*1.2),
                 ((i,j,(h+1)%8),.15*math.pi/4),((i,j,(h-1)%8),.15*math.pi/4)]
        for q,step in choices:
            if not (0<=q[0]<len(x) and 0<=q[1]<len(y)) or states[q]!=1:continue
            ng=cost+step
            if ng>=reached.get(q,float('inf')):continue
            if expired():break
            edge_checks+=1
            if not e.valid(p,pose(q)):continue
            reached[q]=ng;parents[q]=k;heapq.heappush(queue,(ng,q))
    reach_complete=enumeration and not queue and not expired()
    gains=[]
    for k,cost in reached.items():
        if expired():break
        p=pose(k);gain=e._candidate_gain(p[:2],p[2])
        gains.append((gain/(2+cost/max(.05,e.cfg['speed_mps'])),gain,k,cost))
    gains.sort(reverse=True)
    best=max([g[1] for g in gains],default=0.)
    audit=ViewAudit(evidence_id=evidence,total_poses=total,known_safe_poses=counts['safe'],
        known_occupied_poses=counts['occupied'],outside_task_poses=counts['outside'],
        unknown_poses=counts['unknown'],unsupported_poses=counts['unsupported'],
        reachable_safe_poses=len(reached),scored_reachable_poses=len(gains),
        enumeration_complete=enumeration,reachability_complete=reach_complete,
        scoring_complete=len(gains)==len(reached),best_gain_m3=float(best),
        important_gain_count=sum(g[1]>=contract.gain_threshold_m3 for g in gains),
        search_budget_exhausted=expired(),unsafe_current_pose=not e.valid(e.pose,e.pose),
        failed_pose_checks=counts['errors'])
    selected=[]
    for score,gain,k,cost in gains[:12]:
        keys=[k]
        while parents[keys[-1]] is not None:keys.append(parents[keys[-1]])
        selected.append(dict(pose=pose(k),gain_m3=gain,score=score,cost=cost,
                             lattice_path=[pose(key) for key in reversed(keys)]))
    return audit,dict(candidates=selected,wall_s=time.perf_counter()-started,
                     edge_checks=edge_checks,states=states,origin_xy=(float(x[0]),float(y[0])) if len(x) and len(y) else None,
                     spacing_m=contract.pose_spacing_m,enumerated=int((states!=0).sum()))
