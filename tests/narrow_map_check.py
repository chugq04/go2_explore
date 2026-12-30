"""Offline only. OPENBLAS_NUM_THREADS=1 python -B tests/narrow_map_check.py
No scene, no robot motion, no modification of the saved maps. World coordinates
are in the respective FAST-LIO frames, not absolute MuJoCo furniture coordinates.
"""
from pathlib import Path
import sys,json,math,copy,hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import ndimage as ndi
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tests.audit_view_run import restore,plain
from exploration.portals import find_portals
from exploration.body_envelope import Margins
from exploration.cruise import CruiseEnvelope
from exploration.voxel import CheckResult
OUT=ROOT/'tests/narrow_map_results'
RUNS=['20261229_163848_870066','20261229_163320_683429','20261226_013126_268270']

def sha(a):return hashlib.sha256(np.ascontiguousarray(a,dtype='<f8').tobytes()).hexdigest()

def envelope(m,record,prefix):
    g=copy.copy(m);g.current_pose=None;g._support_cache=None
    env=CruiseEnvelope()
    if prefix!='cruise':
        raw=np.asarray(record[prefix+'raw'],float).reshape(-1,2,3)
        assert sha(raw)==record[prefix+'raw_sha256'] and record['margins']==vars(Margins())
        margin=Margins();r=np.linalg.norm(np.maximum(abs(raw[:,0,:2]),abs(raw[:,1,:2])),axis=1)
        xy=margin.tracking_xy+margin.localization_xy+margin.model_sampling_xy+2*r*np.sin(margin.yaw_radians/2)
        d=np.column_stack((xy,xy,np.full(len(xy),margin.vertical)))
        env.raw=raw;env.primitives=np.stack((raw[:,0]-d,raw[:,1]+d),axis=1)
        assert sha(env.primitives)==record[prefix+'expanded_sha256']
    g.profile=prefix or 'narrow_forward';g.envelope=env
    g.half_extents=np.max(np.abs(env.primitives[:,:,:2]),axis=(0,1));g.radius=np.linalg.norm(g.half_extents)
    g.robot_height=np.array([.06,env.primitives[:,1,2].max()]);return g

def fingerprint(m):
    h=hashlib.sha256()
    for v in (m.hits,m.free,m.raw_hit_history,m.free_scan_counts,m.support_hits,m.envelope.primitives):h.update(v.tobytes())
    return h.hexdigest()

def inside(p,b):return b[0]<=p[0]<=b[1] and b[2]<=p[1]<=b[3]

def local_windows(m,grid,bounds):
    # Grid-centred necessary-condition filter: translate the same full SAT
    # template by exact integer lattice displacements, then explicitly verify
    # any proposed clear segment using the original check_segment.
    labels,n=ndi.label(grid['overhead'],np.ones((3,3),bool));sizes=np.bincount(labels.ravel());sizes[0]=0
    ids=np.argsort(-sizes)[:2];mask=np.isin(labels,ids)&grid['overhead'];cells=np.argwhere(mask)
    xy=m.grid_to_world(cells);good=np.array([inside(p,bounds) for p in xy]);cells=cells[good];xy=xy[good]
    result={'roof_components_cells':sizes[ids].tolist(),'in_bounds_centres':len(xy),'directions':{}}
    for name,yaw,axis in [('+x',0.,0),('-x',math.pi,0),('+y',math.pi/2,1),('-y',-math.pi/2,1)]:
        anchor=np.array([200,200]);origin=m.grid_to_world(anchor)
        template=m.envelope_cells(*origin,yaw);template[:,:2]-=anchor
        raw=[];unknown=[];one=[];cleared=[]
        for i in range(0,len(cells),100):
            ix=cells[i:i+100,None,:]+template[None,:,:2];ix=(ix[:,:,0],ix[:,:,1],template[:,2]);hits=m.hits[ix]
            raw.extend((hits>0).sum(1));one.extend((hits==1).sum(1));unknown.extend(((hits==0)&(m.free[ix]==0)).sum(1));cleared.extend(((hits>0)&(m.active_hits[ix]==0)).sum(1))
        raw=np.array(raw);unknown=np.array(unknown);one=np.array(one);cleared=np.array(cleared)
        support=np.array([m._support_check(*p,yaw,m.ground_z,None).all() for p in xy])
        valid=(raw==0)&(unknown==0)&support
        s=dict(occupied=int((raw>0).sum()),single_only=int(((raw>0)&(raw==one)).sum()),retired_only=int(((raw>0)&(raw==cleared)).sum()),unknown_without_hit=int(((raw==0)&(unknown>0)).sum()),no_support_also=int((~support).sum()),support_only=int(((raw+unknown==0)&~support).sum()),clear_centres=int(valid.sum()),min_occupied=int(raw.min()),best_verified_m=0.)
        ok=np.zeros(mask.shape,bool);ok[tuple(cells[valid].T)]=True
        runs=[]
        for j,line in enumerate(ok.T if axis==0 else ok):
            cuts=np.flatnonzero(np.diff(np.r_[0,line,0])).reshape(-1,2)
            for a,b in cuts:
                if b-a<2:continue
                pair=np.array([[a,j],[b-1,j]])
                if axis:pair=pair[:,::-1]
                if name.startswith('-'):pair=pair[::-1]
                runs.append(((b-a-1)*m.resolution,pair))
        for length,pair in sorted(runs,key=lambda z:-z[0]):
            a,b=[(*p,yaw) for p in m.grid_to_world(pair)]
            if m.check_segment(a,b):s.update(best_verified_m=length,example=[a,b]);break
        result['directions'][name]=s
    return result

def swept_evidence(g,p,q):
    # Extrude every individual expanded primitive along its own +X axis.
    # For these straight axis-aligned translations this is the exact spatial
    # union over ALL intermediate poses, not a replacement permission gate.
    h=copy.copy(g);h.envelope=copy.copy(g.envelope);boxes=g.envelope.primitives.copy()
    boxes[:,1,0]+=math.dist(p[:2],q[:2]);h.envelope.primitives=boxes
    cells=h.envelope_cells(*p);ix=tuple(cells.T);hits=g.hits[ix];free=g.free_scan_counts[ix]
    active=g.active_hits[ix];repeat=(hits>=2);strong=(hits>=3)
    k=int(np.argmax(hits));cell=cells[k]
    return dict(total_cells=len(cells),hit_cells=int((hits>0).sum()),repeat_cells=int(repeat.sum()),
        strong_cells=int(strong.sum()),unknown_cells=int(((hits==0)&(free==0)).sum()),
        retired_cells=int(((hits>0)&(active==0)).sum()),max_hit_frames=int(hits[k]),
        strongest_voxel=cell,strongest_xyz=g.grid_to_world(cell),strongest_free_frames=int(free[k]))


def audit(run):
    e,a=restore(ROOT/'mapping_output'/run);m=e.map;before=fingerprint(m);assert m.resolution==.05 and e.boundary_trusted
    record=json.loads((ROOT/'exploration/narrow_tiles.json').read_text());assert record['validated']
    narrow,entry,cruise=[envelope(m,record,p) for p in ('','entry_workspace_','cruise')]
    # Strict union: even hits subsequently retired by cleanup still block.
    strict=np.maximum(m.hits,m.raw_hit_history);strict.setflags(write=False)
    for g in (narrow,entry,cruise):g.hits=strict;g.active_hits=m.hits
    grid=narrow.query_2d();bounds=e.inferred_bounds
    stage_counts={key:Counter() for key in ('entry','exit','narrow','narrow_open_ends')};rows=[];pending=[]
    def check(g,p,q):
        if not inside(p,bounds) or not inside(q,bounds):return CheckResult(False,'outside_task',{})
        return g.check_segment(p,q)
    support_examples=[]
    def validator(p,q):
        i=len(pending);stage=('entry','exit','narrow')[i];g=(entry,cruise,narrow)[i];r=check(g,p,q);stage_counts[stage][r.reason]+=1
        if r.reason=='unsupported' and len(support_examples)<5:
            x,y,yaw,_=r.details['pose'];fx,fy=g.foot_offsets;c,s=math.cos(yaw),math.sin(yaw)
            feet=np.array([[-fx,-fy],[-fx,fy],[fx,-fy],[fx,fy]])@np.array([[c,s],[-s,c]])+[x,y]
            feet=feet[r.details['feet']];stations=g.grid_to_world(np.argwhere(g.support_hits>0))
            nearest=[float(np.linalg.norm(stations-foot,axis=1).min()) for foot in feet]
            support_examples.append(dict(stage=stage,pose=r.details['pose'],feet_xy=feet,nearest_measured_floor_m=nearest))
        if stage=='narrow':
            row=dict(entry=p,exit=q,entry_gate=pending[0],exit_gate=pending[1],segment=r.reason)
            if pending==['clear','clear']:
                stage_counts['narrow_open_ends'][r.reason]+=1
                row['swept']=swept_evidence(g,p,q)
                if 'voxel' in r.details:
                    v=tuple(r.details['voxel']);row.update(voxel=v,xyz=m.grid_to_world(np.array(v)),raw_frames=int(m.raw_hit_history[v]),active=bool(m.hits[v]),free_frames=int(m.free_scan_counts[v]),ground_frames=int(m.support_hits[v[:2]]),fraction=r.details['fraction'])
                if 'feet' in r.details:row.update(feet=r.details['feet'],fraction=r.details['fraction'])
            rows.append(row);pending.clear()
        else:pending.append(r.reason)
        return r
    accepted,stats=find_portals(narrow,grid,validator,audit=True)
    assert not pending and len(rows)==stats['checked']
    open_rows=[r for r in rows if r['entry_gate']==r['exit_gate']=='clear'];hits=[r for r in open_rows if r['segment']=='occupied']
    cases={}
    for r in open_rows:
        key=r['segment']
        if key=='occupied':key='retired' if not r['active'] else 'single' if r['raw_frames']==1 else 'repeated'
        cases.setdefault(key,[]).append(r)
    detail=dict(run=run,narrow_sha=sha(narrow.envelope.primitives),entry_sha=sha(entry.envelope.primitives),exit_sha=sha(cruise.envelope.primitives),bounds=bounds,restored_profile=m.profile,retired_hit_cells=int(np.sum((strict>0)&(m.hits==0))),portal_stats=stats,gate_counts=stage_counts,both_ends_clear=len(open_rows),first_failure={k:len(v) for k,v in cases.items()},examples={k:sorted(v,key=lambda r:-r.get('raw_frames',0))[:2] for k,v in cases.items()},accepted=accepted,local_windows=local_windows(narrow,grid,bounds))
    detail['missing_support_examples']=support_examples
    detail['full_sweep_open_ends']=dict(
        any_repeated=sum(r['swept']['repeat_cells']>0 for r in open_rows),
        any_three_or_more=sum(r['swept']['strong_cells']>0 for r in open_rows),
        single_only=sum(r['swept']['max_hit_frames']==1 for r in open_rows),
        retired_only=sum(r['swept']['hit_cells']==r['swept']['retired_cells']>0 for r in open_rows),
        any_unknown=sum(r['swept']['unknown_cells']>0 for r in open_rows),
        no_hits=sum(not r['swept']['hit_cells'] for r in open_rows),
        single_first_with_later_repeated=sum(r['swept']['repeat_cells']>0 for r in hits if r['raw_frames']==1),
        best_by_hit_count=min(open_rows,key=lambda r:(r['swept']['hit_cells'],r['swept']['unknown_cells']),default=None))
    assert before==fingerprint(m);detail['unchanged_sha256']=before
    (OUT/(run+'.json')).write_text(json.dumps(detail,indent=2,default=plain)+'\n');print(run,len(rows),len(accepted),stage_counts,detail['first_failure'],detail['full_sweep_open_ends'],flush=True)
    return detail

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:reports=list(pool.map(audit,RUNS))
    (OUT/'report.json').write_text(json.dumps(reports,indent=2,default=plain)+'\n')
