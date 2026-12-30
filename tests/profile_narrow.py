"""Empirical narrow_forward calibration only, no ROS and no real narrow crossing.

From the project root, with the full original low_speed_straight_bounds archive:
OPENBLAS_NUM_THREADS=1 /home/chudy/miniconda3/envs/unitree-rl/bin/python -B tests/profile_narrow.py --workers 5

Uses fresh MuJoCo models, 34 analytic whole-primitive bounds at every 2ms tick.
Training cases produce only small fitted per-case slabs and checks, no stored
raw traces. The independent test cases execute AFTER the fit has been frozen.
The fixed entry workspace is relative to the stopped base at normalization
START, not a moving body. Wide preambles are not narrow motion permissions.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib,json,math
from pathlib import Path
import sys
import numpy as np
import mujoco as mj

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from run_office import load
from locomotion import Locomotion
from test_body_envelope import bounds
from narrow_entry_feasibility import Union
from profile_cruise import axes,expand,merge,sha
from exploration.cruise import CruiseEnvelope
from exploration.body_envelope import BodyEnvelope
from exploration.narrow_controller import Normalizer,narrow_command,step_narrow

OUT=ROOT/'tests/narrow_results'
TARGET=ROOT/'exploration/narrow_tiles.json'
DATA='tests/body_envelope_results/profile_data.npz'
FILES=['scene.xml','office.xml','robot/go2.xml','robot/sensors.xml','locomotion.py',
       'locomotion_assets/go2_cts_150k.npz','run_office.py','exploration/body_envelope.py',
       'exploration/cruise.py','exploration/cruise_tiles.json','exploration/narrow_controller.py',
       'tests/test_body_envelope.py','tests/narrow_entry_feasibility.py','tests/profile_cruise.py',
       'tests/profile_narrow.py',DATA]
DT=.002
GUARD=.006
ENTRY_GUARD=.016
# Each case: start x,y,yaw; wide pure requests (seconds,vx,vy,wz); stop duration;
# then segments (seconds, yaw reference RELATIVE TO RE-MEASURED ENTRY, or None
# for a stop). The feedback estimate is the simulated base yaw, not a LIO claim.
TRAIN={
 'home':((-2.60,0.,0.),[],1.,[(10.,0.)]),
 'left':((-2.61,0.,-.7),[(4.,0.,0.,.2)],1.,[(3.,.05),(3.,-.045),(4.,0.)]),
 'right':((-2.59,0.,.7),[(4.,0.,0.,-.2)],1.,[(3.,-.05),(4.,.045),(3.,0.)]),
 'after_fast':((-2.72,-.17,0.),[(2.98,.25,0.,0.)],1.28,[(4.08,0.),(1.27,None),(4.47,.025)]),
 'side_left':((-2.60,-.21,0.),[(1.76,0.,.15,0.)],1.16,[(3.02,-.04),(3.64,.03),(3.24,-.01)]),
 'side_right':((-2.64,.16,0.),[(1.91,0.,-.15,0.)],1.07,[(4.41,.04),(1.36,None),(4.57,-.02)]),
 'fast_left':((-2.84,.13,-.27),[(2.48,.25,0.,0.),(1.72,0.,0.,.2)],1.162,[(2.66,-.02),(3.646,.028),(2.82,0.)]),
 'fast_right':((-2.78,-.26,.25),[(2.74,.25,0.,0.),(1.61,0.,0.,-.2)],1.28,[(2.092,.045),(1.112,None),(4.52,-.032)]),
 'pulses':((-2.69,-.11,0.),[(1.786,.15,0.,0.)],1.15,[(1.08,.031),(1.154,-.034),(1.114,0.),(1.13,None),(2.156,.026),(2.17,-.03)]),
}
REGRESSION={
 'west_r':((2.47,-.16,math.pi+.49),[(2.836,0.,0.,-.2)],1.192,[(3.141,.034),(2.51,-.051),(3.804,.004)]),
 'west_l':((2.54,-.10,math.pi-.54),[(3.066,0.,0.,.2)],1.278,[(3.514,-.028),(1.748,None),(4.418,.045)]),
 'west_fast':((2.76,-.12,math.pi-.045),[(2.188,.25,0.,0.)],1.364,[(1.716,.042),(1.414,-.05),(1.716,.015),(1.254,None),(4.292,.0)]),
 'west_side_right':((2.57,-.22,math.pi+.047),[(1.428,0.,-.15,0.)],1.312,[(3.146,.03),(2.558,-.022),(2.232,.025)]),
 'west_side_left':((2.54,.07,math.pi-.042),[(1.568,0.,.15,0.)],1.184,[(1.778,-.044),(1.322,None),(2.734,.013),(4.632,.0)]),
 'west_turn_fast':((2.81,-.13,math.pi+.24),[(1.592,0.,0.,-.2),(1.692,.25,0.,0.)],1.106,[(3.348,.03),(2.518,-.025),(3.174,.015)]),
}


# Initial validation cases are now regressions. Their AABBs do not enter the fit.
HOLDOUT={
 'new_west_l':((2.53,-.11,math.pi-.445),[(2.692,0.,0.,.2)],1.124,[(3.872,.032),(1.68,-.023),(4.61,-.006)]),
 'new_west_r':((2.42,-.19,math.pi+.598),[(3.384,0.,0.,-.2)],1.246,[(2.224,-.052),(3.178,.027),(3.776,0.)]),
 'new_west_rapid':((2.84,-.134,math.pi+.061),[(2.692,.25,0.,0.)],1.136,[(3.576,-.027),(1.198,None),(3.124,.023),(2.078,-.021)]),
 'new_west_side_l':((2.45,.09,math.pi+.042),[(1.874,0.,.15,0.)],1.094,[(2.712,.006),(2.712,-.026),(1.482,None),(3.82,.031)]),
 'new_west_side_r':((2.36,-.268,math.pi-.061),[(1.238,0.,-.15,0.)],1.234,[(2.17,0.),(2.154,.037),(3.998,-.021)]),
 'new_west_fast_l':((2.92,-.2,math.pi-.28),[(1.892,.25,0.,0.),(1.392,0.,0.,.2)],1.182,[(1.846,.023),(1.538,None),(2.576,-.034),(2.358,.048)]),
 'new_west_l_fast':((2.85,-.06,math.pi-.33),[(1.864,0.,0.,.2),(2.468,.25,0.,0.)],1.218,[(1.476,.038),(2.336,-.047),(3.09,.028),(2.282,0.)]),
}


def hashes():return {n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in FILES}


def fit_multi(boxes,guard):
    """Use 1mm Y interval events per 4cm XZ tile. Never bridge disjoint legs."""
    b=boxes.reshape(-1,2,3);lo=b[:,0]-guard;hi=b[:,1]+guard
    ylo=np.floor(lo[:,1]*1000).astype(int);yhi=np.ceil(hi[:,1]*1000).astype(int)
    left=ylo.min();stride=yhi.max()-left+1
    lower=np.floor(lo.min(0)/.04).astype(int);upper=np.ceil(hi.max(0)/.04).astype(int)
    result=[]
    for ix in range(lower[0],upper[0]):
        x=round(.04*ix,6);X=round(.04*(ix+1),6)
        sel=(lo[:,0]<=X+1e-10)&(hi[:,0]>=x-1e-10)
        zl=lo[sel,2];zh=hi[sel,2];yl=ylo[sel]-left;yh=yhi[sel]-left
        for iz in range(lower[2],upper[2]):
            z=round(.04*iz,6);Z=round(.04*(iz+1),6)
            use=(zl<=Z+1e-10)&(zh>=z-1e-10)
            if not use.any(): continue
            counts=np.cumsum(np.bincount(yl[use],minlength=stride)-np.bincount(yh[use],minlength=stride))
            transitions=np.diff(np.r_[0,counts>0].astype(int))
            for a,b in zip(np.flatnonzero(transitions==1),np.flatnonzero(transitions==-1)):
                result.append([x,(a+left)/1000.,z,X,(b+left)/1000.,Z])
    return np.asarray(result).reshape(-1,2,3)


def combine(*groups):
    """Union actual intervals by their identical XZ key, not adjacent tiles."""
    by_tile={}
    for x,y,z,X,Y,Z in np.vstack([b.reshape(-1,6) for b in groups]):
        by_tile.setdefault((x,z,X,Z),[]).append((y,Y))
    out=[]
    for (x,z,X,Z),ys in sorted(by_tile.items()):
        intervals=[]
        for a,b in sorted(ys):
            if intervals and a<=intervals[-1][1]:intervals[-1][1]=max(intervals[-1][1],b)
            else:intervals.append([a,b])
        for a,b in intervals:out.append([x,a,z,X,b,Z])
    return np.asarray(out).reshape(-1,2,3)


def check(b,raw,expanded):
    """All positive-volume X/Y/Z partitions in both RAW and expanded unions."""
    result={'aabbs':int(b.size//6),'bounds_sha256':sha(b)}
    for key,tiles in [('raw',raw),('expanded',expanded)]:
        fail=Union(tiles).check(b.reshape(-1,1,2,3));indices=np.flatnonzero(fail)
        result[key+'_failed']=len(indices)
        if len(indices):
            i=int(indices[0]);result[key+'_first_failure']=dict(index=i,box=b.reshape(-1,2,3)[i].tolist())
    return result


def fixed_bounds(body,delta):
    # Conservative yaw rotation of each complete body-frame analytical AABB.
    # XY delta and yaw are relative to the fixed base at the start of norm.
    c=np.cos(delta[:,2]);s=np.sin(delta[:,2]);A=np.stack([c,-s,s,c],axis=1).reshape(-1,2,2)
    center=(body[:,:,0,:2]+body[:,:,1,:2])*.5;extent=(body[:,:,1,:2]-body[:,:,0,:2])*.5
    center=np.einsum('nij,nkj->nki',A,center)+delta[:,None,:2];extent=np.einsum('nij,nkj->nki',abs(A),extent)
    result=body.copy();result[:,:,0,:2]=center-extent;result[:,:,1,:2]=center+extent
    return result


def width(tiles):return float(tiles[:,1,1].max()-tiles[:,0,1].min())


def advance(item):
    name,(start,pre,settle,moves),frozen=item
    m,d=load();home=d.qpos[7:].copy();ids=np.flatnonzero(np.isin(m.geom_group,[2,3])&(m.geom_contype!=0))
    assert len(ids)==34 and m.opt.timestep==DT
    d.qpos[:2]=start[:2];d.qpos[3:7]=[math.cos(start[2]/2),0.,0.,math.sin(start[2]/2)];mj.mj_forward(m,d)
    ctrl=Locomotion(m,d);cruise=CruiseEnvelope();margin=cruise.margins
    phases=[('startup',4.,(0.,0.,0.))]+[('preamble',t,(vx,vy,wz)) for t,vx,vy,wz in pre]
    phases+=[('brake',settle,(0.,0.,0.)),('normalize',4.,None)]
    phases+=[('narrow',t,target) for t,target in moves]+[('narrow',1.6,None)]
    N=sum(round(t/DT) for _,t,_ in phases)
    b=np.empty((N+1,len(ids),2,3));states=np.empty((N+1,6));commands=np.zeros((N+1,3))
    contacts=[];fall=False;minfeet=4;j=0
    def capture(j):
        nonlocal minfeet,fall
        b[j]=bounds(m,d,ids);R=d.body('base_link').xmat
        states[j]=[d.qpos[0],d.qpos[1],math.atan2(R[3],R[0]),*d.qvel[:2],d.qvel[5]]
        fall|=bool(not .18<d.qpos[2]<.48 or R[8]<.85 or not np.isfinite(d.qpos).all())
        feet=set()
        for ct in d.contact:
            pair={m.geom(ct.geom1).name,m.geom(ct.geom2).name}
            if 'floor' in pair and pair.intersection({'FL','FR','RL','RR'}):feet.update(pair-{'floor'})
            elif len(contacts)<10:contacts.append(dict(time_s=float(d.time),pair=sorted(pair)))
        if j:minfeet=min(minfeet,len(feet))
    capture(0);entry=None
    for phase,t,target in phases:
        if phase=='normalize':
            norm_start=j;normalizer=Normalizer(ctrl,home)
            assert np.linalg.norm(states[j,3:5])<.02 and abs(states[j,5])<.05
        if phase=='narrow' and entry is None:
            entry=j;assert normalizer.done and normalizer.ticks==2000
            assert np.linalg.norm(states[j,3:5])<.02 and abs(states[j,5])<.05
            assert not any(a.any() for a in (ctrl.command,ctrl._trim,ctrl._action,ctrl._policy.history))
            initial_joints=d.qpos[7:].copy()
        for k in range(round(t/DT)):
            before=d.time
            if phase=='normalize':normalizer.step()
            elif phase=='narrow':
                # Use actual heading for the simulated feedback probe. No world
                # furniture geometry, path planning or ROS is involved here.
                err=0. if target is None else (states[entry,2]+target-states[j,2]+math.pi)%(2*math.pi)-math.pi
                commands[j+1]=step_narrow(ctrl,err,target is not None)
            else:ctrl.step(*target)
            assert abs(d.time-before-DT)<1e-10 and not d.qfrc_applied.any() and not d.xfrc_applied.any()
            mj.mj_forward(m,d);j+=1;capture(j)
    assert j==N
    states[:,2]=np.unwrap(states[:,2]);sl=slice(norm_start,entry+1);offset=states[sl,:3]-states[norm_start,:3]
    offset[:,:2]=offset[:,:2]@axes(states[norm_start,2]);fixed=fixed_bounds(b[sl],offset)
    travel=states[entry:,:3]-states[entry,:3];travel[:,:2]=travel[:,:2]@axes(states[entry,2]);narrow=b[entry-50:]
    if frozen is None:
        raw=fit_multi(narrow,GUARD);workspace=fit_multi(fixed,ENTRY_GUARD)
        tiles=(raw,workspace)
    else:raw,workspace=frozen;tiles=None
    rec=dict(name=name,steps=N,initial_pose=start,wide_requests=pre,brake_s=settle,narrow_segments=moves,
        final_braking_s=1.6,entry_policy_tick_mod10=entry%10,entry_qmax_error_rad=float(abs(initial_joints-home).max()),
        normalization_peak_xyyaw=np.max(abs(offset),axis=0).tolist(),normalization_final_xyyaw=offset[-1].tolist(),
        forward_m=float(travel[-1,0]),peak_abs_side_m=float(abs(travel[:,1]).max()),peak_abs_yaw_rad=float(abs(travel[:,2]).max()),
        requested_wz_range=[float(commands[:,2].min()),float(commands[:,2].max())],
        contacts=contacts,fall=fall,min_support_feet=minfeet,
        cruise_preamble=check(b[:norm_start+1],cruise.raw,cruise.primitives),
        cruise_norm_current_base=check(b[sl],cruise.raw,cruise.primitives),
        cruise_norm_fixed_entry=check(fixed,cruise.raw,cruise.primitives),
        fixed_workspace=check(fixed,workspace,expand(workspace,margin)),
        narrow=check(narrow,raw,expand(raw,margin)),
        narrow_peak_abs_y_m=float(np.max(abs(narrow[:,:,:,1]))))
    return rec,tiles


def run(pool,cases,frozen=None):
    records=[];rows=[]
    for rec,t in pool.map(advance,[(key,case,frozen) for key,case in cases.items()]):
        records.append(rec)
        if t is not None:rows.append(t)
        print(rec['name'],'Y',rec['narrow_peak_abs_y_m'],'RAW/expanded',
              {k:(rec[k]['raw_failed'],rec[k]['expanded_failed']) for k in ('narrow','fixed_workspace','cruise_norm_current_base','cruise_norm_fixed_entry')},
              'contacts',len(rec['contacts']),'fall',rec['fall'],flush=True)
    return records,rows


def main(workers):
    OUT.mkdir(exist_ok=True);before=hashes();cruise=CruiseEnvelope();margin=cruise.margins
    with np.load(ROOT/DATA,allow_pickle=False) as bank:
        old=bank['low_speed_straight_bounds'];assert old.shape==(13840,34,2,3)
        assert np.array_equal(bank['low_speed_straight_slabs'].reshape(-1,2,3),BodyEnvelope('low_speed_straight').raw)
    legacy=fit_multi(old,GUARD)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        train,rows=run(pool,TRAIN)
        # Add a common symmetric foot placement range in the bottom layers,
        # retaining a centre gap except where actual AABBs already bridge it.
        toes=np.array([[[round(i*.04,6),yl,round(k*.04,6)],
                        [round((i+1)*.04,6),yh,round((k+1)*.04,6)]]
                       for i in range(-10,9) for k in range(-1,3)
                       for yl,yh in [(-.207,-.060),(.060,.207)]])
        raw=combine(legacy,toes,*(r for r,w in rows));work=combine(cruise.raw,*(w for r,w in rows))
        raw.setflags(write=False);work.setflags(write=False)
        exp=expand(raw,margin);wide=expand(work,margin);frozen_hash=sha(raw),sha(work)
        checks=dict(legacy_low=check(old,raw,exp),legacy_cruise=check(cruise.raw,work,wide),
            cruise_expanded_in_workspace_failures=int(Union(wide).check(cruise.primitives[:,None]).sum()),
            all_training_tiles=check(np.vstack([r for r,w in rows]),raw,exp),
            all_entry_tiles=check(np.vstack([w for r,w in rows]),work,wide))
        print('FROZEN',len(raw),width(exp),len(work),width(wide),frozen_hash,flush=True)
        regression,_=run(pool,REGRESSION,(raw,work))
        holdout,_=run(pool,HOLDOUT,(raw,work))
    assert frozen_hash==(sha(raw),sha(work)) and before==hashes()
    def passed(result):return result['raw_failed']==result['expanded_failed']==0
    trials=train+regression+holdout
    passed_narrow=all(passed(r['narrow']) for r in trials) and passed(checks['legacy_low']) and passed(checks['all_training_tiles'])
    passed_entry=all(passed(r['fixed_workspace']) for r in trials) and passed(checks['legacy_cruise']) and passed(checks['all_entry_tiles']) and not checks['cruise_expanded_in_workspace_failures']
    physical=all(not r['contacts'] and not r['fall'] and not r['cruise_preamble']['expanded_failed'] for r in trials)
    valid=bool(passed_narrow and passed_entry and physical and width(exp)<.494)
    meta=dict(profile='narrow_forward',validated=valid,empirical_only=True,grants_navigation_permission=False,
        source_sha256=before,raw_sha256=sha(raw),expanded_sha256=sha(exp),margins=vars(margin),
        entry_workspace_raw_sha256=sha(work),entry_workspace_expanded_sha256=sha(wide),
        limits=dict(vx_mps=.12,vy_mps=0.,yaw_limit_rps=.02,allow_reverse=False,stationary_turn=False),
        width_m=width(exp),raw_tiles=len(raw),entry_workspace_width_m=width(wide),entry_workspace_tiles=len(work),
        training_aabbs=sum(t['narrow']['aabbs'] for t in train),holdout_aabbs=sum(t['narrow']['aabbs'] for t in holdout),
        guard_xyz_m=GUARD,entry_guard_xyz_m=ENTRY_GUARD,legacy_low_aabbs=checks['legacy_low']['aabbs'],
        entry_workspace_required=True,normalize_s=3.,settle_s=1.,
        entry_peak_abs_xyyaw=np.max([r['normalization_peak_xyyaw'] for r in trials],axis=0).tolist())
    report=dict(**meta,source_unchanged=True,validated_narrow_geometry=passed_narrow,validated_workspace=passed_entry,
        steps=sum(t['steps'] for t in trials),fit=train,regression=regression,holdout=holdout,checks=checks,
        method='whole analytic AABBs, 40mm XZ tiles, outward 1mm union of Y intervals; positive volume partition at all XYZ box faces, empty subcell prefix sum',
        scope='wide flat aisle; no doorway, localization or movement authorization. Closed-loop simulation heading used, not a sensor test. Narrow window includes last 0.1s of normalization hold and forward/braking/restart.')
    payload=dict(**meta,raw=raw.reshape(-1,6).tolist(),entry_workspace_raw=work.reshape(-1,6).tolist())
    TARGET.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n');report['tiles_file_sha256']=hashlib.sha256(TARGET.read_bytes()).hexdigest()
    (OUT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(meta,indent=2))
    if not valid:raise SystemExit('Validation failed: withheld authorization')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workers',type=int,default=5);main(p.parse_args().workers)
