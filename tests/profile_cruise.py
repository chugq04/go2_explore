"""Offline general_cruise calibration, unmodified office/Go2/CTS, no ROS.

From the project root:
  OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    /home/chudy/miniconda3/envs/unitree-rl/bin/python -B tests/profile_cruise.py --workers 3

All schedules are declared in advance. Fit cases + the historical general_slow
RAW and eight switch slabs determine the tiles. Holdouts are simulated only
AFTER freezing that fit, with different starts, schedule order and timing.
No raw traces are saved. Outputs: tests/cruise_results/{report.json,README.md}
and (only on success) exploration/cruise_tiles.json. No navigation permissions:
this is an empirical pose-set certificate, NOT a controller or safety proof.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
from locomotion import Locomotion
from run_office import load
from test_body_envelope import bounds
from exploration.body_envelope import BodyEnvelope

OUT = ROOT / 'tests/cruise_results'
TILES = ROOT / 'exploration/cruise_tiles.json'
SWITCH = ROOT / 'tests/profile_switch_results/diagnostics.npz'
FILES = ('scene.xml', 'office.xml', 'robot/go2.xml', 'robot/sensors.xml',
         'locomotion.py', 'locomotion_assets/go2_cts_150k.npz', 'run_office.py',
         'tests/test_body_envelope.py', 'tests/profile_switch_results/diagnostics.npz',
         'tests/profile_cruise.py')
DT = .002
STEP = .04
# New measured primitives only: before the original unchanged uncertainty margins.
FIT_GUARD = np.array([.009, .010, .009])
FEET = {'FL', 'FR', 'RL', 'RR'}
# Entries: (duration_s, forward_mps, yaw_rps). All are pure requests.
# A few command boundaries deliberately miss a policy tick by 2..18 ms.
TRAIN = {
    'fast_long': [(9.18,.25,0)],
    'slow_long': [(8.37,.15,0)],
    'fast_slow_fast': [(2.86,.25,0),(2.14,.15,0),(2.742,.25,0)],
    'slow_fast_slow': [(2.34,.15,0),(3.22,.25,0),(2.262,.15,0)],
    'left_fast': [(3.4,0,.2),(2.85,.25,0)],
    'right_fast': [(3.12,0,-.2),(2.59,.25,0)],
    'fast_left_slow': [(3.72,.25,0),(2.42,0,.2),(2.85,.15,0)],
    'fast_right_slow': [(3.36,.25,0),(2.64,0,-.2),(2.297,.15,0)],
    'slow_left_fast_right': [(2.43,.15,0),(1.32,0,.2),(3.1,.25,0),(2.28,0,-.2)],
    'slow_right_fast_left': [(2.37,.15,0),(1.54,0,-.2),(3.32,.25,0),(1.87,0,.2)],
    'restart_fast': [(2.362,.25,0),(1.36,0,0),(3.104,.25,0)],
    'restart_slow': [(2.186,.15,0),(1.42,0,0),(2.544,.15,0)],
    'turn_reverse': [(1.86,.25,0),(2.84,0,-.2),(2.14,-.15,0),(1.44,0,.2),(2.412,.15,0)],
    'turn_pulses': [(1.25,.15,0),(.74,0,.2),(1.46,.25,0),(.88,0,-.2),(.68,.15,0),(1.18,.25,0)],
    'after_walk_left': [(3.182,.25,0),(1.46,0,0),(2.372,0,.2),(2.46,.25,0)],
    'after_walk_right': [(2.516,.25,0),(1.5,0,0),(3.362,0,-.2),(2.11,.15,0)],
    'after_slow_left': [(2.414,.15,0),(1.48,0,0),(2.542,0,.2),(1.882,.25,0),(2.1,0,-.2)],
    'after_slow_right': [(3.212,.15,0),(1.5,0,0),(1.792,0,-.2),(2.74,.25,0),(2.25,0,.2)],
}
# Reverse longitudinal direction in WORLD via different initial headings.
# The pure fast command itself is only forwards in body coordinates.
# The initial experiment failed two restart sequences (see archived report).
# Re-test them as regressions, NEVER as fresh held-out evidence.
REGRESSION = {
    'west_fast': [(6.634,.25,0)],
    'west_slow': [(5.994,.15,0)],
    'west_interleave': [(1.28,.15,0),(2.21,.25,0),(1.11,.15,0),(2.172,.25,0),(1.47,.15,0)],
    'west_right_left': [(1.47,0,-.2),(2.06,.25,0),(1.38,0,.2),(1.82,.15,0),(2.184,.25,0)],
    'west_left_right': [(1.81,0,.2),(2.65,.25,0),(2.13,0,-.2),(2.242,.15,0)],
    'west_brake_fast_turn': [(2.998,.25,0),(1.3,0,0),(1.79,0,.2),(1.18,.15,0),(1.892,.25,0)],
    'west_brake_slow_turn': [(3.452,.15,0),(1.7,0,0),(2.136,0,-.2),(2.364,.25,0),(1.282,0,.2)],
    'west_fast_slow_restart': [(2.94,.25,0),(1.812,.15,0),(1.6,0,0),(2.34,.25,0),(1.672,.15,0)],
}


REGRESSION_B = {
    'west_late_fast': [(7.726,.25,0)],
    'west_late_slow': [(6.786,.15,0)],
    'west_late_both': [(1.942,.25,0),(2.134,.15,0),(2.092,.25,0),(2.028,.15,0)],
    'west_late_left': [(1.878,.25,0),(1.94,0,0),(1.426,0,.2),(2.814,.25,0),(1.11,0,-.2),(1.832,.15,0)],
    'west_late_right': [(2.684,.15,0),(1.65,0,0),(1.686,0,-.2),(2.072,.15,0),(1.58,0,.2),(2.266,.25,0)],
    'west_late_turn_fast': [(2.31,0,.2),(1.574,.25,0),(2.742,0,-.2),(2.686,.25,0)],
    'west_late_turn_slow': [(1.55,0,-.2),(2.728,.25,0),(2.314,0,.2),(2.426,.15,0)],
    'west_late_fast_reverse_yaw': [(1.782,.25,0),(1.538,0,0),(1.974,0,-.2),(2.276,.25,0),(2.456,0,.2)],
    'west_late_slow_reverse_yaw': [(2.434,.15,0),(1.278,0,0),(1.724,0,.2),(2.332,.25,0),(1.794,0,-.2)],
    'west_late_interleave': [(1.932,.15,0),(2.072,.25,0),(1.486,.15,0),(2.358,.25,0)],
}


# Fresh schedules after expanding the predeclared foot guard through the legs.
HOLDOUT = {
    'fresh_fast': [(6.872,.25,0)],
    'fresh_slow': [(7.298,.15,0)],
    'fresh_fast_restart': [(2.292,.25,0),(1.478,0,0),(1.952,0,.2),(2.376,.15,0),(1.916,0,-.2),(2.724,.25,0)],
    'fresh_slow_restart': [(2.236,.15,0),(1.754,0,0),(1.846,0,-.2),(2.186,.25,0),(2.158,0,.2),(1.624,.15,0)],
    'fresh_yaw_plus': [(1.84,0,.2),(2.424,.25,0),(2.724,0,-.2),(2.312,.15,0)],
    'fresh_yaw_minus': [(1.656,0,-.2),(2.48,.25,0),(1.918,0,.2),(2.622,.25,0)],
    'fresh_speed_changes': [(1.736,.25,0),(1.484,.15,0),(3.28,.25,0),(1.996,.15,0)],
    'fresh_speed_changes_alt': [(2.268,.15,0),(2.74,.25,0),(1.754,.15,0),(1.47,.25,0)],
    'fresh_stops': [(3.196,.25,0),(1.248,0,0),(2.488,.15,0),(1.316,0,0),(1.846,.25,0)],
    'fresh_short_turn': [(1.452,.25,0),(.898,0,.2),(1.818,.15,0),(1.056,0,-.2),(2.516,.25,0)],
}


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype='<f8').tobytes()).hexdigest()


def hashes():
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in FILES}


def tile_key(row):
    x,y,z,X,Y,Z = row
    i,k = int(round(x/STEP)),int(round(z/STEP))
    assert np.allclose([x,z,X,Z], np.array([i,k,i+1,k+1])*STEP, atol=1e-10, rtol=0)
    assert y < Y
    return i,k


def merge(*groups):
    # Merge keyed slabs directly, rather than dilating already quantized RAW
    # into their merely touching X/Z neighbours. Every original tile survives.
    table = {}
    for rows in groups:
        for row in np.asarray(rows).reshape(-1,6):
            key = tile_key(row)
            a,b = table.get(key, (np.inf,-np.inf))
            table[key] = min(a,row[1]),max(b,row[4])
    return np.array([[round(i*STEP,6),table[i,k][0],round(k*STEP,6),
                      round((i+1)*STEP,6),table[i,k][1],round((k+1)*STEP,6)]
                     for i,k in sorted(table,key=lambda p:(p[1],p[0]))])


def fit_new(boxes):
    b = boxes.reshape(-1,2,3)
    lo,hi = b[:,0]-FIT_GUARD, b[:,1]+FIT_GUARD
    lower = np.floor(lo.min(0)/STEP).astype(int)
    upper = np.ceil(hi.max(0)/STEP).astype(int)
    rows=[]
    for i in range(lower[0], upper[0]):
        use = (lo[:,0] <= (i+1)*STEP+1e-10) & (hi[:,0] >= i*STEP-1e-10)
        l,u = lo[use],hi[use]
        for k in range(lower[2], upper[2]):
            select = (l[:,2] <= (k+1)*STEP+1e-10) & (u[:,2] >= k*STEP-1e-10)
            if not np.any(select): continue
            rows.append([round(i*STEP,6),np.floor(l[select,1].min()*1000)/1000,round(k*STEP,6),
                         round((i+1)*STEP,6),np.ceil(u[select,1].max()*1000)/1000,round((k+1)*STEP,6)])
    return np.asarray(rows)


def certify(raw, boxes):
    """Exact full-interval inclusion per positive-area tile, no corner shortcut.

    A single Y slab covers each present regular X/Z tile. Enumerate EVERY tile
    with positive-area overlap with each AABB's X/Z projection using sorted
    actual boundaries and half-open indexing. Missing tiles have inverted Y
    bounds. Closed tiles cover the boundary by continuity. No runtime margins.
    """
    rows=np.asarray(raw).reshape(-1,6);keys=[tile_key(row) for row in rows]
    assert len(set(keys))==len(keys)
    base=np.min(keys,axis=0);size=np.max(keys,axis=0)+1-base
    x,z=[np.round((np.arange(n+1)+j)*STEP,6) for j,n in zip(base,size)]
    yl=np.full(size,np.inf);yh=np.full(size,-np.inf)
    for row,key in zip(rows,keys):
        ix,iz=key-base;yl[ix,iz],yh[ix,iz]=row[1],row[4]
    flat=boxes.reshape(-1,2,3);failed=0;first=None
    for n in range(0,len(flat),32768):
        q=flat[n:n+32768];l,u=q[:,0],q[:,1]
        assert np.isfinite(q).all() and np.all(u>l)
        ix=np.searchsorted(x,l[:,0],side='right')-1;ex=np.searchsorted(x,u[:,0],side='left')
        iz=np.searchsorted(z,l[:,2],side='right')-1;ez=np.searchsorted(z,u[:,2],side='left')
        bad=(ix<0)|(iz<0)|(ex>size[0])|(ez>size[1])
        for dx in range(int((ex-ix).max())):
            for dz in range(int((ez-iz).max())):
                cells=np.flatnonzero(~bad & (ix+dx<ex) & (iz+dz<ez))
                if not len(cells):continue
                at=ix[cells]+dx,iz[cells]+dz
                bad[cells] |= (yl[at]>l[cells,1]+1e-12)|(yh[at]<u[cells,1]-1e-12)
        failed+=int(bad.sum())
        if first is None and bad.any():
            j=n+int(np.flatnonzero(bad)[0]);first=dict(index=j,aabb=flat[j].tolist())
    return dict(checked_aabbs=len(flat),failed_aabbs=failed,first_failure=first,
                all_raw_contained=not failed,method='positive-area disjoint XZ partitions + full Y intervals')


def expand(raw, margins):
    b=raw.reshape(-1,2,3)
    radius=np.linalg.norm(np.maximum(abs(b[:,0,:2]),abs(b[:,1,:2])),axis=1)
    xy=margins.tracking_xy+margins.localization_xy+margins.model_sampling_xy+2*radius*np.sin(margins.yaw_radians/2)
    pad=np.column_stack((xy,xy,np.full(len(xy),margins.vertical)))
    return np.stack((b[:,0]-pad,b[:,1]+pad),axis=1)


def axes(yaw):
    c,s=math.cos(yaw),math.sin(yaw)
    return np.array([[c,-s],[s,c]])


def simulate(item):
    name, phases, start, frozen = item
    m,d=load();ids=np.flatnonzero(np.isin(m.geom_group,[2,3]) & (m.geom_contype!=0))
    assert len(ids)==34 and m.nu==12 and m.opt.timestep==DT
    # The ONLY base state write is at initialization, before constructing CTS.
    d.qpos[:2]=start[:2];d.qpos[3:7]=[math.cos(start[2]/2),0.,0.,math.sin(start[2]/2)]
    mj.mj_forward(m,d);ctrl=Locomotion(m,d)
    schedule=[(4.,0.,0.)]+phases+[(2.,0.,0.)]
    lengths=[round(t/DT) for t,_,_ in schedule]
    boxes=np.empty((sum(lengths),len(ids),2,3));state=np.empty((len(boxes)+1,8))
    state[0]=[d.qpos[0],d.qpos[1],start[2],0.,0.,0.,0.,0.]
    j=0;contacts=[];fall=False;minfeet=4
    for (_,vx,wz),steps in zip(schedule,lengths):
        assert vx*wz==0 and vx in (-.15,0.,.15,.25) and abs(wz)<=.2
        for _ in range(steps):
            before=d.time;ctrl.step(vx,0.,wz);mj.mj_forward(m,d)
            assert abs(d.time-before-DT)<1e-10 and not d.qfrc_applied.any() and not d.xfrc_applied.any()
            R=d.body('base_link').xmat.reshape(3,3)
            yaw=math.atan2(R[1,0],R[0,0]);roll=math.atan2(R[2,1],R[2,2]);pitch=math.asin(-R[2,0])
            assert np.isfinite(d.qpos).all()
            fall |= bool(not .18<d.qpos[2]<.48 or R[2,2]<.85)
            feet=set()
            for ct in d.contact:
                pair={m.geom(ct.geom1).name,m.geom(ct.geom2).name}
                if 'floor' in pair and FEET.intersection(pair):feet.update(FEET.intersection(pair))
                elif len(contacts)<20: contacts.append(dict(time=float(d.time),geoms=sorted(pair)))
            minfeet=min(minfeet,len(feet))
            boxes[j]=bounds(m,d,ids)
            j+=1;state[j]=[d.qpos[0],d.qpos[1],yaw,*d.qvel[:2],d.qvel[5],roll,pitch]
    state[:,2]=np.unwrap(state[:,2]);cursor=0;segments=[];stops=[]
    for h,((_,vx,wz),steps) in enumerate(zip(schedule,lengths)):
        samples=state[cursor:cursor+steps+1];cursor+=steps
        rel=(samples[:,:2]-samples[0,:2])@axes(samples[0,2])
        seg=dict(start_s=(cursor-steps)*DT,duration_s=steps*DT,vx_mps=vx,wz_rps=wz,
                 forward_m=float(rel[-1,0]),lateral_m=float(rel[-1,1]),
                 max_abs_lateral_m=float(abs(rel[:,1]).max()),delta_yaw_rad=float(samples[-1,2]-samples[0,2]))
        segments.append(seg)
        if vx or wz:
            steady=samples[min(round(.6/DT),steps//2):]
            c,s=np.cos(steady[:,2]),np.sin(steady[:,2]);speed=steady[:,3]*c+steady[:,4]*s
            seg.update(mean_body_vx_mps=float(speed.mean()),mean_wz_rps=float(steady[:,5].mean()),
                       steady_samples=len(steady),steady_bias_mps=float(speed.mean()-vx))
        elif h:
            # Worst excursion, not just the final signed position. Use the yaw
            # AT REQUEST and include any delay until the next 50 Hz policy tick.
            moving=(np.linalg.norm(samples[:,3:5],axis=1)>.02)|(abs(samples[:,5])>.05)
            last=np.flatnonzero(moving);settle=int(last[-1]+1) if len(last) else 0
            settled=bool(steps-settle>=round(.2/DT))
            prev=schedule[h-1]
            stops.append(dict(from_vx_mps=prev[1],from_wz_rps=prev[2],stop_time_s=seg['start_s'],
                start_speed_mps=float(np.linalg.norm(samples[0,3:5])),settled=settled,
                settle_s=settle*DT if settled else None,
                peak_forward_m=float(rel[:,0].max()),peak_abs_side_m=float(abs(rel[:,1]).max()),
                peak_abs_yaw_rad=float(abs(samples[:,2]-samples[0,2]).max()),
                final_forward_m=seg['forward_m'],final_side_m=seg['lateral_m']))
    if frozen is None:tiles=fit_new(boxes);profile=tiles
    else:tiles=None;profile=frozen
    proof=certify(profile,boxes)
    rec=dict(case=name,start_xy_yaw=start,steps=len(boxes),seconds=DT*len(boxes),
        primitive_count=len(ids),aabbs_sha256=sha(boxes),nonfoot_contacts=contacts,fall=fall,
        min_supporting_feet=minfeet,max_abs_roll_rad=float(abs(state[:,6]).max()),
        max_abs_pitch_rad=float(abs(state[:,7]).max()),segments=segments,stops=stops,
        raw_certificate=proof,certificate_against='frozen_raw' if frozen is not None else 'per_case_raw_then_union')
    return rec,tiles


def run_cases(pool, cases, frozen=None):
    inputs=[]
    for i,(name,phases) in enumerate(cases.items()):
        if frozen is None:start=(-2.65,-.20,0.)
        elif cases is REGRESSION:start=(2.35,-.165,math.pi+(.055 if i%2 else -.066))
        elif cases is REGRESSION_B:start=(2.68,-.12,math.pi+(.094 if i%2 else -.083))
        else:start=(2.33,-.18,math.pi+(.041 if i%2 else -.098))
        inputs.append((name,phases,start,frozen))
    results=[];tiles=[]
    for rec,rows in pool.map(simulate,inputs):
        results.append(rec)
        if rows is not None:tiles.append(rows)
        print(rec['case'],rec['steps'],'steps, RAW failures',rec['raw_certificate']['failed_aabbs'],
              'bad contacts',len(rec['nonfoot_contacts']),'fall',rec['fall'],flush=True)
    return results,tiles


def braking(records, speed):
    stops=[s for rec in records for s in rec['stops'] if s['from_vx_mps']==speed]
    cruise=[s for rec in records for s in rec['segments'] if s['vx_mps']==speed]
    assert stops and cruise
    worst={k:max(s[k] for s in stops) for k in ('peak_forward_m','peak_abs_side_m','peak_abs_yaw_rad')}
    settled=all(s['settled'] for s in stops)
    worst['settle_s']=max(s['settle_s'] for s in stops) if settled else None
    avg=float(np.average([s['mean_body_vx_mps'] for s in cruise],weights=[s['steady_samples'] for s in cruise]))
    return dict(command_mps=speed,steady_weighted_mean_mps=avg,steady_bias_mps=avg-speed,
                steady_mean_range_mps=[min(s['mean_body_vx_mps'] for s in cruise),max(s['mean_body_vx_mps'] for s in cruise)],
                straight_segment_peak_abs_lateral_m=max(s['max_abs_lateral_m'] for s in cruise),
                straight_segments=len(cruise),stops=len(stops),all_settled=settled,worst=worst)


def main(workers):
    OUT.mkdir(parents=True,exist_ok=True)
    old=BodyEnvelope('general_slow');sources=hashes()
    metadata=json.loads((SWITCH.parent/'report.json').read_text())
    for key in ('office.xml','scene.xml','robot/go2.xml','robot/sensors.xml','locomotion.py'):
        assert metadata['source_hashes'][key]==sources[key],key
    keys=[f'{kind}_{side}_{motion}_diagnostic_slabs' for kind in ('yaw','side')
          for side in ('left','right') for motion in ('forward','reverse')]
    with np.load(SWITCH,allow_pickle=False) as z:
        assert sorted(k for k in z.files if k.endswith('_diagnostic_slabs'))==sorted(keys)
        switch=[z[k].copy() for k in keys]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        train,training_tiles=run_cases(pool,TRAIN)
        raw=merge(old.raw,*switch,*training_tiles)
        # Foot placement is phase-sensitive when leaving static joint hold.
        # Guarantee symmetric lateral sweep for the lowest 32cm over the
        # measured base X span plus one 4cm tile towards both ends. This adds
        # material only; it neither shrinks old tiles nor spends margins.
        y=max(.246,float(abs(raw[:,[1,4]]).max()))
        feet=[[round(i*STEP,6),-y,round(k*STEP,6),round((i+1)*STEP,6),y,round((k+1)*STEP,6)]
              for i in range(-11,10) for k in range(-1,8)]
        raw=merge(raw,feet);raw.setflags(write=False)
        frozen_sha=sha(raw);expanded=expand(raw,old.margins)
        # Confirm training proof carries through the union and no legacy box
        # disappears even AFTER the per-box yaw chord expansion.
        union_cert=certify(raw,np.vstack([old.raw.reshape(-1,6),*switch,*training_tiles]))
        original_expanded_preserved=all(np.any((expanded[:,0]<=lo+1e-12).all(1)&(expanded[:,1]>=hi-1e-12).all(1))
                                        for lo,hi in old.primitives)
        print('FROZEN',len(raw),'tiles',frozen_sha,flush=True)
        regression,_=run_cases(pool,REGRESSION,raw)
        regression_b,_=run_cases(pool,REGRESSION_B,raw)
        regression.extend(regression_b)
        validation,_=run_cases(pool,HOLDOUT,raw)
    assert frozen_sha==sha(raw) and sources==hashes() and sha(old.raw)==sha(BodyEnvelope('general_slow').raw)
    records=train+regression+validation
    speed=[braking(records,v) for v in (.15,.25)]
    valid=bool(union_cert['all_raw_contained'] and original_expanded_preserved and
               all(not rec['fall'] and not rec['nonfoot_contacts'] and rec['raw_certificate']['all_raw_contained']
                   and all(s['settled'] for s in rec['stops']) for rec in records))
    summary=dict(profile='general_cruise',validated=valid,
        source_sha256=sources,raw_sha256=sha(raw),expanded_sha256=sha(expanded),
        base_general_slow_raw_sha256=sha(old.raw),margins=vars(old.margins),
        extra_raw_foot_guard=dict(x_m=[-.44,.40],y_m=[-y,y],z_m=[-.04,.32]),
        fit_guard_xyz_m=FIT_GUARD.tolist(),tile_xz_m=STEP,y_rounding_m=.001,
        limits=dict(forward_mps=[.15,.25],reverse_limit_mps=.15,yaw_limit_rps=.2,
                    lateral_limit_mps=.15,mixed_commands=False),
        raw_tiles=len(raw),width_m=float(expanded[:,1,1].max()-expanded[:,0,1].min()),
        expanded_bounds_m=[expanded[:,0].min(0).tolist(),expanded[:,1].max(0).tolist()],
        training_aabbs=sum(x['raw_certificate']['checked_aabbs'] for x in train),
        regression_aabbs=sum(x['raw_certificate']['checked_aabbs'] for x in regression),
        holdout_aabbs=sum(x['raw_certificate']['checked_aabbs'] for x in validation),
        empirical_only=True,grants_navigation_permission=False)
    report=dict(**summary,legacy_raw_tiles=len(old.raw),legacy_expanded_preserved=original_expanded_preserved,
        switch_keys={k:len(v) for k,v in zip(keys,switch)},merged_raw_certificate=union_cert,
        steps=sum(x['steps'] for x in records),seconds=sum(x['steps'] for x in records)*DT,
        trial_count=len(records),mujoco=mj.__version__,numpy=np.__version__,
        suggested_min_horizon_s={'0.25':1.2,'0.15':1.1},assumed_max_stale_age_s=.45,
        tracking_and_stops=speed,fit_cases=train,regression_cases=regression,holdout_cases=validation,
        stop_definition='from zero request; horizontal speed <=0.02m/s and |yaw rate|<=0.05rad/s continuously through end (>=0.2s). Peaks over full zero command segment in request heading frame.',
        tracking_definition='body-frame projected horizontal speed, skip first 0.6s or first half of each short phase, whichever is shorter; all samples weighted equally.',
        caveat='Pure requests only; no externally mixed commands. Empirical flat-office geometry only; full observation, collision, support and uncertainty gates remain mandatory.')
    if valid:
        payload=dict(**summary,raw=raw.tolist())
        TILES.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
        report['tiles_file_sha256']=hashlib.sha256(TILES.read_bytes()).hexdigest()
    (OUT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(**summary,tracking_and_stops=speed),indent=2))
    if not valid:raise SystemExit('Calibration FAILED. No new tile file written; verify saved report.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=3)
    main(parser.parse_args().workers)
