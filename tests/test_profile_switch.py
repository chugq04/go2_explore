"""Production-unchanged mode-switch validation for measured Go2 body envelopes.

Run with MuJoCo Python:
 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl python tests/test_profile_switch.py

The current profile is NOT refitted or changed. A diagnostic candidate union is
computed offline in the output folder, retaining every declared margin, only to
quantify whether a future separately authorized low_switch profile would fit a
0.514m doorway. No online planner consumes this candidate.
"""
from pathlib import Path
import sys,json,math,hashlib,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import mujoco as mj
from run_office import load
from locomotion import Locomotion
from exploration.body_envelope import BodyEnvelope
from test_smooth_control import primitive_bounds,raw_certificate
from test_body_envelope import fit

OUT=ROOT/'tests/profile_switch_results'
SOURCES=['office.xml','scene.xml','robot/go2.xml','robot/sensors.xml','locomotion.py','exploration/body_envelope.py']


def hashes():return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in SOURCES}


def execute(name,preamble,duration,straight):
    m,d=load();d.qpos[:3]=[-2.6,0.,.2883725];d.qpos[3:7]=[1.,0.,0.,0.];mj.mj_forward(m,d)
    ctrl=Locomotion(m,d);ids=np.flatnonzero(np.isin(m.geom_group,(2,3))&(m.geom_contype!=0))
    assert len(ids)==34
    geom=[dict(id=int(i),name=m.geom(int(i)).name,body=m.body(int(m.geom_bodyid[i])).name,type=int(m.geom_type[i])) for i in ids]
    dt=m.opt.timestep;steps=[];rows=[];bad=[];fall=None;lowestfeet=4;maxroll=maxpitch=0.
    switch_t=4.+duration+1.;last_hold=None;start_straight=None
    phases=[('startup',4.,(0.,0.,0.)),('general',duration,preamble),
            ('zero_hold',1.,(0.,0.,0.)),('low_straight',5.,(straight,0.,0.)),('brake',2.,(0.,0.,0.))]
    initial=d.qpos[:3].copy()
    for phase,seconds,cmd in phases:
        if phase=='low_straight':start_straight=dict(xyz=d.qpos[:3].tolist(),quat=d.qpos[3:7].tolist(),sim_s=d.time)
        for _ in range(round(seconds/dt)):
            old=d.time;ctrl.step(*cmd);mj.mj_forward(m,d)
            assert abs(d.time-old-dt)<1e-10
            assert not d.xfrc_applied.any() and not d.qfrc_applied.any()
            R=d.body('base_link').xmat.reshape(3,3);yaw=math.atan2(R[1,0],R[0,0])
            pitch=math.asin(float(np.clip(-R[2,0],-1,1)));roll=math.atan2(R[2,1],R[2,2])
            maxroll=max(maxroll,abs(roll));maxpitch=max(maxpitch,abs(pitch))
            if not np.isfinite(d.qpos).all() or not .18<d.qpos[2]<.48 or R[2,2]<.85:
                fall=dict(time_s=float(d.time),xyz=d.qpos[:3].tolist(),roll=roll,pitch=pitch)
            feet=set()
            for ct in d.contact:
                pair=[m.geom(ct.geom1).name,m.geom(ct.geom2).name]
                if 'floor' in pair and set(pair)&{'FL','FR','RL','RR'}:feet|=set(pair)&{'FL','FR','RL','RR'}
                elif len(bad)<50:bad.append(dict(time_s=float(d.time),phase=phase,geoms=pair,distance_m=float(ct.dist)))
            lowestfeet=min(lowestfeet,len(feet))
            if phase=='zero_hold' and d.time>=switch_t-.10-1e-8:
                last_hold=dict(time_s=float(d.time),velocity_body=(R.T@d.qvel[:3]).tolist(),
                    angular_velocity=d.qvel[3:6].tolist(),static_hold_mode=bool(ctrl._idle))
            if switch_t-.10-1e-8<=d.time<=switch_t+5.+1e-8:
                steps.append(primitive_bounds(m,d,ids))
                if len(steps)%5==0:rows.append([float(d.time),*d.qpos[:3],yaw,roll,pitch,*cmd,
                    *(R.T@d.qvel[:3]),*d.qvel[3:6],len(feet),float(ctrl._idle)])
            if bad or fall:break
        if bad or fall:break
    boxes=np.asarray(steps);assert len(boxes)
    low=BodyEnvelope('low_speed_straight');general=BodyEnvelope('general_slow')
    cert_low=raw_certificate(low,boxes,geom);cert_general=raw_certificate(general,boxes,geom)
    ex=np.stack((boxes[:,:,0].min(axis=(0,1)),boxes[:,:,1].max(axis=(0,1))))
    return dict(name=name,initial_xyz=initial.tolist(),general_command=preamble,general_duration_s=duration,
        zero_hold_s=1.,requested_straight_vx_mps=straight,straight_s=5.,
        checked_window='final 0.10s of zero hold plus all 5.00s straight',
        physics_steps=int(round(d.time/dt)),checked_states=len(boxes),checked_aabbs=int(np.prod(boxes.shape[:2])),
        last_zero_hold_measurement=last_hold,straight_initial=start_straight,
        final_xyz=d.qpos[:3].tolist(),final_yaw_rad=yaw,nonfoot_contacts=bad,fall=fall,
        min_supporting_feet=lowestfeet,max_abs_roll_rad=maxroll,max_abs_pitch_rad=maxpitch,
        measured_union_bounds_m=ex.tolist(),low_raw_certificate=cert_low,general_raw_certificate=cert_general,
        source_aabbs_sha256=hashlib.sha256(boxes.tobytes()).hexdigest(),
        production_profile_switch_authorized=bool(cert_low['all_raw_contained'] and not bad and fall is None)),boxes,np.asarray(rows),geom


def main():
    OUT.mkdir(exist_ok=True,parents=True);before=hashes();start=time.perf_counter();results=[];arrays={};allboxes=[]
    low=BodyEnvelope('low_speed_straight')
    cases=[('yaw_left',(0.,0.,.2),4.),('yaw_right',(0.,0.,-.2),4.),
           ('side_left',(0.,.15,0.),3.),('side_right',(0.,-.15,0.),3.)]
    for name,cmd,duration in cases:
        for vx in (.15,-.15):
            label=name+('_forward' if vx>0 else '_reverse')
            result,boxes,trace,geoms=execute(label,cmd,duration,vx)
            results.append(result);allboxes.append(boxes);arrays[label+'_trace']=trace
            # Store fitted per-case layer extents, not hundreds of MB of redundant trajectories.
            arrays[label+'_diagnostic_slabs']=fit(boxes)
            print(label,'contacts',len(result['nonfoot_contacts']),'fall',result['fall'],
                  'low raw',result['low_raw_certificate']['all_raw_contained'],
                  'general raw',result['general_raw_certificate']['all_raw_contained'],flush=True)
    # Include every original low tile as well as all new whole primitive AABBs.
    # This is diagnostic only; body_envelope.py is never written.
    union=np.concatenate([low.raw]+[b.reshape(-1,2,3) for b in allboxes],axis=0).reshape(-1,1,2,3)
    candidate=fit(union)
    raw=candidate.reshape(-1,2,3);margins=low.margins
    radius=np.linalg.norm(np.maximum(abs(raw[:,0,:2]),abs(raw[:,1,:2])),axis=1)
    xy=margins.tracking_xy+margins.localization_xy+margins.model_sampling_xy+2*radius*np.sin(margins.yaw_radians/2)
    pad=np.column_stack((xy,xy,np.full(len(xy),margins.vertical)))
    expanded=np.stack((raw[:,0]-pad,raw[:,1]+pad),axis=1)
    lo,hi=expanded[:,0].min(axis=0),expanded[:,1].max(axis=0);width=float(hi[1]-lo[1])
    arrays['diagnostic_low_switch_raw_slabs']=candidate
    np.savez_compressed(OUT/'diagnostics.npz',**arrays)
    report=dict(source_hashes=before,production_unchanged=before==hashes(),cases=results,
        candidate_NOT_production=dict(raw_boxes=len(candidate),raw_bounds_m=[raw[:,0].min(0).tolist(),raw[:,1].max(0).tolist()],
            expanded_bounds_m=[lo.tolist(),hi.tolist()],expanded_width_m=width,
            remaining_total_side_clearance_for_514mm_m=.514-width,
            fits_514mm_with_at_least_20mm_total_side_gap=bool(.514-width>=.020),
            margins=vars(margins),source='union of unchanged original low raw + new whole primitive AABBs',
            note='diagnostic only; not a frozen model, not runtime authorization, no uncertainty budget consumed'),
        geometry=list(geoms),wall_s=time.perf_counter()-start,
        limitation='sampled switch set only; flat original office; no mixed commands during tested low phase; no online planner')
    assert report['production_unchanged']
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('DIAGNOSTIC CANDIDATE WIDTH',width,'remaining',.514-width,'wall',report['wall_s'])


if __name__=='__main__':main()
