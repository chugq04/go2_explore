"""Original-office CTS continuous-command measurements; NO production changes.

Run with the project's MuJoCo Python, e.g.:
  OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl $HOME/miniconda3/envs/unitree-rl/bin/python \
      tests/test_smooth_control.py

Only this file and tests/smooth_control_results/ are outputs. Exact initialization
writes a selected free test pose; every running step is the unchanged twelve-joint
Locomotion.step. No motion is authorized by these tests for production planning.
Existing general_slow RAW enclosure is tested, never enlarged with its margins.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import mujoco as mj
from PIL import Image,ImageDraw
from run_office import load
from locomotion import Locomotion
from exploration.body_envelope import BodyEnvelope

OUT=ROOT/'tests/smooth_control_results'
FEET={'FL','FR','RL','RR'}
SOURCES=['office.xml','scene.xml','robot/go2.xml','robot/sensors.xml','locomotion.py',
         'exploration/body_envelope.py']


def hash_sources():
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in SOURCES}


def primitive_bounds(m,d,ids):
    """Whole-solid analytical support AABB in yaw-aligned XY and ground Z."""
    R=d.body('base_link').xmat.reshape(3,3)
    yaw=math.atan2(R[1,0],R[0,0]);c,s=math.cos(yaw),math.sin(yaw)
    A=np.array([[c,s,0],[-s,c,0],[0,0,1.]])
    center=d.geom_xpos[ids].copy();center[:,:2]-=d.body('base_link').xpos[:2]
    center=center@A.T
    G=A@d.geom_xmat[ids].reshape(-1,3,3);sz=m.geom_size[ids];kind=m.geom_type[ids]
    half=np.einsum('ijk,ik->ij',abs(G),sz);axis=abs(G[:,:,2])
    assert set(kind).issubset({2,3,5,6})
    for typ,support in [(mj.mjtGeom.mjGEOM_SPHERE,np.repeat(sz[:,0,None],3,axis=1)),
        (mj.mjtGeom.mjGEOM_CYLINDER,sz[:,0,None]*np.sqrt(np.maximum(0.,1-axis*axis))+axis*sz[:,1,None]),
        (mj.mjtGeom.mjGEOM_CAPSULE,sz[:,0,None]+axis*sz[:,1,None])]:
        half[kind==typ]=support[kind==typ]
    return np.stack((center-half,center+half),axis=1)


def raw_certificate(envelope,boxes,geoms):
    """Exact XZ raw-tile partition inclusion, reporting every failing primitive.

    raw tile interiors are disjoint, unlike expanded padding boxes. Summed XZ
    areas whose full Y extent encloses the target AABB therefore form a valid
    continuous-solid enclosure certificate, not corner-only sampling.
    """
    b=boxes.reshape(-1,2,3);unique,inverse=np.unique(b.reshape(-1,6),axis=0,return_inverse=True)
    unique=unique.reshape(-1,2,3);raw=envelope.raw
    failed=np.zeros(len(unique),bool);missing=np.zeros(len(unique))
    local_y_lower=np.zeros(len(unique));local_y_upper=np.zeros(len(unique));xz_missing=np.zeros(len(unique),bool)
    for first in range(0,len(unique),512):
        q=unique[first:first+512];lo,hi=q[:,0],q[:,1]
        dx=np.maximum(0.,np.minimum(hi[:,None,0],raw[None,:,1,0])-np.maximum(lo[:,None,0],raw[None,:,0,0]))
        dz=np.maximum(0.,np.minimum(hi[:,None,2],raw[None,:,1,2])-np.maximum(lo[:,None,2],raw[None,:,0,2]))
        yfit=(lo[:,None,1]>=raw[None,:,0,1]-1e-10)&(hi[:,None,1]<=raw[None,:,1,1]+1e-10)
        covered=(dx*dz*yfit).sum(axis=1)
        required=(hi[:,0]-lo[:,0])*(hi[:,2]-lo[:,2])
        residual=np.maximum(0.,required-covered)
        intersects=dx*dz>1e-12
        local_y_lower[first:first+len(q)]=np.max(np.where(intersects,np.maximum(0.,raw[None,:,0,1]-lo[:,None,1]),0.),axis=1)
        local_y_upper[first:first+len(q)]=np.max(np.where(intersects,np.maximum(0.,hi[:,None,1]-raw[None,:,1,1]),0.),axis=1)
        xz_missing[first:first+len(q)]=(dx*dz).sum(axis=1)<required-1e-10
        missing[first:first+len(q)]=residual
        failed[first:first+len(q)]=residual>1e-10
    fail=failed[inverse].reshape(boxes.shape[:2]);first_bad=np.argwhere(fail)
    rawlo=raw[:,0].min(axis=0);rawhi=raw[:,1].max(axis=0)
    low=np.maximum(0.,rawlo-boxes[:,:,0]).max(axis=(0,1))
    high=np.maximum(0.,boxes[:,:,1]-rawhi).max(axis=(0,1))
    summaries=[]
    for index,geom in enumerate(geoms):
        where=np.flatnonzero(fail[:,index])
        if len(where):
            sample=int(where[np.argmax(missing[inverse.reshape(boxes.shape[:2])[where,index]])])
            summaries.append(dict(geom,fail_states=len(where),first_state=int(where[0]),
                first_aabb=boxes[where[0],index].tolist(),largest_missing_xz_state=sample,
                largest_missing_xz_area_m2=float(missing[inverse.reshape(boxes.shape[:2])[sample,index]]),
                max_required_local_y_lower_expansion_m=float(local_y_lower[inverse.reshape(boxes.shape[:2])[where,index]].max()),
                max_required_local_y_upper_expansion_m=float(local_y_upper[inverse.reshape(boxes.shape[:2])[where,index]].max()),
                xz_partition_uncovered_states=int(xz_missing[inverse.reshape(boxes.shape[:2])[where,index]].sum())))
    return dict(all_raw_contained=not fail.any(),checked_aabbs=len(b),unique_aabbs=len(unique),
        failed_aabbs=int(fail.sum()),failed_states=int(fail.any(axis=1).sum()),
        first_failure_state=None if not len(first_bad) else int(first_bad[0,0]),
        first_failure_geom=None if not len(first_bad) else geoms[int(first_bad[0,1])],
        global_lower_excess_xyz_m=low.tolist(),global_upper_excess_xyz_m=high.tolist(),
        per_geom_failures=summaries,
        proof='whole analytical primitive AABB inclusion in unexpanded disjoint XZ raw tile union; margins not spent')


def request(case,t):
    """All intervals after the initial 4s standing phase remain nonzero."""
    kind=case['kind']
    if kind=='constant':return np.array(case['command'],float)
    if kind=='continuous_transition':
        # 12s no-zero sequence. A single command component is changed at a time
        # in the ramp variant; endpoint sequences are identical between variants.
        phases=[(3.,(.15,0.,0.)),(3.,(.10,.08,0.)),(3.,(.15,0.,.15)),(3.,(.15,0.,0.))]
        start=0.;last=np.array(phases[0][1],float)
        for duration,target in phases:
            q=np.array(target,float)
            if t<start+duration or start+duration>=12.:
                if case.get('ramp_s',0)>0 and start>0:
                    alpha=min(1.,max(0.,(t-start)/case['ramp_s']))
                    return last+(q-last)*alpha
                return q
            start+=duration;last=q
    raise ValueError(kind)


def cases():
    out=[]
    for vx in (.10,.15):
        for wz in (.10,-.10,.15,-.15,.20,-.20):
            out.append(dict(name=f'arc_v{vx:.2f}_w{wz:+.2f}',kind='constant',
                            command=(vx,0.,wz),duration_s=6.,start=(-2.60,0.,0.)))
    out.append(dict(name='straight_10s_no_stop',kind='constant',command=(.15,0.,0.),duration_s=10.,start=(-2.60,0.,0.)))
    for vy in (.10,-.10):
        out.append(dict(name=f'diagonal_y{vy:+.2f}',kind='constant',command=(.10,vy,0.),duration_s=5.,start=(-2.60,0.,0.)))
    for ramp in (0.,1.):
        out.append(dict(name='transition_'+('step' if ramp==0 else 'ramp_1s'),kind='continuous_transition',
                        duration_s=12.,start=(-3.80,0.,0.),ramp_s=ramp))
    return out


def render(m,d,renderer,path):
    cam=mj.MjvCamera();mj.mjv_defaultCamera(cam)
    cam.lookat[:]=[*d.qpos[:2],.30];cam.distance=2.0;cam.azimuth=105;cam.elevation=-25
    opt=mj.MjvOption();opt.geomgroup[:]=[1,1,1,0,0,0]
    renderer.update_scene(d,camera=cam,scene_option=opt)
    Image.fromarray(renderer.render()).save(path)


def run_case(case,render_images=False):
    m,d=load();initial=case['start']
    d.qpos[:3]=[*initial[:2],.2883725]
    d.qpos[3:7]=[math.cos(initial[2]/2),0.,0.,math.sin(initial[2]/2)]
    mj.mj_forward(m,d);ctrl=Locomotion(m,d)
    ids=np.flatnonzero(np.isin(m.geom_group,(2,3))&(m.geom_contype!=0))
    assert len(ids)==34,len(ids)
    geoms=[dict(id=int(i),body=m.body(int(m.geom_bodyid[i])).name,
                name=m.geom(int(i)).name,type=int(m.geom_type[i])) for i in ids]
    dt=m.opt.timestep;records=[];rows=[];bad=[];fall=None;feet_min=4
    phase_times=[];foot_free_steps=0;max_roll=max_pitch=0.;last_v=None;last_a=None
    max_accel=max_jerk=0.;requested_zero=0;continuous_steps=0;start_motion=None;stop_motion=None
    total=4.+case['duration_s']+2.
    for index in range(round(total/dt)):
        t=index*dt
        if t<4.:phase='settle';cmd=np.zeros(3)
        elif t<4.+case['duration_s']:phase='motion';cmd=request(case,t-4.)
        else:phase='brake';cmd=np.zeros(3)
        if phase=='motion':
            continuous_steps+=1;requested_zero+=int(np.max(abs(cmd))<=.01)
            if start_motion is None:start_motion=d.qpos[:3].copy()
        elif phase=='brake' and stop_motion is None:stop_motion=d.qpos[:3].copy()
        old=d.time;ctrl.step(*cmd);mj.mj_forward(m,d)
        assert abs(d.time-old-dt)<1e-10
        assert not d.xfrc_applied.any() and not d.qfrc_applied.any()
        R=d.body('base_link').xmat.reshape(3,3);yaw=math.atan2(R[1,0],R[0,0])
        pitch=math.asin(float(np.clip(-R[2,0],-1.,1.)));roll=math.atan2(R[2,1],R[2,2])
        max_roll=max(max_roll,abs(roll));max_pitch=max(max_pitch,abs(pitch))
        if not np.isfinite(d.qpos).all() or not .18<d.qpos[2]<.48 or R[2,2]<.85:
            fall=dict(time_s=float(d.time),height=float(d.qpos[2]),roll=roll,pitch=pitch)
        support=set()
        for ct in d.contact:
            a,b=int(ct.geom1),int(ct.geom2);pair=[m.geom(a).name,m.geom(b).name]
            if 'floor' in pair and FEET.intersection(pair):support|=FEET.intersection(pair)
            elif len(bad)<100:bad.append(dict(time_s=float(d.time),phase=phase,names=pair,
                bodies=[m.body(int(m.geom_bodyid[a])).name,m.body(int(m.geom_bodyid[b])).name],distance_m=float(ct.dist)))
        feet_min=min(feet_min,len(support));foot_free_steps+=int(not support)
        bound=primitive_bounds(m,d,ids);records.append(bound)
        body_velocity=R.T@d.qvel[:3];angular=d.qvel[3:6].copy()
        if phase=='motion':
            v=np.r_[body_velocity[:2],angular[2]]
            if last_v is not None:
                accel=(v-last_v)/dt;max_accel=max(max_accel,float(np.linalg.norm(accel[:2])))
                if last_a is not None:max_jerk=max(max_jerk,float(np.linalg.norm((accel-last_a)[:2]/dt)))
                last_a=accel
            last_v=v
        # Every physics step has geometry and safety checks. Metrics trace is 100 Hz.
        if index%5==0:
            rows.append([float(d.time),float({'settle':0,'motion':1,'brake':2}[phase]),
                *d.qpos[:3],yaw,roll,pitch,*cmd,*body_velocity[:2],angular[2],len(support),
                float(bound[:,1,2].max()),float(ctrl._idle)])
        if fall or bad:break
    boxes=np.asarray(records)
    trace=np.asarray(rows,float)
    moving=trace[:,1]==1;warm=moving&(trace[:,0]>=5.)
    speed=np.linalg.norm(trace[:,11:13],axis=1)
    stalled=moving&(trace[:,0]>=5.)&(speed<.03)
    def longest(mask):
        a=np.r_[False,mask,False];edge=np.flatnonzero(a[1:]!=a[:-1]);return float((edge[1::2]-edge[::2]).max()*.01) if len(edge) else 0.
    desired=trace[:,8:11];actual=np.column_stack((trace[:,11:13],trace[:,13]))
    errors=actual[warm]-desired[warm]
    general=BodyEnvelope('general_slow')
    certificate=raw_certificate(general,boxes,geoms)
    # Integrate ideal commands in SE(2), including the test-side ramp, not controller ground truth feedback.
    ix,iy,ia=initial
    for index in range(round(case['duration_s']/dt)):
        vx,vy,w=request(case,index*dt)
        ix+=(math.cos(ia)*vx-math.sin(ia)*vy)*dt
        iy+=(math.sin(ia)*vx+math.cos(ia)*vy)*dt
        ia+=w*dt
    stop=d.qpos[:3].copy() if stop_motion is None else stop_motion
    motionlast=trace[np.flatnonzero(moving)[-1]]
    bodyxy=boxes[:,:,0,:].min(axis=(0,1));bodyhi=boxes[:,:,1,:].max(axis=(0,1))
    result=dict(case=case,physics_steps=len(boxes),simulation_s=float(d.time),
        contacts=bad,fall=fall,min_supporting_feet=feet_min,no_foot_support_s=foot_free_steps*dt,
        max_abs_roll_rad=max_roll,max_abs_pitch_rad=max_pitch,
        requested_zero_motion_steps=requested_zero,continuous_motion_steps=continuous_steps,
        startup_ignored_command_s=4.,
        motion_planar_displacement_m=(stop[:2]-start_motion[:2]).tolist(),
        ideal_end_xy_yaw=[ix,iy,ia],actual_motion_end_xy_yaw=motionlast[[2,3,5]].tolist(),
        end_planar_tracking_error_m=float(np.linalg.norm(motionlast[2:4]-[ix,iy])),
        end_yaw_tracking_error_rad=float((motionlast[5]-ia+math.pi)%(2*math.pi)-math.pi),
        tracking_rmse_vx_vy_wz=np.sqrt(np.mean(errors**2,axis=0)).tolist() if len(errors) else None,
        steady_mean_vx_vy_wz=actual[warm].mean(axis=0).tolist() if warm.any() else None,
        unintended_low_speed_s=float(stalled.sum()*.01),longest_unintended_low_speed_s=longest(stalled),
        physical_speed_definition='body XY speed <0.03m/s after the first 1s of continuous requested motion',
        active_static_hold_s=float(np.sum(moving&(trace[:,16]>.5))*.01),
        max_body_xy_acceleration_mps2=max_accel,max_body_xy_jerk_mps3=max_jerk,
        instantaneous_accel_warning='raw 2ms articulated-contact dynamics; not a filtered ride-quality scalar',
        geometry_union_bounds_m=[bodyxy.tolist(),bodyhi.tolist()],
        primitive_aabbs_sha256=hashlib.sha256(boxes.tobytes()).hexdigest(),
        general_slow_raw_certificate=certificate,
        production_arc_authorized=False,
        clearance_margins_used_to_hide_raw_excess=False)
    np.savez_compressed(OUT/(case['name']+'_trace.npz'),trace=trace,
        columns=['sim_s','phase_0settle_1motion_2brake','x','y','z','yaw','roll','pitch',
                 'cmd_vx','cmd_vy','cmd_wz','actual_vx','actual_vy','actual_wz','feet','top_z','idle'])
    if render_images and not bad and not fall:
        with mj.Renderer(m,height=720,width=1280,max_geom=3000) as renderer:
            render(m,d,renderer,OUT/(case['name']+'.png'))
    return result,boxes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only',help='case-name substring')
    parser.add_argument('--save-bounds',action='store_true',help='save all 2ms 34-primitive arrays for a later separately authorized refit')
    parser.add_argument('--render',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True);before=hash_sources();report=dict(source_hashes=before,
        scope='tests only; original office/Go2/CTS/model unchanged',
        model='original sensor-equipped Go2; 34 collision primitives; 2ms joint torque integration',
        coordinates='XY yaw-aligned to base, Z relative original flat floor z=0',
        limitation='fixed free-space initial test poses; no online sensing or path safety claim',
        trace_dt_s=.01,primitive_aabb_dt_s=.002,cases=[])
    data={};start=time.perf_counter()
    for case in cases():
        if args.only and args.only not in case['name']:continue
        result,boxes=run_case(case,args.render)
        report['cases'].append(result)
        if args.save_bounds:data[case['name']]=boxes
        report['wall_s']=time.perf_counter()-start
        report['production_sources_unchanged']=before==hash_sources()
        (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(case['name'],'contact',len(result['contacts']),'fall',result['fall'],
              'roll/pitch',round(result['max_abs_roll_rad'],4),round(result['max_abs_pitch_rad'],4),
              'RAW contains',result['general_slow_raw_certificate']['all_raw_contained'],
              'fail AABBs',result['general_slow_raw_certificate']['failed_aabbs'],
              'stall',result['unintended_low_speed_s'],flush=True)
    if args.save_bounds:np.savez_compressed(OUT/'aabb_samples.npz',**data)
    assert report['production_sources_unchanged'],'Production source changed during test'
    print('REPORT',OUT/'report.json','wall_s',report['wall_s'])


if __name__=='__main__':main()
