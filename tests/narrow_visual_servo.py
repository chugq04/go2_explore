"""Independent IMU servo physical trial + offline strict MID gate replay.

OPENBLAS_NUM_THREADS=1 /home/chudy/miniconda3/envs/unitree-rl/bin/python -B tests/narrow_visual_servo.py
No XY / furniture / ground-truth attitude in the velocity controller. Fixed
entry and whole-body abort/finish checks are evaluation only. Candidate
feedforward schedules are tuned on this lane, not an independent holdout.
"""
from pathlib import Path
import hashlib,json,math,sys
import numpy as np
import mujoco as mj
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from test_narrow_passage import (START,ABORT,DT,FILES,load,lidar,mid360_pattern,
    aabbs,bounds,Union,Normalizer,step_narrow,Locomotion,check_workspace,
    separation,boxes,plain,replay)
OUT=ROOT/'tests/narrow_servo_results'
TRIM=-.010
SWITCH=7.
FINAL_TRIM=-.002

def hashes():
    return {n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in FILES+['tests/narrow_visual_servo.py']}

class Servo:
    def __init__(self,data):
        # Relative rigid sensor extrinsic only; world attitude cancels.
        self.T=data.body('base_link').xmat.reshape(3,3).T@data.site('mid360_imu').xmat.reshape(3,3)
        self.q=np.array([1.,0.,0.,0.]);self.rotation=np.empty(9)
    def update(self,gyro):
        mj.mju_quatIntegrate(self.q,self.T@gyro,DT)
    def error(self,tick):
        mj.mju_quat2Mat(self.rotation,self.q)
        return (TRIM if tick<round(SWITCH/DT) else FINAL_TRIM)-math.atan2(self.rotation[3],self.rotation[0])

def physical(narrow,workspace,viewer=False):
    m,d=load();d.qpos[:3]=[START[0],START[1],.2883725];d.qpos[3:7]=[math.sqrt(.5),0.,0.,math.sqrt(.5)]
    mj.mj_forward(m,d);home=d.qpos[7:].copy();ctl=Locomotion(m,d)
    servo=Servo(d)
    group=np.isin(m.geom_group,(2,3));collides=m.geom_contype!=0
    robot=np.flatnonzero(group&collides);assert len(robot)==34 and m.opt.timestep==DT
    env=np.flatnonzero(~group&collides&(np.arange(m.ngeom)!=m.geom('floor').id))
    drawers=env[np.isin(m.geom_bodyid[env],[m.body('pedestal_1_0_-1').id,m.body('pedestal_1_0_1').id])]
    dlo,dhi=aabbs(m,d,drawers);elo,ehi=aabbs(m,d,env);above=elo[:,2]>.60;elo,ehi=elo[above],ehi[above]
    edge=float(d.geom_xpos[m.geom('desktop_1').id,1]+m.geom('desktop_1').size[1])
    phase='startup';failure=None;crossed=None;bad=[];fall=False;finish=None;entry=None;propulsion=0
    min_side=np.inf;min_gap=np.inf;max_top=0.;peak_x=0.;peak_yaw=0.;min_support=4;passed=False
    observations=[];steps=0;trace=[];actual=[];norm=None;gate=None;first_abort=None;sample=0
    display=None
    if viewer:
        from mujoco.viewer import launch_passive
        import time
        display=launch_passive(m,d,show_left_ui=False,show_right_ui=False)
        display.cam.azimuth=15.;display.cam.elevation=-14.;display.cam.distance=3.1
        display.cam.lookat[:]=[START[0],START[1]+1.15,.35]
        wall_start=time.monotonic()
    for j in range(round(35./DT)):
        if display is not None and j%10==0:
            if not display.is_running():raise SystemExit('Viewer closed; incomplete trial not saved')
            display.sync();time.sleep(max(0.,wall_start+j*DT-time.monotonic()))
        if j==2000:
            gate=check_workspace(m,d,env,workspace[1]);print('Workspace',gate,flush=True)
            if not gate['clear']:failure='entry_workspace_intersects_geometry';break
            norm=Normalizer(ctl,home);phase='normalize'
        elif j==4000:phase='forward';entry=d.qpos[:2].copy()
        if phase=='forward' and propulsion>=12500:failure='forward_time_cap';phase='brake';finish=j
        if phase=='brake' and j-finish>=800:break
        t=d.time;cmd=(0.,0.,0.)
        if phase=='startup':ctl.step(*cmd)
        elif phase=='normalize':norm.step()
        elif phase=='forward':
            cmd=step_narrow(ctl,servo.error(propulsion));propulsion+=1
        else:cmd=step_narrow(ctl,0.,advance=False)
        assert abs(d.time-t-DT)<1e-10 and not d.qfrc_applied.any() and not d.xfrc_applied.any()
        mj.mj_forward(m,d);steps+=1
        servo.update(d.sensor('mid360_gyro').data)
        R=d.body('base_link').xmat;yaw=math.atan2(R[3],R[0]);pose=(*d.qpos[:2],yaw)
        if not (np.isfinite(d.qpos).all() and .20<d.qpos[2]<.46 and R[8]>.9):fall=True;failure='fall';break
        feet=set()
        for ct in d.contact:
            pair={m.geom(ct.geom1).name,m.geom(ct.geom2).name}
            if 'floor' in pair and pair.intersection({'FL','FR','RL','RR'}):feet.update(pair-{'floor'})
            else:bad.append(dict(time_s=d.time,pair=sorted(pair),distance_m=ct.dist))
        min_support=min(min_support,len(feet));lo,hi=aabbs(m,d,robot)
        max_top=max(max_top,float(hi[:,2].max()));min_side=min(min_side,separation(lo,hi,dlo,dhi))
        overlap=((hi[:,None,:2]>=elo[None,:,:2])&(lo[:,None,:2]<=ehi[None,:,:2])).all(axis=2)
        if overlap.any():min_gap=min(min_gap,float((elo[None,:,2]-hi[:,None,2])[overlap].min()))
        peak_x=max(peak_x,abs(pose[0]-START[0]));peak_yaw=max(peak_yaw,abs(yaw-START[2]))
        if bad:failure='nonfoot_contact';break
        if phase in ('forward','brake'):actual.append(bounds(m,d,robot))
        if steps%25==0:trace.append([d.time,*pose,d.qpos[2],*cmd,float(hi[:,2].max())])
        # Real MID-360 snapshots: last two seconds of normalization and all
        # motion at 10Hz. Separate offline replay; no oracle extra viewpoints.
        if j>=2999 and steps%50==0:
            sensor=d.site('lidar');r,q=lidar(m,d,mid360_pattern(sample*.1)[0][::3],max_range=15.)
            points=q[np.isfinite(r)]@sensor.xmat.reshape(3,3).T+sensor.xpos
            observations.append((d.time,pose,sensor.xpos.copy(),points));sample+=1
        if phase=='forward':
            if abs(pose[0]-START[0])>ABORT:
                failure='lateral_error_exceeded_8mm';first_abort=dict(t=d.time,pose=pose);phase='brake';finish=j+1
            elif crossed is None and lo[:,1].min()>edge and pose[1]-entry[1]>=2.404:
                crossed=dict(t=d.time,pose=pose,tail_y=float(lo[:,1].min()))
            if phase=='forward' and propulsion>=10250:phase='brake';finish=j+1
        if phase=='brake':passed=bool(lo[:,1].min()>edge)
    if display is not None:display.close()
    cert={}
    if actual:
        b=np.asarray(actual)
        for k,v in zip(('raw','expanded'),narrow):cert[k+'_failed']=int(Union(v).check(b).sum())
        cert['aabbs']=int(b.size//6)
    result=dict(start=START,entry_workspace=gate,entry_xy=entry,reference_yaw_trim_rad=TRIM,
       trim_switch_s=SWITCH,final_trim_rad=FINAL_TRIM,control='integrated simulated mid360_gyro relative heading + timed trim, no world position or attitude feedback',
       steps=steps,elapsed_s=steps*DT,forward_command_s=propulsion*DT,contacts=bad,fall=fall,
       min_feet=min_support,max_abs_lateral_m=peak_x,max_abs_heading_error_rad=peak_yaw,
       min_drawer_aabb_gap_m=min_side,min_vertical_gap_m=min_gap if np.isfinite(min_gap) else None,
       max_body_top_m=max_top,table_north_edge_y_m=edge,tail_y_end=float(lo[:,1].min()),
       forward_progress_m=float(d.qpos[1]-START[1]),final_xy=d.qpos[:2].copy(),
       whole_body_passed=passed,first_crossing=crossed,abort_reason=failure,first_abort=first_abort,
       motion_containment=cert,step_only_no_external_forces=True,scans=len(observations),
       physical_pass=bool(passed and crossed is not None and d.qpos[1]-START[1]>=2.404 and not cert['expanded_failed'] and not failure and not bad and not fall and peak_x<=ABORT and not cert['raw_failed']))
    np.savez_compressed(OUT/'trajectory.npz',t_xyyaw_z_command_top=np.asarray(trace))
    return result,observations


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--viewer',action='store_true',help='Show the physical trial in real time; offline gates follow after playback')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True);before=hashes();narrow,workspace=boxes();result,scans=physical(narrow,workspace,args.viewer)
    print('Physical only',json.dumps(result,default=plain),flush=True)
    report=dict(physics=result,source_sha256=before,ray_gates=[],no_prior=True,independent_extra_poses=False,
                online_crossing_claimed=False,scope='separate offline fixed motion trial and strict no-prior ray replay, NO online authorization')
    (OUT/'report.json').write_text(json.dumps(report,indent=2,default=plain)+'\n')
    for res in (.05,.025):
        r=replay(scans,narrow,res);report['ray_gates'].append(r);print('Sensor-only',res,r['reasons'],r['checkpoints'][:1],flush=True)
    report['perception_pass']=all(r['all_clear'] for r in report['ray_gates'])
    report['source_unchanged']=hashes()==before;assert report['source_unchanged']
    (OUT/'report.json').write_text(json.dumps(report,indent=2,default=plain,allow_nan=False)+'\n')


if __name__=='__main__':main()
