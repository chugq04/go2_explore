"""One fixed-lane experiment, NOT autonomous exploration or online authorization.

From the project root run:
  OPENBLAS_NUM_THREADS=1 /home/chudy/miniconda3/envs/unitree-rl/bin/python -B tests/test_narrow_passage.py

The geometric test and strict ray gates are DIFFERENT experiments. No online
planner runs. The first applies the preregistered narrow command in the original
scene; only yaw is fed back, never world position. Geometry is an independent
workspace, clearance, abort and end-of-test audit. The second queries navigation
safety from real snapshots on this same trajectory with no prior, no added poses,
no inferred free space. A rejected gate is a rejection, not permission to move.
"""
from collections import Counter
from pathlib import Path
import hashlib,json,math,sys
import numpy as np
import mujoco as mj

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from run_office import load,lidar,mid360_pattern
from test_underdesk_mujoco import aabbs
from test_body_envelope import bounds
from narrow_entry_feasibility import Union
from profile_cruise import expand,sha,axes
from exploration.body_envelope import Margins
from exploration.envelope_map import EnvelopeVoxelMap
from exploration.narrow_controller import Normalizer,step_narrow
from locomotion import Locomotion

OUT=ROOT/'tests/narrow_passage_results'
FILES=['scene.xml','office.xml','robot/go2.xml','robot/sensors.xml','robot/mid360.npz','locomotion.py',
       'exploration/narrow_controller.py','exploration/narrow_tiles.json','tests/test_narrow_passage.py']
DT=.002;START=(-2.52,-3.05,math.pi/2);ABORT=.008
# No position feedback. The yaw-only trim is fixed before the run: the earlier
# wide-aisle straight baseline drifted left approx 15.31mm in 1.499m (ratio .010).
TRIM=-.010


def hashes():return {n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in FILES}


def plain(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v).__name__)


def boxes():
    item=json.loads((ROOT/'exploration/narrow_tiles.json').read_text())
    assert item['validated'] and item['margins']==vars(Margins())
    for p in ('locomotion.py','robot/sensors.xml','robot/go2.xml','exploration/narrow_controller.py'):
        assert item['source_sha256'][p]==hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
    result=[]
    for prefix in ('','entry_workspace_'):
        b=np.asarray(item[prefix+'raw']).reshape(-1,2,3);x=expand(b,Margins())
        assert sha(b)==item[prefix+'raw_sha256'] and sha(x)==item[prefix+'expanded_sha256']
        result.append((b,x))
    return result


def separation(low,high,other_lo,other_hi):
    dist=np.maximum(np.maximum(low[:,None]-other_hi,other_lo-high[:,None]),0.)
    return float(np.sqrt((dist**2).sum(axis=2).min()))


def check_workspace(m,d,env,box):
    # The robot workspace is a union of yaw-oriented boxes. Conservative world
    # AABBs for each workspace box and environment primitive bound the distance.
    origin=d.body('base_link').xpos[:2];x=d.body('base_link').xmat
    c=axes(math.atan2(x[3],x[0]));mid=box.mean(axis=1);half=(box[:,1]-box[:,0])/2
    mid[:,:2]=mid[:,:2]@c.T+origin;half[:,:2]=half[:,:2]@abs(c).T
    elo,ehi=aabbs(m,d,env);lo,hi=mid-half,mid+half
    gap=separation(lo,hi,elo,ehi)
    floor=m.geom('floor').id
    assert m.geom_type[floor]==mj.mjtGeom.mjGEOM_BOX and np.allclose(d.geom_xmat[floor].reshape(3,3),np.eye(3))
    supported=bool(np.all(np.maximum(abs(lo[:,:2]-d.geom_xpos[floor,:2]),abs(hi[:,:2]-d.geom_xpos[floor,:2]))<=m.geom_size[floor,:2]) and
                   abs(d.geom_xpos[floor,2]+m.geom_size[floor,2])<1e-8)
    return dict(gap_lower_bound_m=gap,flat_floor=supported,clear=gap>0. and supported,
                world_bounds=[lo.min(0),hi.max(0)],environment_geoms=len(env))


def physical(narrow,workspace):
    m,d=load();d.qpos[:3]=[START[0],START[1],.2883725];d.qpos[3:7]=[math.sqrt(.5),0.,0.,math.sqrt(.5)]
    mj.mj_forward(m,d);home=d.qpos[7:].copy();ctl=Locomotion(m,d)
    group=np.isin(m.geom_group,(2,3));collides=m.geom_contype!=0
    robot=np.flatnonzero(group&collides);assert len(robot)==34 and m.opt.timestep==DT
    env=np.flatnonzero(~group&collides&(np.arange(m.ngeom)!=m.geom('floor').id))
    drawers=env[np.isin(m.geom_bodyid[env],[m.body('pedestal_1_0_-1').id,m.body('pedestal_1_0_1').id])]
    dlo,dhi=aabbs(m,d,drawers);elo,ehi=aabbs(m,d,env);above=elo[:,2]>.60;elo,ehi=elo[above],ehi[above]
    edge=float(d.geom_xpos[m.geom('desktop_1').id,1]+m.geom('desktop_1').size[1])
    phase='startup';failure=None;crossed=None;bad=[];fall=False;finish=None;entry=None;propulsion=0
    min_side=np.inf;min_gap=np.inf;max_top=0.;peak_x=0.;peak_yaw=0.;min_support=4;passed=False
    observations=[];steps=0;trace=[];actual=[];norm=None;gate=None;first_abort=None;sample=0
    for j in range(round(35./DT)):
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
            R=d.body('base_link').xmat;yaw=math.atan2(R[3],R[0])
            cmd=step_narrow(ctl,START[2]+TRIM-yaw);propulsion+=1
        else:cmd=step_narrow(ctl,0.,advance=False)
        assert abs(d.time-t-DT)<1e-10 and not d.qfrc_applied.any() and not d.xfrc_applied.any()
        mj.mj_forward(m,d);steps+=1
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
            elif lo[:,1].min()>edge and pose[1]-entry[1]>=2.404:
                crossed=dict(t=d.time,pose=pose,tail_y=float(lo[:,1].min()));phase='brake';finish=j+1
        if phase=='brake':passed=bool(lo[:,1].min()>edge)
    cert={}
    if actual:
        b=np.asarray(actual)
        for k,v in zip(('raw','expanded'),narrow):cert[k+'_failed']=int(Union(v).check(b).sum())
        cert['aabbs']=int(b.size//6)
    result=dict(start=START,entry_workspace=gate,entry_xy=entry,reference_yaw_trim_rad=TRIM,
       control='static heading feedforward + oracle yaw-only error; no location, furniture or map in motion controller',
       steps=steps,elapsed_s=steps*DT,forward_command_s=propulsion*DT,contacts=bad,fall=fall,
       min_feet=min_support,max_abs_lateral_m=peak_x,max_abs_heading_error_rad=peak_yaw,
       min_drawer_aabb_gap_m=min_side,min_vertical_gap_m=min_gap if np.isfinite(min_gap) else None,
       max_body_top_m=max_top,table_north_edge_y_m=edge,tail_y_end=float(lo[:,1].min()),
       forward_progress_m=float(d.qpos[1]-START[1]),final_xy=d.qpos[:2].copy(),
       whole_body_passed=passed,first_crossing=crossed,abort_reason=failure,first_abort=first_abort,
       motion_containment=cert,step_only_no_external_forces=True,scans=len(observations),
       physical_pass=bool(passed and not failure and not bad and not fall and peak_x<=ABORT and not cert['raw_failed']))
    np.savez_compressed(OUT/'trajectory.npz',t_xyyaw_z_command_top=np.asarray(trace))
    return result,observations


def replay(observations,narrow,res):
    grid=EnvelopeVoxelMap((-4.,-4.,-.2),res,tuple(np.rint(np.array([3.,4.5,1.2])/res).astype(int)),
        profile='general_slow',support_radius=.12,max_unknown_fraction=0.,max_range=15.)
    grid.profile='diagnostic_narrow';grid.envelope.raw=narrow[0];grid.envelope.primitives=narrow[1]
    grid.half_extents=np.max(abs(narrow[1][:,:,:2]),axis=(0,1));grid.robot_height=np.array([.06,narrow[1][:,1,2].max()])
    reasons=Counter();rows=[]
    for t,p,s,cloud in observations:
        grid.update(cloud,s,base_pose=p,stamp=t)
        if t<8.-1e-7:continue
        # Strict fully populated checker including support and the same-pose
        # volume bootstrap only. No prior is added even at the initial pose.
        target=(p[0]+.05*math.cos(p[2]),p[1]+.05*math.sin(p[2]),p[2])
        result=grid.check_segment(p,target,current_pose=p);reasons[result.reason]+=1
        if not rows or len(rows)<2 or result.reason!=rows[-1]['reason'] or t-rows[-1]['time_s']>=2.:
            c=grid.envelope_cells(*target);idx=tuple(c.T)
            rows.append(dict(time_s=t,pose=p,reason=result.reason,details=result.details,
                next_raw_unknown=int(((grid.free[idx]==0)&(grid.hits[idx]==0)).sum()),
                next_occupied=int((grid.hits[idx]>0).sum()),next_cells=len(c)))
    return dict(resolution_m=res,scans=grid.revision,checks=sum(reasons.values()),reasons=dict(reasons),
                checkpoints=rows,entry_authorized=bool(rows and rows[0]['reason']=='clear'),all_clear=bool(rows and set(reasons)=={'clear'}))


def main():
    OUT.mkdir(exist_ok=True);before=hashes();narrow,workspace=boxes();result,scans=physical(narrow,workspace)
    print('Physical only',json.dumps(result,default=plain),flush=True)
    report=dict(physics=result,source_sha256=before,ray_gates=[],no_prior=True,independent_extra_poses=False,
                online_crossing_claimed=False,scope='separate offline fixed motion trial and strict no-prior ray replay, NO online authorization')
    (OUT/'report.json').write_text(json.dumps(report,indent=2,default=plain)+'\n')
    for res in (.05,.025):
        r=replay(scans,narrow,res);report['ray_gates'].append(r);print('Sensor-only',res,r['reasons'],r['checkpoints'][:1],flush=True)
    report['source_unchanged']=hashes()==before;assert report['source_unchanged']
    (OUT/'report.json').write_text(json.dumps(report,indent=2,default=plain,allow_nan=False)+'\n')


if __name__=='__main__':main()
