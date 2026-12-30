"""Underdesk measured-voxel feasibility, oracle localization baseline, no scene edits.

Run from root with MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
$HOME/miniconda3/envs/unitree-rl/bin/python -B tests/test_underdesk_online.py

Only outputs tests/underdesk_online_results. No ROS, no truth furniture input to map.
"""
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import mujoco as mj
from PIL import Image,ImageDraw
from run_office import load,lidar,mid360_pattern
from locomotion import Locomotion
from exploration.voxel import VoxelMap

OUT=Path(__file__).resolve().parent/'underdesk_online_results'
START=(-2.52,-3.05,np.pi/2)
GOAL=(-2.52,-.50,np.pi/2)
MODES={'strict':((.40,.25),(.06,.65)), 'low_speed_straight_test_only':((.40,.22),(.06,.62))}


def serial(value):
    if isinstance(value,dict):return {str(k):serial(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [serial(v) for v in value]
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    return value


def initialize(m,d,pose):
    # Called only for initial physical state or isolated static sensor-placement models.
    mj.mj_resetDataKeyframe(m,d,0)
    d.qpos[:3]=[*pose[:2],.2883725]
    d.qpos[3:7]=[np.cos(pose[2]/2),0,0,np.sin(pose[2]/2)]
    mj.mj_forward(m,d)


def get_pose(d):
    R=d.body('base_link').xmat.reshape(3,3)
    return (float(d.qpos[0]),float(d.qpos[1]),float(np.arctan2(R[1,0],R[0,0])))


def scan(m,d,index):
    dirs=mid360_pattern(index*.1)[0]
    ranges,points=lidar(m,d,dirs)
    valid=np.isfinite(ranges)
    # Oracle sensor transform is explicitly a localization baseline, not FAST-LIO.
    frame=d.site('lidar')
    return points[valid]@frame.xmat.reshape(3,3).T+frame.xpos,frame.xpos.copy()


def acquire(grid,m,d,index):
    points,sensor=scan(m,d,index)
    return grid.update(points,sensor,base_pose=get_pose(d),stamp=float(d.time))


def diagnose(grid):
    checks={}
    for name,(half,height) in MODES.items():
        g=copy.copy(grid);g.half_extents=np.array(half);g.robot_height=np.array(height)
        # current pose exempts only the physically occupied start, never future poses.
        route=g.check_segment(START,GOAL,current_pose=START)
        near=g.check_segment(START,(START[0],START[1]+.05,START[2]),current_pose=START)
        poses=[]
        for y in [-3.0,-2.70,-2.42,-2.1,-1.72,-1.3,-1.02,-.50]:
            p=g.check_pose(START[0],y,START[2],current_pose=START)
            no_support=g.check_pose(START[0],y,START[2],current_pose=START,check_support=False)
            # Volume counts remain measured; no interpolation or unknown relaxation.
            xy=g._xy_cells(START[0],y,START[2]);zs=np.arange(g.shape[2]);lower=g.origin[2]+zs*g.resolution
            zi=zs[(lower<height[1]-1e-9)&(lower+g.resolution>height[0]+1e-9)]
            hits=g.hits[xy[:,0,None],xy[:,1,None],zi]>0
            free=(g.free[xy[:,0,None],xy[:,1,None],zi]>0)&~hits
            poses.append(dict(y_m=y,reason=p.reason,details=p.details,
                without_support_reason=no_support.reason,measured_occupied_voxels=int(hits.sum()),
                measured_free_fraction=float(free.mean()),measured_unknown_fraction=float((~hits&~free).mean())))
        checks[name]=dict(half_extents_m=half,height_band_m=height,max_unknown_fraction=g.max_unknown_fraction,
            complete_segment=dict(clear=bool(route),reason=route.reason,details=route.details),
            next_5cm=dict(clear=bool(near),reason=near.reason,details=near.details),route_samples=poses)
    return checks


def preview(grid,label):
    y=np.arange(-3.65,.21,grid.resolution);z=np.arange(.025,.91,grid.resolution)
    yy,zz=np.meshgrid(y,z);pts=np.column_stack((np.full(yy.size,START[0]),yy.ravel(),zz.ravel()))
    ix=grid.world_to_grid(pts);hit=grid.hits[tuple(ix.T)]>0;free=(grid.free[tuple(ix.T)]>0)&~hit
    colors=np.tile([104,112,125],(len(pts),1));colors[free]=[184,231,222];colors[hit]=[206,80,64]
    arr=colors.reshape(len(z),len(y),3).astype('uint8')[::-1]
    im=Image.fromarray(arr).resize((1544,354),Image.NEAREST)
    page=Image.new('RGB',(1600,450),'#eff2f1');page.paste(im,(28,44));draw=ImageDraw.Draw(page)
    draw.text((28,18),label+' | section x=-2.52, y left-to-right; z bottom-to-top',fill='#172f33')
    draw.text((28,421),'Gray UNKNOWN | pale green measured ray FREE | red measured OCCUPIED; unknown is never filled.',fill='#172f33')
    return page


def attempt_motion(grid):
    m,d=load();initialize(m,d,START);ctrl=Locomotion(m,d)
    for _ in range(2000):ctrl.step(0,0,0)
    mj.mj_forward(m,d)
    g=copy.deepcopy(grid);g.half_extents=np.array(MODES['low_speed_straight_test_only'][0]);g.robot_height=np.array(MODES['low_speed_straight_test_only'][1])
    attempts=[];abnormal=[];initial=d.qpos[:3].copy();max_requested=0.
    for frame in range(350):
        acquire(g,m,d,frame)
        current=get_pose(d)
        target=(current[0],min(GOAL[1],current[1]+.05),START[2])
        result=g.check_segment(current,target,current_pose=current)
        attempts.append(dict(time_s=float(d.time),base_xyz_m=d.qpos[:3].tolist(),reason=result.reason,details=result.details))
        if not result:break
        # No turning, no lateral steering. A fixed goal and oracle current pose only.
        max_requested=.10
        for _ in range(50):
            ctrl.step(.10,0,0);mj.mj_forward(m,d)
            assert not d.xfrc_applied.any() and not d.qfrc_applied.any()
            assert .20<d.qpos[2]<.45 and d.body('base_link').xmat[8]>.90
            for c in d.contact:
                names={m.geom(c.geom1).name,m.geom(c.geom2).name}
                if not ('floor' in names and names.intersection({'FL','FR','RL','RR'})):
                    abnormal.append(dict(time_s=d.time,names=list(names),distance=c.dist))
            if abnormal:break
        if abnormal or d.qpos[1]>=GOAL[1]:break
    rejected_pose=list(get_pose(d))
    # A measured rejection must cause a physical stop, not disappearance of the test robot.
    for _ in range(1000):
        ctrl.step(0,0,0);mj.mj_forward(m,d)
        assert not d.xfrc_applied.any() and not d.qfrc_applied.any()
        assert .20<d.qpos[2]<.45 and d.body('base_link').xmat[8]>.90
        for c in d.contact:
            names={m.geom(c.geom1).name,m.geom(c.geom2).name}
            if not ('floor' in names and names.intersection({'FL','FR','RL','RR'})):
                abnormal.append(dict(time_s=d.time,names=list(names),distance=c.dist))
    return dict(localization='oracle MuJoCo site transform, NOT FAST-LIO closed loop',
        attempted_speed_mps=max_requested,requested_goal=list(GOAL),initial_xyz_m=initial.tolist(),
        rejection_pose_xy_yaw=rejected_pose,final_xyz_m=d.qpos[:3].tolist(),progress_y_m=float(d.qpos[1]-initial[1]),
        reached_goal=bool(d.qpos[1]>=GOAL[1]-.1),abnormal_contacts=abnormal,attempts=attempts)


def test_underdesk_online():
    OUT.mkdir(parents=True,exist_ok=True)
    paths=[ROOT/'office.xml',ROOT/'robot/go2.xml',ROOT/'robot/sensors.xml']
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    report=dict(scene_hashes=before,goal=list(GOAL),start=list(START),unknown_policy='strict max_unknown_fraction=0; hits persistent; no free injection',
        localization='oracle baseline only: each ray uses actual current MuJoCo sensor pose',
        physical_baseline='tests/underdesk_results/report.json: +/-0.15 m/s open-loop physical passage previously passed',cases=[])
    for resolution in [.05,.025]:
        # Bounded volume includes both table sides; scene objects are NOT inserted into map.
        grid=VoxelMap((-4.,-4.,-.10),resolution,tuple(int(round(x/resolution)) for x in [3.5,5.,1.5]),
                      robot_half_extents=(.40,.22),robot_height=(.06,.62),max_unknown_fraction=0.,support_radius=.12)
        m,d=load();initialize(m,d,START)
        t=time.monotonic()
        for i in range(20):acquire(grid,m,d,i)
        entry=diagnose(grid)
        report['cases'].append(dict(resolution_m=resolution,entry_20_sweeps=entry,seconds=time.monotonic()-t))
        print('res',resolution,'entry',serial({k:v['next_5cm'] for k,v in entry.items()}),flush=True)
        if resolution==.05:preview(grid,'ENTRY ONLY, 20 full MID-360 sweeps; 5 cm voxels').save(OUT/'entry_evidence.png')
        # Separate geometry-only acquisition at multiple independently initialized sensor
        # positions. NOT a trajectory or proof those placements can be reached online.
        static_views=[(-2.52,-3.05,-np.pi/2),(-2.82,-3.05,np.pi/2),(-2.22,-3.05,np.pi/2),
                      (-2.52,-.50,-np.pi/2),(-2.82,-.50,-np.pi/2),(-2.22,-.50,-np.pi/2)]
        for pos in static_views:
            initialize(m,d,pos)
            for i in range(10):acquire(grid,m,d,i)
        multi=diagnose(grid)
        report['cases'][-1].update(multiplacement_geometry_only=dict(poses=static_views,sweeps_per_pose=10,
            caveat='Independent initialized sensor poses, not a physically executed prescan trajectory.',checks=multi),
            motion_attempt=attempt_motion(grid))
        print('res',resolution,'multi',serial({k:v['complete_segment'] for k,v in multi.items()}),flush=True)
        if resolution==.025:preview(grid,'MULTIPLACEMENT SENSING ONLY, 80 real ray sweeps; 2.5 cm voxels').save(OUT/'multiview_evidence.png')
    report['scene_unchanged']=all(before[p.name]==hashlib.sha256(p.read_bytes()).hexdigest() for p in paths)
    assert report['scene_unchanged']
    (OUT/'report.json').write_text(json.dumps(serial(report),indent=2)+'\n')
    # A conservative refusal is an expected honest result, not a failed regression.
    assert all(c['motion_attempt']['abnormal_contacts']==[] for c in report['cases'])
    print('REPORT',OUT/'report.json')


if __name__=='__main__':test_underdesk_online()
