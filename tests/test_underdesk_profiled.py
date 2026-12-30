"""Original-scene, measured-ray underdesk test with calibrated multilayer envelopes.

Oracle localization only, NOT FAST-LIO closed loop. Never inserts furniture truth
or fills unknown voxels. Static pre-scans are independent sensor placements,
not claimed physically executed approach motions. Only outputs this test's folder.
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
from run_office import load
from locomotion import Locomotion
from exploration.envelope_map import EnvelopeVoxelMap
from exploration.body_envelope import BodyEnvelope
from test_underdesk_online import acquire,initialize,get_pose,serial,START,GOAL
from test_body_envelope import bounds

OUT=Path(__file__).resolve().parent/'underdesk_profiled_results'


def clone_profile(grid,name):
    g=copy.copy(grid)
    g.profile=name;g.envelope=BodyEnvelope(name)
    b=np.array(g.envelope.summary()['bounds_m'])
    g.half_extents=np.max(abs(b[:,:2]),axis=0)
    g.robot_height=np.array([.06,b[1,2]])
    g.radius=float(np.linalg.norm(g.half_extents))
    return g


def checks(grid):
    out={}
    for name in ['low_speed_straight','general_slow']:
        g=clone_profile(grid,name)
        complete=g.check_segment(START,GOAL,current_pose=START)
        next_pose=(START[0]+.05*np.cos(START[2]),START[1]+.05*np.sin(START[2]),START[2])
        near=g.check_segment(START,next_pose,current_pose=START)
        queries=[]
        for y in [-3.0,-2.8,-2.42,-2.1,-1.72,-1.3,-1.02,-.5]:
            r=g.check_pose(START[0],y,START[2],current_pose=START)
            ix=g.envelope_cells(START[0],y,START[2],0.)
            occ=g.hits[tuple(ix.T)]>0;free=(g.free[tuple(ix.T)]>0)&~occ
            queries.append(dict(y_m=y,clear=bool(r),reason=r.reason,details=r.details,
                occupied_voxels=int(occ.sum()),unknown_voxels=int((~occ&~free).sum()),checked_voxels=len(ix)))
        out[name]=dict(envelope=g.envelope.summary(),complete_segment=dict(clear=bool(complete),reason=complete.reason,details=complete.details),
            next_5cm=dict(clear=bool(near),reason=near.reason,details=near.details),route_queries=queries)
    return out


def contacts(m,d,robot,floor):
    bad=[];feet=set()
    for c in d.contact:
        ids=[int(c.geom1),int(c.geom2)];names=[m.geom(i).name for i in ids]
        if floor in ids and set(names).intersection({'FL','FR','RL','RR'}):feet.update(set(names).intersection({'FL','FR','RL','RR'}))
        else:bad.append(dict(time_s=float(d.time),geoms=names,distance_m=float(c.dist)))
    return bad,len(feet)


def motion(grid):
    g=copy.deepcopy(grid)
    m,d=load();initialize(m,d,START);controller=Locomotion(m,d)
    robot=np.flatnonzero(np.isin(m.geom_group,(2,3))&(m.geom_contype!=0));floor=m.geom('floor').id
    env=np.flatnonzero(~np.isin(m.geom_group,(2,3))&(m.geom_contype!=0))
    # Geometry truth BELOW is evaluation only, never passed to g or command logic.
    gr=d.geom_xmat[env].reshape(-1,3,3);e=np.einsum('ijk,ik->ij',abs(gr),m.geom_aabb[env,3:]);c=d.geom_xpos[env]+np.einsum('ijk,ik->ij',gr,m.geom_aabb[env,:3]);elo,ehi=c-e,c+e
    over=elo[:,2]>.60;elo,ehi,env=elo[over],ehi[over],env[over]
    trace=[];events=[];bad=[];min_top=np.inf;top_detail=None;max_robot=0.;unsupported=0;feet_min=4;crossed=False
    initial=d.qpos[:3].copy()
    def audit():
        nonlocal min_top,top_detail,max_robot,unsupported,feet_min,crossed
        assert not d.xfrc_applied.any() and not d.qfrc_applied.any()
        assert np.isfinite(d.qpos).all() and .2<d.qpos[2]<.45 and d.body('base_link').xmat[8]>.90
        errors,support=contacts(m,d,robot,floor);bad.extend(errors);feet_min=min(feet_min,support);unsupported+=int(support==0)
        R=d.body('base_link').xmat.reshape(3,3);yaw=np.arctan2(R[1,0],R[0,0]);co,si=np.cos(yaw),np.sin(yaw);A=np.array([[co,-si,0],[si,co,0],[0,0,1]])
        b=bounds(m,d,robot);mid=b.mean(1);half=(b[:,1]-b[:,0])/2
        mid=mid@A.T;mid[:,:2]+=d.body('base_link').xpos[:2];ext=half@abs(A).T;lo,hi=mid-ext,mid+ext
        max_robot=max(max_robot,float(hi[:,2].max()))
        overlap=((hi[:,None,0]>=elo[None,:,0])&(lo[:,None,0]<=ehi[None,:,0])&(hi[:,None,1]>=elo[None,:,1])&(lo[:,None,1]<=ehi[None,:,1]))
        diff=np.where(overlap,elo[None,:,2]-hi[:,None,2],np.inf)
        ij=np.unravel_index(np.argmin(diff),diff.shape);gap=float(diff[ij])
        if gap<min_top:min_top=gap;top_detail=dict(time_s=float(d.time),gap_m=gap,robot_geom=int(robot[ij[0]]),environment_geom=int(env[ij[1]]))
        crossed|=bool(lo[:,1].min()>-1.02)
    for _ in range(2000):controller.step(0,0,0);mj.mj_forward(m,d);audit()
    for frame in range(240):
        acquire(g,m,d,frame)
        cur=get_pose(d)
        # Important: no resetting yaw to START, nor lateral correction disguised as straight motion.
        target=(cur[0]+.05*np.cos(cur[2]),cur[1]+.05*np.sin(cur[2]),cur[2])
        gate=g.check_segment(cur,target,current_pose=cur)
        events.append(dict(time_s=float(d.time),pose=cur,target=target,clear=bool(gate),reason=gate.reason,details=gate.details))
        if not gate:break
        for k in range(50):
            controller.step(.15,0,0);mj.mj_forward(m,d);audit()
            if k%25==0:trace.append(dict(time_s=float(d.time),xyz=d.qpos[:3].tolist(),quat_wxyz=d.qpos[3:7].tolist()))
            if bad:break
        if bad or crossed:break
    before_brake=d.qpos[:3].copy()
    for _ in range(1000):controller.step(0,0,0);mj.mj_forward(m,d);audit()
    return dict(initial_xyz_m=initial,final_xyz_m=d.qpos[:3].copy(),before_brake_xyz_m=before_brake,
        reached_goal=bool(d.qpos[1]>=GOAL[1]-.10),whole_robot_crossed_north_table_edge=crossed,
        progress_y_m=float(d.qpos[1]-initial[1]),bad_contacts=bad,minimum_supporting_feet=feet_min,
        no_foot_support_steps=unsupported,minimum_top_clearance=top_detail,max_robot_top_z_m=max_robot,
        localization='oracle only, no truth furniture used by online gate',requested_vx_mps=.15 if trace else 0.,
        scan_policy='full MID360 sweep each .1 simulated seconds at current pose; snapshot not motion-distorted',
        trajectory=trace,gates=events)


def figure(grid,name):
    ys=np.arange(-3.65,.21,grid.resolution);zs=np.arange(.025,.91,grid.resolution)
    yy,zz=np.meshgrid(ys,zs);p=np.c_[np.full(yy.size,START[0]),yy.ravel(),zz.ravel()];i=grid.world_to_grid(p)
    hit=grid.hits[tuple(i.T)]>0;free=(grid.free[tuple(i.T)]>0)&~hit
    color=np.tile([104,112,125],(len(p),1));color[hit]=[206,80,64];color[free]=[184,231,222]
    a=color.reshape(len(zs),len(ys),3).astype('uint8')[::-1];page=Image.new('RGB',(1600,450),'#eff2f1');page.paste(Image.fromarray(a).resize((1544,354),Image.NEAREST),(28,44));draw=ImageDraw.Draw(page)
    draw.text((28,18),name+' | actual-ray evidence, section x=-2.52; no unknown fill',fill='#172f33');draw.text((28,421),'Gray UNKNOWN | pale green FREE | red OCCUPIED; oracle multiview prescans are not a physically executed approach.',fill='#172f33')
    return page


def test_profiled_underdesk():
    OUT.mkdir(parents=True,exist_ok=True)
    paths=[ROOT/'office.xml',ROOT/'robot/go2.xml',ROOT/'robot/sensors.xml']
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    report=dict(start=START,goal=GOAL,scene_sha256=hashes,localization='ORACLE BASELINE, NOT FAST-LIO CLOSED LOOP',
                unknown_policy='strict max_unknown_fraction=0, no free volume injection',cases=[])
    for res in [.05,.025]:
        grid=EnvelopeVoxelMap((-4,-4,-.10),res,tuple(int(round(v/res)) for v in [3.5,5.,1.5]),profile='low_speed_straight',max_unknown_fraction=0.,support_radius=.12)
        m,d=load();initialize(m,d,START)
        for i in range(20):acquire(grid,m,d,i)
        case=dict(resolution_m=res,entry_20_sweeps=checks(grid),entry_motion=motion(grid))
        print('ENTRY',res,serial(case['entry_motion']),flush=True)
        views=[(-2.52,-3.05,-np.pi/2),(-2.82,-3.05,np.pi/2),(-2.22,-3.05,np.pi/2),(-2.52,-.50,-np.pi/2),(-2.82,-.50,-np.pi/2),(-2.22,-.50,-np.pi/2)]
        for p in views:
            initialize(m,d,p)
            for i in range(10):acquire(grid,m,d,i)
        case['independent_static_multiview']=dict(poses=views,sweeps_per_extra_pose=10,total_sweeps=80,
            caveat='Separate initialized sensor poses; never claim these approach positions were physically reached.',checks=checks(grid))
        case['multiview_motion']=motion(grid)
        report['cases'].append(case)
        figure(grid,f'Multiview baseline, {res*100:g} cm voxels').save(OUT/f'multiview_{int(res*1000)}mm.png')
        (OUT/'report.json').write_text(json.dumps(serial(report),indent=2)+'\n')
        print('MULTI',res,serial(case['independent_static_multiview']['checks']),flush=True)
        print('MOTION',res,serial({k:v for k,v in case['multiview_motion'].items() if k not in ['trajectory','gates']}),flush=True)
    report['scene_unchanged']=all(hashlib.sha256(p.read_bytes()).hexdigest()==hashes[str(p.relative_to(ROOT))] for p in paths)
    assert report['scene_unchanged']
    (OUT/'report.json').write_text(json.dumps(serial(report),indent=2)+'\n')
    assert all(not c[k]['bad_contacts'] for c in report['cases'] for k in ['entry_motion','multiview_motion'])


if __name__=='__main__':test_profiled_underdesk()
