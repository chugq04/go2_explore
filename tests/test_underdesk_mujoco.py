"""Independent physical test on the UNMODIFIED office.xml and sensor-equipped Go2.

Run from project root:
 MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
 $HOME/miniconda3/envs/unitree-rl/bin/python -B tests/test_underdesk_mujoco.py

Truth selects/evaluates this fixed test case, never supplies online navigation input.
Only initialization writes qpos; every running physics step is Locomotion.step().
All output is confined to tests/underdesk_results. This is not an online planner.
"""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from run_office import load
from locomotion import Locomotion

OUT = Path(__file__).resolve().parent/'underdesk_results'
FEET = {'FL','FR','RL','RR'}


def aabbs(m,d,ids):
    """Analytic AABBs of collision spheres/boxes/cylinders/capsules, not visual meshes."""
    size=m.geom_size[ids]
    rotation=d.geom_xmat[ids].reshape(-1,3,3)
    kinds=m.geom_type[ids]
    half=np.einsum('ijk,ik->ij',abs(rotation),size)
    axis=abs(rotation[:,:,2])
    for typ,support in [
        (mj.mjtGeom.mjGEOM_SPHERE, np.repeat(size[:,0,None],3,axis=1)),
        (mj.mjtGeom.mjGEOM_CAPSULE,size[:,0,None]+axis*size[:,1,None]),
        (mj.mjtGeom.mjGEOM_CYLINDER,size[:,0,None]*np.sqrt(np.maximum(0.,1-axis*axis))+axis*size[:,1,None])]:
        mask=kinds==typ
        half[mask]=support[mask]
    return d.geom_xpos[ids]-half,d.geom_xpos[ids]+half


def pose(d):
    return dict(time_s=float(d.time),base_xyz_m=d.qpos[:3].tolist(),
                base_quat_wxyz=d.qpos[3:7].tolist(),joint_angles_rad=d.qpos[7:].tolist())


def camera(m,d,renderer,look,azimuth=20,elevation=-12,distance=1.8):
    cam=mj.MjvCamera();mj.mjv_defaultCamera(cam)
    cam.lookat[:]=look
    cam.azimuth,cam.elevation,cam.distance=azimuth,elevation,distance
    opt=mj.MjvOption();opt.geomgroup[:]=[1,1,1,0,0,0]
    renderer.update_scene(d,camera=cam,scene_option=opt)
    return renderer.render().copy()


def test_original_office_underdesk():
    OUT.mkdir(parents=True,exist_ok=True)
    paths=[ROOT/'office.xml',ROOT/'scene.xml',ROOT/'robot/go2.xml',ROOT/'robot/sensors.xml']
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    m,d=load()
    # Fixed evaluation case: south table, first drawer-pair opening, full table width.
    d.qpos[:3]=[-2.52,-3.05,.2883725]
    d.qpos[3:7]=[np.sqrt(.5),0.,0.,np.sqrt(.5)]
    mj.mj_forward(m,d)
    ctrl=Locomotion(m,d)
    robot=np.flatnonzero(np.isin(m.geom_group,(2,3)) & (m.geom_contype!=0))
    environment=np.flatnonzero(~np.isin(m.geom_group,(2,3)) & (m.geom_contype!=0))
    env_lo,env_hi=aabbs(m,d,environment)
    # Potential overhead obstacles. Drawer side collisions are checked separately every step.
    overhead=(env_lo[:,2]>.60)
    overhead_ids=environment[overhead]
    elo,ehi=env_lo[overhead],env_hi[overhead]
    floor=m.geom('floor').id
    drawer_bodies=[m.body(name).id for name in ('pedestal_1_0_-1','pedestal_1_0_1')]
    drawers=np.array([i for i in environment if m.geom_bodyid[i] in drawer_bodies],dtype=int)
    drawer_lo,drawer_hi=aabbs(m,d,drawers)
    lidar_geoms=np.flatnonzero(m.geom_bodyid==m.body('lidar_mount').id)
    lidar_geoms=np.intersect1d(lidar_geoms,robot)
    side_gap=np.inf;side_minimum=None
    envelopes={}
    # Explicitly validate the supporting floor of this test strip.
    assert m.geom_type[floor]==mj.mjtGeom.mjGEOM_BOX
    assert np.isclose(d.geom_xpos[floor,2]+m.geom_size[floor,2],0.)
    for x in [-2.78,-2.52,-2.26]:
        for y in np.linspace(-3.45,.20,20):
            assert abs(x)<m.geom_size[floor,0] and abs(y)<m.geom_size[floor,1]
    snapshots={};trajectory=[];checkpoints={};bad=[]
    min_gap=np.inf;minimum=None;max_top=0.;max_penetration=0.
    support_counts={str(i):0 for i in range(5)}
    unsupported=longest_unsupported=0
    passed=False;retreated=False
    init=pose(d)
    # Fixed-duration, open-loop commands: no truth tracking, teleports or scene edits.
    schedule=[('settle',4.,0.),('forward',17.,.15),('far_stop',2.,0.),
              ('reverse',17.,-.15),('final_stop',2.,0.)]
    with mj.Renderer(m,height=720,width=1280,max_geom=3000) as renderer:
        for phase,duration,speed in schedule:
            checkpoints[phase+'_before']=pose(d)
            phase_low=np.full(2,np.inf);phase_high=np.full(2,-np.inf);phase_lidar_top=0.
            for step in range(round(duration/m.opt.timestep)):
                old_time=d.time
                ctrl.step(speed,0.,0.)
                assert abs(d.time-old_time-m.opt.timestep)<1e-10
                assert not np.any(d.xfrc_applied) and not np.any(d.qfrc_applied)
                # mj_forward refreshes post-step contact/sensor geometry, without advancing time.
                mj.mj_forward(m,d)
                feet=set()
                for c in d.contact:
                    a,b=int(c.geom1),int(c.geom2)
                    names=[m.geom(a).name,m.geom(b).name]
                    if floor in (a,b) and FEET.intersection(names):
                        feet.update(FEET.intersection(names))
                        max_penetration=max(max_penetration,float(-c.dist))
                    else:
                        bad.append(dict(time_s=float(d.time),phase=phase,geoms=names,
                                        bodies=[m.body(m.geom_bodyid[a]).name,m.body(m.geom_bodyid[b]).name],
                                        signed_distance_m=float(c.dist)))
                support_counts[str(len(feet))]+=1
                unsupported=unsupported+1 if not feet else 0
                longest_unsupported=max(longest_unsupported,unsupported)
                R=d.body('base_link').xmat.reshape(3,3)
                assert np.isfinite(d.qpos).all() and .20<d.qpos[2]<.45 and R[2,2]>.90, 'Fall/unsafe attitude'
                if bad:break
                lo,hi=aabbs(m,d,robot)
                max_top=max(max_top,float(hi[:,2].max()))
                # Heading-frame support of collision primitives, using an equivalent rotated
                # geometry view. Extents cover legs + body + sensor housings.
                yaw=np.arctan2(R[1,0],R[0,0]);co,si=np.cos(yaw),np.sin(yaw)
                A=np.array([[co,si,0],[-si,co,0],[0,0,1.]])
                gr=d.geom_xmat[robot].reshape(-1,3,3)
                size=m.geom_size[robot];kinds=m.geom_type[robot];G=A@gr;axis=abs(G[:,:,2])
                half=np.einsum('ijk,ik->ij',abs(G),size)
                for typ,support in [(mj.mjtGeom.mjGEOM_SPHERE,np.repeat(size[:,0,None],3,axis=1)),
                       (mj.mjtGeom.mjGEOM_CAPSULE,size[:,0,None]+axis*size[:,1,None]),
                       (mj.mjtGeom.mjGEOM_CYLINDER,size[:,0,None]*np.sqrt(np.maximum(0.,1-axis*axis))+axis*size[:,1,None])]:
                    half[kinds==typ]=support[kinds==typ]
                centre=(d.geom_xpos[robot]-d.body('base_link').xpos)@A.T
                phase_low=np.minimum(phase_low,(centre-half).min(axis=0)[:2])
                phase_high=np.maximum(phase_high,(centre+half).max(axis=0)[:2])
                _,lidar_hi=aabbs(m,d,lidar_geoms)
                phase_lidar_top=max(phase_lidar_top,float(lidar_hi[:,2].max()))
                # Analytic AABB is a distance lower bound; query exact MuJoCo primitive
                # distance only when the pair can improve the running drawer clearance.
                separations=np.maximum(0.,np.maximum(lo[:,None,:]-drawer_hi[None,:,:],drawer_lo[None,:,:]-hi[:,None,:]))
                lower=np.linalg.norm(separations,axis=-1)
                for a,b in np.argwhere(lower<min(.12,side_gap)):
                    gap_exact=mj.mj_geomDistance(m,d,int(robot[a]),int(drawers[b]),.15,None)
                    if gap_exact<side_gap:
                        side_gap=float(gap_exact)
                        side_minimum=dict(time_s=float(d.time),phase=phase,clearance_m=side_gap,
                            robot_geom=int(robot[a]),drawer_geom=int(drawers[b]),
                            drawer_body=m.body(m.geom_bodyid[drawers[b]]).name)
                overlaps=((hi[:,None,0]>=elo[None,:,0]) & (lo[:,None,0]<=ehi[None,:,0]) &
                          (hi[:,None,1]>=elo[None,:,1]) & (lo[:,None,1]<=ehi[None,:,1]))
                gaps=elo[None,:,2]-hi[:,None,2]
                gaps[~overlaps]=np.inf
                idx=np.unravel_index(np.argmin(gaps),gaps.shape)
                gap=float(gaps[idx])
                if gap<min_gap:
                    min_gap=gap
                    minimum=dict(time_s=float(d.time),phase=phase,clearance_m=gap,
                                 robot_geom=int(robot[idx[0]]),environment_geom=int(overhead_ids[idx[1]]),
                                 environment_body=m.body(m.geom_bodyid[overhead_ids[idx[1]]]).name,
                                 environment_bottom_z_m=float(elo[idx[1],2]),
                                 robot_top_z_m=float(hi[idx[0],2]))
                # Every collision primitive must clear the opposite table edge, not just base centre.
                if phase=='forward' and lo[:,1].min()>-1.02:
                    passed=True
                if phase=='reverse' and hi[:,1].max()<-2.42:
                    retreated=True
                if step%25==0:
                    trajectory.append(dict(phase=phase,speed_mps=speed,**pose(d),
                                           supporting_feet=sorted(feet),top_z_m=float(hi[:,2].max()),
                                           overhead_clearance_m=gap if np.isfinite(gap) else None))
                # Show actual sensors below the unmodified desk at the central divider.
                if phase=='forward' and 'under' not in snapshots and d.qpos[1]>-1.72:
                    snapshots['under']=camera(m,d,renderer,[-2.52,-1.72,.39],azimuth=90,elevation=-5,distance=1.65)
            checkpoints[phase+'_after']=pose(d)
            envelopes[phase]=dict(x_min_m=float(phase_low[0]),x_max_m=float(phase_high[0]),
                y_min_m=float(phase_low[1]),y_max_m=float(phase_high[1]),
                lateral_union_width_m=float(phase_high[1]-phase_low[1]),maximum_lidar_top_z_m=phase_lidar_top)
            if phase=='settle':
                snapshots['before']=camera(m,d,renderer,[-2.52,-1.72,.30],azimuth=90,elevation=-82,distance=4.5)
            if phase=='far_stop':
                snapshots['far']=camera(m,d,renderer,[-2.52,-1.72,.30],azimuth=90,elevation=-82,distance=4.5)
            if phase=='final_stop':
                snapshots['returned']=camera(m,d,renderer,[-2.52,-1.72,.30],azimuth=90,elevation=-82,distance=4.5)
            if bad:break
    report=dict(scene='original office.xml, no modifications',source_sha256=hashes,
                route=dict(x_m=-2.52,initial_y_m=-3.05,heading_deg=90.,table_y_span_m=[-2.42,-1.02],
                           drawer_pair_opening_width_m=.514,command_speed_mps=.15,
                           fixed_schedule=[list(t) for t in schedule]),initial_pose=init,checkpoints=checkpoints,
                passed_to_far_side=passed,reversed_to_start_side=retreated,
                abnormal_contacts=bad,support_step_counts=support_counts,
                max_continuous_no_foot_contact_s=longest_unsupported*m.opt.timestep,
                maximum_foot_floor_penetration_m=max_penetration,maximum_robot_top_z_m=max_top,
                minimum_vertical_clearance=minimum,minimum_exact_drawer_clearance=side_minimum,
                heading_frame_collision_envelopes=envelopes,
                clearance_definition='Conservative analytic world AABB vertical gap for collision primitives with overlapping XY projections; overhead environment bottom z > 0.60 m. All other contacts independently checked each 2 ms step.',
                trajectory_sample_period_s=.05,trajectory=trajectory,
                limitations=['Single straight fixed test case; not an online planning validation.',
                             'Sensor+body+legs collide normally. Sensor ray observations are not used to guide this test.',
                             'Floor support can be intermittent during gait; see no-support duration and contact counts.',
                             'Measured clearance applies to this speed and heading, not all speeds or turns.'])
    report['scene_hash_unchanged']=all(hashlib.sha256(p.read_bytes()).hexdigest()==hashes[str(p.relative_to(ROOT))] for p in paths)
    report['success']=bool(passed and retreated and not bad and report['scene_hash_unchanged'] and min_gap>.025 and longest_unsupported*m.opt.timestep<.10)
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    if 'under' in snapshots:
        im=Image.fromarray(snapshots['under']);ImageDraw.Draw(im).text((20,20),'UNMODIFIED OFFICE | forward 0.15 m/s | actual Go2 + MID-360',fill='white');im.save(OUT/'underdesk.png')
    tiles=[snapshots.get(k,snapshots.get('before')) for k in ('before','far','returned')]
    if all(v is not None for v in tiles):
        im=Image.new('RGB',(1280,3*720))
        for i,(a,label) in enumerate(zip(tiles,['BEFORE: south side','AFTER FORWARD: north side','AFTER REVERSE: returned south'])):
            im.paste(Image.fromarray(a),(0,i*720));ImageDraw.Draw(im).text((20,i*720+20),label,fill='white')
        im.save(OUT/'before_after.png')
    print(json.dumps({k:v for k,v in report.items() if k not in ('trajectory','checkpoints','limitations')},indent=2))
    assert report['success'], 'Physical underdesk test failed; inspect report.json'


if __name__=='__main__':test_original_office_underdesk()
