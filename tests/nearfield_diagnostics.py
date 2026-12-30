"""Static MID-360 + calibrated RGB-aligned D435i depth nearfield diagnostic.

Read-only with respect to all production code/assets. Only this script and
nearfield_results outputs are written. Uses ideal MuJoCo depth and oracle sensor
poses, not FAST-LIO or an actual D435i infrared/stereo depth calibration.
"""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import mujoco as mj
import numpy as np
from PIL import Image,ImageDraw
from run_office import load,lidar,mid360_pattern,rgbd,transform,RIG,WIDTH,HEIGHT,WORLD
from locomotion import Locomotion
from exploration.voxel import VoxelMap

OUT=ROOT/'tests/nearfield_results'
POSES={'office_start':(-3.72,-3.32,0.),'underdesk_entry':(-2.52,-3.05,np.pi/2)}
MODES={'strict':((.4,.25),(.06,.65)), 'low_straight_diagnostic_only':((.4,.22),(.06,.62))}


def plain(x):
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [plain(v) for v in x]
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    return x


def initial(m,d,p):
    mj.mj_resetDataKeyframe(m,d,0)
    d.qpos[:3]=[*p[:2],.2883725]
    d.qpos[3:7]=[math.cos(p[2]/2),0,0,math.sin(p[2]/2)]
    mj.mj_forward(m,d)
    ctrl=Locomotion(m,d)
    for _ in range(2000):ctrl.step(0,0,0)
    mj.mj_forward(m,d)
    R=d.body('base_link').xmat.reshape(3,3)
    return (float(d.qpos[0]),float(d.qpos[1]),float(np.arctan2(R[1,0],R[0,0])))


def backproject(depth,K,T,stride):
    v,u=np.mgrid[0:HEIGHT:stride,0:WIDTH:stride]
    z=depth[::stride,::stride]
    good=np.isfinite(z)
    optical=np.column_stack(((u[good]-K[0,2])*z[good]/K[0,0],
                             (v[good]-K[1,2])*z[good]/K[1,1],z[good]))
    return optical@T[:3,:3].T+T[:3,3]


def camera_check(m,d,depth,K,T):
    errors=[]
    for u,v in [(320,245),(319,337),(28,445),(600,457),(377,320),(320,50),(100,220),(533,234)]:
        ray=np.linalg.solve(K,[u,v,1]);length=np.linalg.norm(ray)
        r=mj.mj_ray(m,d,T[:3,3],np.ascontiguousarray(T[:3,:3]@ray/length),WORLD,1,-1,np.empty(1,np.int32))
        if np.isfinite(depth[v,u]) and r>0:errors.append(float(abs(depth[v,u]-r/length)))
    assert max(errors)<.002,errors
    return {'ray_check_pixels':len(errors),'max_optical_z_error_m':max(errors)}


def volume(g,pose):
    xy=g._xy_cells(*pose)
    lo=g.origin[2]+np.arange(g.shape[2])*g.resolution
    z=np.flatnonzero((lo<g.robot_height[1]-1e-9)&(lo+g.resolution>g.robot_height[0]+1e-9))
    occupied=g.hits[xy[:,0,None],xy[:,1,None],z]>0
    free=(g.free[xy[:,0,None],xy[:,1,None],z]>0)&~occupied
    return {'voxels':int(free.size),'free_voxels':int(free.sum()),'occupied_voxels':int(occupied.sum()),
            'unknown_voxels':int((~occupied&~free).sum()),'unknown_fraction':float((~occupied&~free).mean())}


def measure(g,pose):
    result={}
    for name,(half,height) in MODES.items():
        q=copy.copy(g);q.half_extents=np.array(half);q.robot_height=np.array(height)
        future=(pose[0]+.05*math.cos(pose[2]),pose[1]+.05*math.sin(pose[2]),pose[2])
        step=q.check_segment(pose,future,current_pose=pose)
        # Reveal volume evidence even when support or current-volume exemption masks it.
        current_xy=set(map(tuple,q._xy_cells(*pose)))
        newly_entered=np.array([xy for xy in q._xy_cells(*future) if tuple(xy) not in current_xy],dtype=int)
        lo=q.origin[2]+np.arange(q.shape[2])*q.resolution
        iz=np.flatnonzero((lo<height[1]-1e-9)&(lo+q.resolution>height[0]+1e-9))
        hit=q.hits[newly_entered[:,0,None],newly_entered[:,1,None],iz]>0
        free=(q.free[newly_entered[:,0,None],newly_entered[:,1,None],iz]>0)&~hit
        newvol={'voxel_count':int(free.size),'free_count':int(free.sum()),
                'unknown_count':int((~free&~hit).sum()),'unknown_fraction':float((~free&~hit).mean())}
        result[name]={'current_volume':volume(q,pose),'next5cm_endpoint_volume':volume(q,future),
                     'newly_entered_voxel_cells_not_in_current_footprint':newvol,
                     'next5cm':{'clear':bool(step),'reason':step.reason,'details':step.details},
                     'endpoint_no_current_exemption':q.check_pose(*future,current_pose=(99,99,0,0)).reason}
    grid=g.query_2d()
    result['map_evidence']={'free_voxels':int(((g.free>0)&(g.hits==0)).sum()),
        'occupied_voxels':int((g.hits>0).sum()),'ground_hit_cells':int((g.support_hits>0).sum()),
        'supported_cells_radius012':int(grid['supported'].sum()),'known_free_columns':int(grid['known_free'].sum())}
    # Nominal feet at future endpoint: direct support vs existing .12 m local support assumption.
    p=np.array([pose[0]+.05*math.cos(pose[2]),pose[1]+.05*math.sin(pose[2])]);a=pose[2]
    R=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
    feet=np.array([[-.22,-.14],[-.22,.14],[.22,-.14],[.22,.14]])@R.T+p
    ids=g.world_to_grid(feet)
    result['future_feet']={'world_xy':feet.tolist(),'direct_ground_hit':(g.support_hits[ids[:,0],ids[:,1]]>0).tolist(),
                           'supported_radius012':grid['supported'][ids[:,0],ids[:,1]].tolist()}
    return plain(result)


def section(g,pose,title):
    forward=np.array([math.cos(pose[2]),math.sin(pose[2])])
    along=np.arange(-.5,1.51,g.resolution)
    z=np.arange(.025,.901,g.resolution)
    aa,zz=np.meshgrid(along,z)
    xy=np.asarray(pose[:2])+aa.reshape(-1,1)*forward
    xyz=np.column_stack((xy,zz.ravel()));ids=g.world_to_grid(xyz)
    hit=g.hits[tuple(ids.T)]>0;free=(g.free[tuple(ids.T)]>0)&~hit
    colors=np.tile([104,112,125],(len(ids),1));colors[free]=[182,230,219];colors[hit]=[205,78,62]
    im=Image.fromarray(colors.reshape(len(z),len(along),3).astype('uint8')[::-1])
    page=Image.new('RGB',(1100,440),'#eff2f1');page.paste(im.resize((1040,350),Image.NEAREST),(30,45))
    draw=ImageDraw.Draw(page);draw.text((30,16),title,fill='#172f33')
    draw.text((30,410),'Forward section s=[-.5,1.5]m; z=[0,.9]m. gray=UNKNOWN green=measured FREE red=OCCUPIED',fill='#172f33')
    return page


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    files=[ROOT/'office.xml',ROOT/'scene.xml',ROOT/'robot/go2.xml',ROOT/'robot/sensors.xml',ROOT/'robot/calibration.json',ROOT/'exploration/voxel.py',ROOT/'run_office.py']
    before={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    report={'purpose':'static geometric diagnostic; no motion authorization or planner input from furniture truth',
      'model':'640x480 RGB-aligned ideal depth with measured RGB K/extrinsic, NOT native D435i IR calibration',
      'free_injection':False,'maxfilter':False,'support_radius_m':.12,'support_radius05':False,
      'frames_lidar':20,'resolutions_m':[.05,.025],'camera_pixel_strides':[4,2,1],'poses':{}}
    for label,p in POSES.items():
        m,d=load();pose=initial(m,d,p);camera=T=None
        with mj.Renderer(m,height=HEIGHT,width=WIDTH,max_geom=5000) as renderer:
            start=time.perf_counter();color,depth,K=rgbd(m,d,renderer);render_s=time.perf_counter()-start
        T=transform(d.cam('realsense'),True)
        check=camera_check(m,d,depth,K,T)
        check['fov_deg_xy'] = np.rad2deg(2*np.arctan(np.array([WIDTH,HEIGHT])/(2*np.diag(K)[:2]))).tolist()
        bottom_ray=T[:3,:3]@np.linalg.solve(K,[(WIDTH-1)/2,HEIGHT-1,1.])
        if bottom_ray[2]<0:
            hit=T[:3,3]-T[2,3]/bottom_ray[2]*bottom_ray
            forward=np.array([math.cos(pose[2]),math.sin(pose[2])])
            check['bottom_centre_ray_floor_distance_ahead_base_m']=float((hit[:2]-pose[:2])@forward)
        # Geometric in-frustum visibility only: not evidence of free behind the rendered surface.
        forward=np.array([math.cos(pose[2]),math.sin(pose[2])]);left=np.array([-forward[1],forward[0]])
        local=[(x,y,z) for x in (.27,.45) for y in (-.25,-.14,.14,.25) for z in (0.,.06,.4,.65)]
        xyz=np.array([np.r_[np.array(pose[:2])+x*forward+y*left,z] for x,y,z in local])
        optical=(xyz-T[:3,3])@T[:3,:3];pixel=optical@K.T;uv=pixel[:,:2]/pixel[:,2:3]
        visible=(optical[:,2]>.1)&(uv[:,0]>=0)&(uv[:,0]<WIDTH)&(uv[:,1]>=0)&(uv[:,1]<HEIGHT)
        check['nearfield_probe_count']=len(local)
        check['nearfield_probe_inside_frustum']=[local[i] for i in np.flatnonzero(visible)]
        Image.fromarray(color).save(OUT/(label+'_rgb.png'))
        np.save(OUT/(label+'_depth_m.npy'),depth)
        camera_points={}
        for stride in (4,2,1):
            start=time.perf_counter();points=backproject(depth,K,T,stride)
            camera_points[stride]=(points,time.perf_counter()-start)
        clouds=[];acquire=0.
        for i in range(20):
            start=time.perf_counter();r,local=lidar(m,d,mid360_pattern(.1*i)[0]);acquire+=time.perf_counter()-start
            frame=d.site('lidar');clouds.append(local[np.isfinite(r)]@frame.xmat.reshape(3,3).T+frame.xpos)
        rec={'pose':pose,'base_height_m':float(d.qpos[2]),'T_world_optical':T,'camera_K':K,
             'render_rgbd_s':render_s,'lidar_ray_seconds_20frames':acquire,**check,'cases':[]}
        for res in (.05,.025):
            origin=(pose[0]-3,pose[1]-3,-.2);shape=(int(round(6/res)),int(round(6/res)),int(round(2.7/res)))
            grid=VoxelMap(origin,res,shape,support_radius=.12,max_unknown_fraction=0)
            timings=[]
            for i,points in enumerate(clouds):
                start=time.perf_counter();grid.update(points,d.site('lidar').xpos,base_pose=pose,stamp=.1*i);timings.append(time.perf_counter()-start)
            baseline=measure(grid,pose)
            case={'resolution_m':res,'lidar_update_s_20':sum(timings),'lidar_update_s_median':float(np.median(timings)),
                  'lidar_only':baseline,'fusion':{}}
            section(grid,pose,label+' LIDAR ONLY '+str(res)).save(OUT/(label+'_lidar_'+str(res)+'.png'))
            for stride in (4,2,1):
                fused=copy.deepcopy(grid);points,projection_s=camera_points[stride]
                start=time.perf_counter();info=fused.update(points,T[:3,3],base_pose=pose,stamp=2.);update_s=time.perf_counter()-start
                metrics=measure(fused,pose)
                # Same fixed depth image repeatedly cannot reveal unseen geometry; only count changes.
                old_free=fused.free>0;old_support=fused.support_hits>0
                if stride==1:
                    fused.update(points,T[:3,3],base_pose=pose,stamp=2.1)
                    metrics['duplicate_frame_new_free_voxels']=int(((fused.free>0)&~old_free).sum())
                    metrics['duplicate_frame_new_ground_cells']=int(((fused.support_hits>0)&~old_support).sum())
                case['fusion'][str(stride)]={'valid_pixels':len(points),'backprojection_s':projection_s,
                    'voxel_update_s':update_s,'update_info':info,'metrics':metrics}
                if stride==1:section(fused,pose,label+' LIDAR + RGB-D '+str(res)).save(OUT/(label+'_fused_'+str(res)+'.png'))
            rec['cases'].append(case)
        report['poses'][label]=rec
    after={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert before==after,'A production source or scene changed during diagnostics'
    report['source_hashes_unchanged']=before
    (OUT/'report.json').write_text(json.dumps(plain(report),indent=2)+'\n')
    for name,pose in report['poses'].items():
        print(name)
        for case in pose['cases']:
            base=case['lidar_only'];full=case['fusion']['1']
            print(case['resolution_m'],'LIDAR unknown',base['strict']['next5cm_endpoint_volume']['unknown_fraction'],
                  'FUSED unknown',full['metrics']['strict']['next5cm_endpoint_volume']['unknown_fraction'],
                  'check',base['strict']['next5cm']['reason'],full['metrics']['strict']['next5cm']['reason'],
                  'support',base['future_feet']['supported_radius012'],full['metrics']['future_feet']['supported_radius012'],
                  'update ms',full['voxel_update_s']*1e3)


if __name__=='__main__':main()
