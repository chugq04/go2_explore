"""Final sensor map diagnostics only. No scene or independent reference inputs.

A hypothetical in-place turn along a past trace may be unsafe or impossible.
This script evaluates rays only, never grants a motion or a target exemption.
"""
from pathlib import Path
import json,math,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tests.audit_view_run import restore,plain
from exploration.visual_route import predict,deficits,target_keys

OUT=ROOT/'tests/camera_audit_results'


def load(folder):
    e,report=restore(folder)
    with np.load(folder/'camera_coverage.npz',allow_pickle=False) as z:
        cells=list(map(tuple,z['cells'].tolist()))
        for name in ('floor','nonfloor'):
            setattr(e.camera_coverage,name+'_records',dict(zip(cells,z[name+'_counts'].tolist())))
    with np.load(folder/'camera_targets.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(e.camera_objective.origin,z['origin_xy_cells'])
        e.camera_objective.targets[:]=z['targets']
        e.camera_objective.last_confirmed=z['confirmed']
    e.base_height=.30
    return e


def upper_height(e):
    # Continuous normalized pixel directions (u,v,1). The v slope is
    # negative at the top row. Bound x independently, then maximize over v.
    x,y,z=e.camera_extrinsic[2,:3]
    a=z+max(e.camera_fov_min[0]*x,e.camera_fov_max[0]*x)
    lo,hi=e.camera_fov_min[1],e.camera_fov_max[1]
    choices=[lo,hi]
    if a>0:
        choices.append(np.clip(y/a,lo,hi))
    bound=max([0.]+[(a+y*v)/math.sqrt(1+v*v) for v in choices])
    return float(e.base_height+e.camera_extrinsic[2,3]+e.camera_coverage.max_range*bound)


def breakdown(e):
    obj=e.camera_objective
    missing=obj.targets & ~obj.last_confirmed
    mask=np.argwhere(missing)
    mask[:,:2]+=obj.origin
    mask[:,2]-=1
    targets=set(map(tuple,mask.tolist()))
    weak={k for k,v in deficits(e.camera_coverage,targets).items() if v<e.camera_coverage.required_frames}
    height=upper_height(e)
    trace=np.array(e.history)[:,1:4]
    # Spatial thinning, and 12 possible bearings at each retained position.
    sites=[]
    for p in trace:
        if all(math.dist(p[:2],q[:2])>=.5 for q in sites):
            sites.append(p)
    views=[(*p[:2],j*math.pi/6) for p in sites for j in range(12)]
    predictions=predict(e,views)
    seen=target_keys(e,set().union(*predictions)) & targets
    def counts(keys):
        return dict(total=len(keys),weak_camera=len(keys & weak),predicted_from_sample=len(seen & keys))
    strata={'floor':counts({k for k in targets if k[2]==-1})}
    for lo,hi in ((0,4),(4,8),(8,12),(12,16),(16,20),(20,24),(24,25)):
        strata['z_bins_%02d_to_%02d'%(lo,hi-1)]=counts({k for k in targets if lo<=k[2]<hi})
    return dict(assumed_base_height_m=e.base_height,level_base_only=True,upper_bound_m=height,
                entire_bins_above_bound=sum(k[2]*obj.resolution>height for k in targets),
                candidate_sites=len(sites),hypothetical_views=len(views),beams_per_view=len(e.camera_gain_rays),
                navigation_validated=False,phase='final',exemptions=0,groups=strata)


def escape_checks(e,t):
    p=min(e.history,key=lambda q:abs(q[0]-t))
    e.pose=np.asarray(p[1:4])
    e.map.current_pose=(*e.pose,0.)
    rows=[]
    for yaw_change in (0.,-.15,.15,-.3,.3,-.6,.6,-math.pi/2,math.pi/2):
        yaw=e.pose[2]+yaw_change
        turn=(*e.pose[:2],yaw)
        blocked=None
        for distance in (0.,.15,.30,.5,.8,1.,1.5,2.,2.5,3.,4.):
            q=(turn[0]+math.cos(yaw)*distance,turn[1]+math.sin(yaw)*distance,yaw)
            if not e.valid(turn if distance else e.pose,q):
                blocked=dict(first_failed_test_m=distance,detail=e.last_rejection)
                break
        rows.append(dict(delta=yaw_change,failed=blocked))
    return dict(pose=p,using_later_map=True,heading_checks=rows)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folders',nargs='+',type=Path)
    p.add_argument('--escape-at',type=float)
    args=p.parse_args()
    for folder in args.folders:
        e=load(folder)
        data=dict(run=folder.name,**breakdown(e))
        if args.escape_at is not None:
            data['escape']=escape_checks(e,args.escape_at)
        print(json.dumps(data,default=plain))
        (OUT/(folder.name+'_visibility.json')).write_text(json.dumps(data,indent=2,default=plain)+'\n')
