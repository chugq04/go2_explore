"""Offline only. Recover approximate base odometry from FAST-LIO's mat_pre."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from flow_study import OUT,retraced,anchored_path,plain
from tests.audit_view_run import restore

DEST=OUT/'window'


def estimate():
    data=np.loadtxt(DEST/'manual_mat_pre.txt')
    up=-data[0,-3:]
    x,y,z=up/np.linalg.norm(up)
    skew=np.array([[0.,0.,-x],[0.,0.,-y],[x,y,0.]])
    level=np.eye(3)+skew+skew@skew/(1.+z)
    rig=json.loads((OUT.parents[1]/'robot/calibration.json').read_text())
    mount=np.linalg.inv(rig['T_base_from_body'])
    # FAST-LIO prints euler_cur from the previous correction together with
    # the current position prediction. This is NOT the exact RViz odometry.
    angles=np.vstack([data[1:,1:4],data[-1:,1:4]])/57.3
    rotation=level@Rotation.from_euler('xyz',angles).as_matrix()
    base=data[:,4:7]@level.T+rotation@mount[:3,3]
    u=rotation@mount[:3,0]
    return np.column_stack((data[:,0],base[:,:2],np.arctan2(u[:,1],u[:,0])))


def audit(folder):
    t=estimate()
    smooth=anchored_path(t)
    length=np.linalg.norm(np.diff(smooth[:,1:3],axis=0),axis=1).sum()
    e,_=restore(folder)
    cells=e.map.world_to_grid(t[:,1:3])
    inside=e.map._valid(cells)
    assert inside.all()
    under=e.grid['overhead'][tuple(cells.T)]
    samples=[]
    for i in np.flatnonzero(under):
        a=t[i,1:4]
        ok=e.valid(a,a)
        samples.append(dict(time=t[i,0],base=a,valid=ok,rejection=None if ok else e.last_rejection))
    summary=dict(approximate=True,independent_mapping_run=True,used_online=False,executed_by_planner=False,
                 length_m=length,repeat=retraced(smooth),start=t[0],end=t[-1],
                 sensor_map=folder.name,overhead_samples=len(samples),failed_pose_checks=sum(not s['valid'] for s in samples),
                 under=samples)
    print({k:v for k,v in summary.items() if k!='under'})
    print(np.round(t[:980:40],2))
    np.savetxt(DEST/'manual_estimate.csv',t,delimiter=',',header='t_s,x_m,y_m,yaw_rad',comments='')
    (DEST/'manual_estimate.json').write_text(json.dumps(summary,default=plain,indent=2)+'\n')


if __name__=='__main__':
    audit(Path(sys.argv[1]))
