"""Given fixed safe-staging patch + real rays + calibrated Go2 envelope baseline.

Only test/report files change. Oracle localization is explicit; not FAST-LIO or
fully autonomous success. Declared prior never enters observed/coverage evidence.
"""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import mujoco as mj
from PIL import Image,ImageDraw
from run_office import load
from exploration.envelope_map import EnvelopeVoxelMap
from exploration.start_region import KnownStartRegion
from test_underdesk_online import START,GOAL,initialize,acquire,serial
from test_underdesk_profiled import motion,checks,figure

OUT=Path(__file__).resolve().parent/'underdesk_start_prior_results'


class PriorMap(EnvelopeVoxelMap):
    """Read-only navigation overlay, restored even after rejected queries."""
    def __init__(self,*args,prior_radius=.60,prior_height=.70,**kwargs):
        super().__init__(*args,**kwargs)
        self.prior=KnownStartRegion(self,START,prior_radius,prior_height,ground_z=0.)
        self._overlay=False

    def check_pose(self,*args,**kwargs):
        if self._overlay:return super().check_pose(*args,**kwargs)
        raw=self.free
        cached=self._support_cache
        support=self._supported()
        self.free=np.maximum(raw,self.prior.free)
        self._support_cache=support|self.prior.support
        self._overlay=True
        try:return super().check_pose(*args,**kwargs)
        finally:
            self.free=raw
            self._support_cache=cached
            self._overlay=False


def raw_summary(grid):
    return dict(updates=grid.revision,ray_free_voxels=int((grid.free>0).sum()),
        hit_voxels=int((grid.hits>0).sum()),ground_support_cells=int((grid.support_hits>0).sum()),
        free_sha256=hashlib.sha256(grid.free.tobytes()).hexdigest(),
        hits_sha256=hashlib.sha256(grid.hits.tobytes()).hexdigest(),
        support_sha256=hashlib.sha256(grid.support_hits.tobytes()).hexdigest(),
        prior_free_voxels=int(grid.prior.free.sum()),prior_support_cells=int(grid.prior.support.sum()))


def truth_audit_prior(radius=.60,height=.70):
    """Offline only: enclosing world AABBs give a conservative cylinder distance."""
    m,d=load();initialize(m,d,START)
    floor=m.geom('floor').id
    ids=np.flatnonzero((m.geom_group==0)&(m.geom_contype!=0))
    values=[]
    for i in ids:
        if i==floor:continue
        R=d.geom_xmat[i].reshape(3,3);center=d.geom_xpos[i]+R@m.geom_aabb[i,:3]
        half=abs(R)@m.geom_aabb[i,3:];lo,hi=center-half,center+half
        delta=np.maximum(0.,np.maximum(lo[:2]-np.array(START[:2]),np.array(START[:2])-hi[:2]))
        horizontal=max(0.,float(np.linalg.norm(delta))-radius)
        vertical=max(0.,float(lo[2]-height),float(-hi[2]))
        distance=float(np.hypot(horizontal,vertical))
        values.append(dict(distance_m=distance,geom=int(i),body=m.body(int(m.geom_bodyid[i])).name))
    nearest=min(values,key=lambda x:x['distance_m'])
    assert nearest['distance_m']>=.02,nearest
    R=d.geom_xmat[floor].reshape(3,3)
    assert m.geom_type[floor]==mj.mjtGeom.mjGEOM_BOX and np.allclose(R,np.eye(3))
    assert np.isclose(d.geom_xpos[floor,2]+m.geom_size[floor,2],0.)
    assert np.all(np.abs(np.array(START[:2])-d.geom_xpos[floor,:2])+radius<m.geom_size[floor,:2])
    return dict(source='operator/GIVEN staging patch, not inferred from sensor or offline truth at runtime',
        declared_center_xy=START[:2],radius_m=radius,height_m=height,ground_z_m=0.,
        fixed_in_world=True,grows_or_tracks_robot=False,counts_as_observed_or_coverage=False,
        offline_truth_validation=dict(method='analytic cylinder to conservative world-AABB distance lower bound',
            nearest_environment=nearest,flat_floor_support=True,
            caution='This validates the separately given assertion offline; geometry is never inserted in map.'))


def low_check(grid):
    before=raw_summary(grid)
    r=grid.check_segment(START,GOAL,current_pose=START)
    near=(START[0]+.05*np.cos(START[2]),START[1]+.05*np.sin(START[2]),START[2])
    n=grid.check_segment(START,near,current_pose=START)
    after=raw_summary(grid)
    assert before==after,'Prior overlay modified measured evidence'
    return dict(complete_segment=dict(clear=bool(r),reason=r.reason,details=r.details),
                next_5cm=dict(clear=bool(n),reason=n.reason,details=n.details),
                evidence_unchanged_by_prior_queries=True,raw_observation=after)


def run_case(radius,height,prefix):
    OUT.mkdir(parents=True,exist_ok=True)
    files=['scene.xml','office.xml','robot/go2.xml','robot/sensors.xml']
    hashes={x:hashlib.sha256((ROOT/x).read_bytes()).hexdigest() for x in files}
    prior=truth_audit_prior(radius,height)
    grid=PriorMap((-4.,-4.,-.10),.025,(140,200,60),profile='low_speed_straight',max_unknown_fraction=0.,support_radius=.12,
                  prior_radius=radius,prior_height=height)
    region=grid.prior.report()
    fixed_hash=hashlib.sha256(grid.prior.free.tobytes()+grid.prior.support.tobytes()).hexdigest()
    report=dict(start=START,goal=GOAL,scene_sha256=hashes,declared_prior=prior,known_start_module_report=region,
        resolution_m=.025,envelope=grid.envelope.summary(),
        localization='ORACLE MuJoCo site poses, NOT FAST-LIO closed loop',
        unknown_policy='strict, prior overlay only, no observation/free/support/coverage injection')
    m,d=load();initialize(m,d,START)
    for i in range(20):acquire(grid,m,d,i)
    report['entry_20_sweeps_given_prior']=low_check(grid)
    before=raw_summary(grid)
    report['entry_motion']=motion(grid)
    assert raw_summary(grid)==before
    figure(grid,'ENTRY ray-only evidence; declared staging prior NOT drawn as observed').save(OUT/(prefix+'_entry_evidence.png'))
    (OUT/(prefix+'.json')).write_text(json.dumps(serial(report),indent=2)+'\n')
    print('ENTRY',serial({k:v for k,v in report['entry_motion'].items() if k not in ['gates','trajectory']}),flush=True)
    views=[(-2.52,-3.05,-np.pi/2),(-2.82,-3.05,np.pi/2),(-2.22,-3.05,np.pi/2),
           (-2.52,-.50,-np.pi/2),(-2.82,-.50,-np.pi/2),(-2.22,-.50,-np.pi/2)]
    for p in views:
        initialize(m,d,p)
        for i in range(10):acquire(grid,m,d,i)
    report['independent_static_multiview']=dict(poses=views,total_sweeps=80,
        caveat='Independent static sensor placements, not physically reached approach waypoints.',check=low_check(grid))
    before=raw_summary(grid)
    report['multiview_motion']=motion(grid)
    assert raw_summary(grid)==before
    assert fixed_hash==hashlib.sha256(grid.prior.free.tobytes()+grid.prior.support.tobytes()).hexdigest()
    figure(grid,'MULTIVIEW ray-only evidence; prior remains fixed and counts as zero coverage').save(OUT/(prefix+'_multiview_evidence.png'))
    report['prior_fixed_and_measured_arrays_restored']=True
    report['scene_unchanged']=hashes=={x:hashlib.sha256((ROOT/x).read_bytes()).hexdigest() for x in files}
    assert report['scene_unchanged']
    (OUT/(prefix+'.json')).write_text(json.dumps(serial(report),indent=2)+'\n')
    print('PRIOR',serial(prior),flush=True)
    print('MULTI',serial(report['independent_static_multiview']['check']),flush=True)
    print('MOTION',serial({k:v for k,v in report['multiview_motion'].items() if k not in ['gates','trajectory']}),flush=True)
    assert not report['entry_motion']['bad_contacts'] and not report['multiview_motion']['bad_contacts']
    return report


def test_start_prior_underdesk():
    reports=[run_case(.60,.70,'r060_h070'),run_case(.70,.66,'r070_h066')]
    (OUT/'report.json').write_text(json.dumps(serial(dict(cases=reports)),indent=2)+'\n')


if __name__=='__main__':test_start_prior_underdesk()
