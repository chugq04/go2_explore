"""Profile/validate only; never changes scene, controller or online map.

Run with unitree-rl Python: python tests/test_body_envelope.py --profile
The online module is pure NumPy. MuJoCo appears only in this test harness.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'tests/body_envelope_results'


def bounds(m,d,ids):
    """Exact coordinate support bounds of every original collision primitive.

    Coordinates: yaw-aligned base XY, absolute ground Z. Spheres/cylinders use
    analytic support, not vertex-only sampling. Their AABB is a conservative
    enclosure of the whole continuous solid, including oblique cylinders.
    """
    import mujoco as mj
    R=d.body('base_link').xmat.reshape(3,3);a=np.arctan2(R[1,0],R[0,0]);c,s=np.cos(a),np.sin(a)
    A=np.array([[c,s,0],[-s,c,0],[0,0,1.]])
    C=d.geom_xpos[ids].copy();C[:,:2]-=d.body('base_link').xpos[:2]
    C=C@A.T;G=A@d.geom_xmat[ids].reshape(-1,3,3);size=m.geom_size[ids];kind=m.geom_type[ids]
    e=np.einsum('ijk,ik->ij',abs(G),size);axis=abs(G[:,:,2])
    for typ,h in [(mj.mjtGeom.mjGEOM_SPHERE,np.repeat(size[:,0,None],3,1)),
                  (mj.mjtGeom.mjGEOM_CYLINDER,size[:,0,None]*np.sqrt(np.maximum(0,1-axis*axis))+axis*size[:,1,None]),
                  (mj.mjtGeom.mjGEOM_CAPSULE,size[:,0,None]+axis*size[:,1,None])]:
        e[kind==typ]=h[kind==typ]
    assert set(kind).issubset({2,3,5,6})
    return np.stack((C-e,C+e),1)


def collect(modes=None, replay_report=True):
    import mujoco as mj
    from run_office import load
    from locomotion import Locomotion
    m,d=load();ids=np.flatnonzero(np.isin(m.geom_group,(2,3))&(m.geom_contype!=0))
    records={}
    if replay_report:
        source=json.loads((ROOT/'tests/underdesk_results/report.json').read_text())
        replay=[]
        for sample in source['trajectory']:
            d.qpos[:3]=sample['base_xyz_m'];d.qpos[3:7]=sample['base_quat_wxyz'];d.qpos[7:]=sample['joint_angles_rad'];mj.mj_forward(m,d)
            replay.append(bounds(m,d,ids))
        records['recorded_underdesk']=np.asarray(replay)
    events={}
    # Every signed motion is independent, including startup and braking.
    if modes is None:modes=[('forward',(.15,0,0),8),('reverse',(-.15,0,0),6),
                            ('yaw',(0,0,.2),8),('side',(0,.15,0),5),
                            ('yaw_negative',(0,0,-.2),8),('side_negative',(0,-.15,0),5)]
    for name,cmd,duration in modes:
        m,d=load()
        if name.startswith('side'):
            d.qpos[:2]=[-4.05,-.0];mj.mj_forward(m,d)
        ctrl=Locomotion(m,d);r=[];bad=[];maxspeed=0.;vprev={};speedbound=np.zeros(3)
        start=d.qpos[:3].copy();initial_quat=d.qpos[3:7].copy()
        schedule=[(4.,(0,0,0)),(duration,cmd),(2.,(0,0,0))]
        for seconds,command in schedule:
            for _ in range(round(seconds/m.opt.timestep)):
                ctrl.step(*command);mj.mj_forward(m,d)
                b=bounds(m,d,ids);r.append(b)
                if len(r)>1:speedbound=np.maximum(speedbound,np.max(abs(r[-1]-r[-2]),axis=(0,1))/m.opt.timestep)
                assert np.isfinite(d.qpos).all() and .2<d.qpos[2]<.45 and d.body('base_link').xmat[8]>.85
                assert not d.xfrc_applied.any() and not d.qfrc_applied.any()
                for ct in d.contact:
                    pair={m.geom(ct.geom1).name,m.geom(ct.geom2).name}
                    if not ('floor' in pair and pair.intersection({'FL','FR','RL','RR'})):
                        bad.append([d.time,*pair])
        records[name]=np.asarray(r)
        events[name]={'command':cmd,'duration_s':sum(x[0] for x in schedule),'steps':len(r),
                      'nonfoot_contacts':bad,'base_displacement':(d.qpos[:3]-start).tolist(),
                      'initial_quat_wxyz':initial_quat.tolist(),'final_quat_wxyz':d.qpos[3:7].tolist(),
                      'final_yaw_rad':float(np.arctan2(d.body('base_link').xmat[3],d.body('base_link').xmat[0])),
                      'max_2ms_support_bound_rate_mps':speedbound.tolist()}
    return records,events,[{'id':int(i),'body':m.body(int(m.geom_bodyid[i])).name,
                           'name':m.geom(i).name,'type':int(m.geom_type[i])} for i in ids]


def fit(boxes,xstep=.04,zstep=.04):
    """Tiled XZ slabs; each rectangle encloses all intersecting primitive AABBs.

    Validity is analytic for every supplied AABB, not just sampled corners.
    Bounds are unexpanded, with only 1 mm outward rounding in Y.
    """
    b=boxes.reshape(-1,2,3)
    xmin=np.floor(b[:,0,0].min()/xstep)*xstep;xmax=np.ceil(b[:,1,0].max()/xstep)*xstep
    zmin=np.floor(b[:,0,2].min()/zstep)*zstep;zmax=np.ceil(b[:,1,2].max()/zstep)*zstep
    slabs=[]
    for z in np.arange(zmin,zmax-1e-8,zstep):
        for x in np.arange(xmin,xmax-1e-8,xstep):
            use=(b[:,0,0]<=x+xstep+1e-9)&(b[:,1,0]>=x-1e-9)&(b[:,0,2]<=z+zstep+1e-9)&(b[:,1,2]>=z-1e-9)
            if not use.any():continue
            lo=np.floor(b[use,0,1].min()*1000)/1000
            hi=np.ceil(b[use,1,1].max()*1000)/1000
            slabs.append([round(x,6),round(lo,6),round(z,6),round(x+xstep,6),round(hi,6),round(z+zstep,6)])
    return np.asarray(slabs)


def profile():
    OUT.mkdir(exist_ok=True,parents=True)
    paths=['office.xml','scene.xml','robot/go2.xml','robot/sensors.xml','locomotion.py']
    hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in paths}
    records,events,geoms=collect()
    low=np.concatenate([records[k] for k in ['recorded_underdesk','forward','reverse']])
    general=np.concatenate(list(records.values()))
    all_profiles={'low_speed_straight':low,'general_slow':general}
    report={'source_hashes':hashes,'independent_runs':events,'original_collision_geometries':geoms,'profiles':{}}
    arrays={}
    for name,b in all_profiles.items():
        slabs=fit(b)
        arrays[name+'_slabs']=slabs
        arrays[name+'_bounds']=b
        ext=np.stack((b[:,:,0,:].min(axis=(0,1)),b[:,:,1,:].max(axis=(0,1))))
        report['profiles'][name]={'states':len(b),'aabb_count':int(np.prod(b.shape[:2])),
            'raw_global_bounds':ext.tolist(),'raw_width_m':float(ext[1,1]-ext[0,1]),'slabs':len(slabs)}
    np.savez_compressed(OUT/'profile_data.npz',**arrays)
    assert hashes=={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in paths}
    (OUT/'profile_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['profiles'],indent=2));return report


def append_negative_profiles():
    """Append signed holdouts, first certify the old raw union, then conservatively refit.

    Low profile is kept byte-for-byte. The online model is changed only if the
    old general raw certificate fails: no uncertainty margin is spent on fitting.
    """
    import ast
    from exploration.body_envelope import BodyEnvelope
    previous_report=json.loads((OUT/'profile_report.json').read_text())
    if 'negative_holdout_revision' in previous_report:
        raise ValueError('Negative states already appended; use --profile for a complete fresh profiling run')
    paths=['office.xml','scene.xml','robot/go2.xml','robot/sensors.xml','locomotion.py']
    hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in paths}
    records,events,_=collect([('yaw_negative',(0,0,-.2),8),('side_negative',(0,-.15,0),5)],False)
    old=BodyEnvelope('general_slow')
    proof={k:old.certify_aabbs(v.reshape(-1,2,3)) for k,v in records.items()}
    # Partial failure certificates deliberately stop after the first batch with
    # missing AABBs. A failure means raw geometry is missing, regardless of padding.
    newbounds=np.concatenate(list(records.values()))
    with np.load(OUT/'profile_data.npz') as data:
        arrays={k:data[k] for k in data.files}
    low_hash=hashlib.sha256(arrays['low_speed_straight_slabs'].tobytes()).hexdigest()
    arrays['general_slow_bounds']=np.concatenate((arrays['general_slow_bounds'],newbounds))
    arrays['general_slow_slabs']=fit(arrays['general_slow_bounds'])
    np.savez_compressed(OUT/'profile_data.npz',**arrays)
    model=ROOT/'exploration/body_envelope.py';text=model.read_text();tree=ast.parse(text)
    assignment=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_RAW' for t in n.targets))
    raw=ast.literal_eval(assignment.value)
    before_low=repr(raw['low_speed_straight'])
    raw['general_slow']=arrays['general_slow_slabs'].tolist()
    literal='_RAW = {\n'+''.join(repr(k)+': '+repr(v)+',\n' for k,v in raw.items())+'}'
    lines=text.splitlines(keepends=True)
    model.write_text(''.join(lines[:assignment.lineno-1])+literal+'\n'+''.join(lines[assignment.end_lineno:]))
    assert before_low==repr(raw['low_speed_straight'])
    assert low_hash==hashlib.sha256(arrays['low_speed_straight_slabs'].tobytes()).hexdigest()
    r=json.loads((OUT/'profile_report.json').read_text());r['independent_runs'].update(events)
    b=arrays['general_slow_bounds'];ext=np.stack((b[:,:,0,:].min(axis=(0,1)),b[:,:,1,:].max(axis=(0,1))))
    r['profiles']['general_slow']=dict(states=len(b),aabb_count=int(np.prod(b.shape[:2])),raw_global_bounds=ext.tolist(),raw_width_m=float(ext[1,1]-ext[0,1]),slabs=len(arrays['general_slow_slabs']))
    r['negative_holdout_revision']=dict(old_raw_certificates=proof,low_slabs_sha256=low_hash,
        raw_refit_performed=True,margin_budget_unchanged=True,
        note='Negative yaw/side separately simulated; no mixed-command claims')
    r['source_hashes_negative_revision']=hashes
    assert hashes=={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in paths}
    (OUT/'profile_report.json').write_text(json.dumps(r,indent=2)+'\n')
    print('Old raw holdout certificates:',json.dumps(proof,indent=2));print('Updated profile:',r['profiles']['general_slow'])


class InterfaceTests(unittest.TestCase):
    def test_ground_offset_and_yaw(self):
        from exploration.body_envelope import BodyEnvelope
        e=BodyEnvelope('low_speed_straight');self.assertTrue(e.contains([[0,0,.3]])[0])
        self.assertFalse(e.contains([[1,1,.3]])[0])
        class Grid:
            origin=np.array([-1.,-1.,-.2]);resolution=.05;shape=(40,40,24)
        a=e.cells(Grid(),0,0,0,0);b=e.cells(Grid(),0,0,0,.1)
        self.assertTrue(len(a)>0);np.testing.assert_array_equal(b,a+[0,0,2])
    def test_yaw_localization_and_tracking_budget(self):
        from exploration.body_envelope import BodyEnvelope
        e=BodyEnvelope('low_speed_straight')
        rng=np.random.default_rng(12)
        pick=rng.integers(0,len(e.raw),2000)
        p=e.raw[pick,0]+rng.random((len(pick),3))*(e.raw[pick,1]-e.raw[pick,0])
        delta=e.margins.yaw_radians
        c,s=np.cos(delta),np.sin(delta)
        q=p@np.array([[c,s,0],[-s,c,0],[0,0,1.]])
        for sign in (-1,1):
            shift=sign*(e.margins.tracking_xy+e.margins.localization_xy+e.margins.model_sampling_xy)
            q1=q+[shift,shift,sign*e.margins.vertical]
            self.assertTrue(e.contains(q1).all())

    def test_cells_conservatively_cover_analytic_boxes(self):
        from exploration.body_envelope import BodyEnvelope
        e=BodyEnvelope('low_speed_straight')
        class Grid:
            origin=np.array([-1.,-1.,-.2]);resolution=.025;shape=(80,80,45)
        yaw=.37;c,s=np.cos(yaw),np.sin(yaw)
        vox=set(map(tuple,e.cells(Grid(),0,0,yaw,0)))
        rng=np.random.default_rng(51);pick=rng.integers(0,len(e.primitives),5000)
        p=e.primitives[pick,0]+rng.random((len(pick),3))*(e.primitives[pick,1]-e.primitives[pick,0])
        p=p@np.array([[c,s,0],[-s,c,0],[0,0,1.]])
        ids=np.floor((p-Grid.origin)/Grid.resolution).astype(int)
        self.assertTrue(all(tuple(v) in vox for v in ids))
        class Small:
            origin=np.array([0.,0.,0.]);resolution=.05;shape=(2,2,2)
        with self.assertRaises(ValueError):e.cells(Small(),0,0,0,0)

    def test_raw_partition_certificate_rejects_missing_limb(self):
        from exploration.body_envelope import BodyEnvelope
        e=BodyEnvelope('low_speed_straight')
        result=e.certify_aabbs(np.array([[[0,0,.2],[.01,.01,.21]],[[2,2,2],[2.1,2.1,2.1]]]))
        self.assertFalse(result['all_contained'])

    def test_bad_profile(self):
        from exploration.body_envelope import BodyEnvelope
        with self.assertRaises(ValueError):BodyEnvelope('run_fast')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--profile',action='store_true');parser.add_argument('--validate',action='store_true');parser.add_argument('--append-negative',action='store_true');args=parser.parse_args()
    if args.profile:profile()
    if args.append_negative:append_negative_profiles()
    if args.validate:
        from exploration.body_envelope import BodyEnvelope
        data=np.load(OUT/'profile_data.npz');result={}
        for name in ('low_speed_straight','general_slow'):
            env=BodyEnvelope(name);b=data[name+'_bounds'];proof=env.certify_aabbs(b.reshape(-1,2,3));assert proof['all_contained'],proof
            result[name]=dict(proof,**env.summary())
        (OUT/'validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    if not args.profile and not args.validate and not args.append_negative:unittest.main(argv=[sys.argv[0]])
