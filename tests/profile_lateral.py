"""MuJoCo CTS qualification for pure +/-0.15 m/s observation steps.

Offline only. Use independent schedules against the frozen fast RAW envelope.
All phases include the real feedback controller, transitions and braking.
"""
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from profile_cruise import ROOT, DT, FEET, axes, bounds, certify, load, Locomotion, sha

FAST = json.loads((ROOT/'exploration/fast_tiles.json').read_text())
ZERO = (0.,0.,0.)
SPEED = .15


def simulate(item):
    sign, yaw, duration, entry, exit_cmd, hold = item
    m,d=load()
    ids=np.flatnonzero(np.isin(m.geom_group,[2,3]) & (m.geom_contype!=0))
    assert len(ids)==34 and m.nu==12 and m.opt.timestep==DT
    # Place the model once in the open test aisle. No feedback from this
    # fixture is available to exploration, observation selection or mapping.
    d.qpos[:2]=(sign*(.33 if hold else .38),-.32)
    d.qpos[3:7]=[math.cos(yaw/2),0.,0.,math.sin(yaw/2)]
    mj.mj_forward(m,d)
    ctrl=Locomotion(m,d)
    schedule=[(4.,ZERO),(.724 if hold else .86,entry),(.82 if hold else .8,ZERO),
              (duration,(0.,sign*SPEED,0.)),(.8,ZERO),(.946,exit_cmd),(1.,ZERO)]
    counts=[round(t/DT) for t,_ in schedule]
    boxes=np.empty((sum(counts),len(ids),2,3))
    points=[]
    hits=set()
    fall=False
    for (_,cmd),steps in zip(schedule,counts):
        for _ in range(steps):
            ctrl.step(*cmd)
            mj.mj_forward(m,d)
            assert not d.qfrc_applied.any() and not d.xfrc_applied.any() and np.isfinite(d.qpos).all()
            R=d.body('base_link').xmat.reshape(3,3)
            fall |= bool(not .18<d.qpos[2]<.48 or R[2,2]<.85)
            for ct in d.contact:
                pair={m.geom(ct.geom1).name,m.geom(ct.geom2).name}
                if 'floor' not in pair or not FEET.intersection(pair):
                    hits.add(tuple(sorted(pair)))
            boxes[len(points)]=bounds(m,d,ids)
            points.append([*d.qpos[:2],math.atan2(R[1,0],R[0,0]),*d.qvel[:2],d.qvel[5]])
    data=np.asarray(points)
    data[:,2]=np.unwrap(data[:,2])
    start=sum(counts[:3])-1
    end=start+counts[3]
    stop=data[end:end+counts[4]+1]
    path=data[start:end+counts[4]+1]
    xy=(path[:,:2]-path[0,:2])@axes(path[0,2])
    brake=(stop[:,:2]-stop[0,:2])@axes(stop[0,2])
    moving=np.flatnonzero((np.linalg.norm(stop[:,3:5],axis=1)>.02)|(abs(stop[:,5])>.05))
    proof=certify(np.array(FAST['raw']),boxes)
    return dict(holdout=hold,sign=sign,yaw=yaw,schedule=schedule,steps=len(data),
                aabbs_sha256=sha(boxes),containment=proof,contacts=sorted(hits),fell=fall,
                peak_drift_m=float(abs(xy[:,0]).max()),peak_yaw_rad=float(abs(path[:,2]-path[0,2]).max()),
                advance_m=float(sign*xy[-1,1]),brake_m=float(np.linalg.norm(brake,axis=1).max()),
                settle_s=float((moving[-1]+1)*DT) if len(moving) else 0.)


def main():
    assert __debug__ and FAST['validated'] and sha(FAST['raw'])==FAST['raw_sha256']
    names=['robot/go2.xml','robot/sensors.xml','locomotion_assets/go2_cts_150k.npz','locomotion.py',
           'tests/profile_lateral.py','exploration/fast_tiles.json','tests/profile_cruise.py','tests/test_body_envelope.py']
    hashes={k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in names}
    assert all(hashes[k]==FAST['source_sha256'][k] for k in names if k in FAST['source_sha256'])
    cases=[]
    for sign in (-1,1):
        turn=(0.,0.,sign*.20)
        for hold,durations in [(False,(.30,2.7,4.5)),(True,(.524,3.172,4.362))]:
            for i,(a,b) in enumerate(((ZERO,(.5,0.,0.)),(turn,(.15,0.,0.)),((.5,0.,0.),turn))):
                cases.append((sign,math.pi/2+(.092 if hold else 0.),durations[i],a,b,hold))
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(simulate,cases))
    valid=all(r['containment']['all_raw_contained'] and not r['contacts'] and not r['fell']
              and r['peak_drift_m']<=.08 and r['peak_yaw_rad']<=.10 and r['brake_m']<=.08
              and r['settle_s']<=.60 and r['advance_m']>0. for r in rows)
    print(json.dumps(dict(validated=valid,empirical_only=True,speed_mps=SPEED,settling_s=.8,
                          max_command_s=4.5,expanded_sha256=FAST['expanded_sha256'],
                          source_sha256=hashes,cases=rows),indent=2,allow_nan=False))
    if not valid:
        raise SystemExit('qualification failed')


if __name__=='__main__':
    main()
