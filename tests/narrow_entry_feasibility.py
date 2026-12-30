"""Offline entry-normalization feasibility experiment; NOT a profile certificate.

From workspace root: OPENBLAS_NUM_THREADS=1 /home/chudy/miniconda3/envs/unitree-rl/bin/python -B tests/narrow_entry_feasibility.py

Initial pose is chosen in the wide central aisle. Afterwards ONLY Locomotion.step
advances the original robot; in the special zero-speed phase only _hold_target
moves. No qpos writes after initialization, no external forces, no ROS, no scene
changes. Arc probes are deliberately diagnostic, not authorized commands.
"""
from pathlib import Path
import hashlib,json,math,sys
import numpy as np
import mujoco as mj

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from run_office import load
from locomotion import Locomotion
from test_body_envelope import bounds,fit
from profile_cruise import expand,merge,axes
from exploration.body_envelope import BodyEnvelope
from exploration.cruise import CruiseEnvelope

OUT=ROOT/'tests/narrow_entry_results'
DT=.002
FILES=['office.xml','scene.xml','robot/go2.xml','robot/sensors.xml','locomotion.py',
       'exploration/body_envelope.py','exploration/cruise_tiles.json','tests/narrow_entry_feasibility.py']


def hashes():return {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in FILES}


class Union:
    """Full containment using the orthogonal partition of ALL box boundaries.

    AABB not covered iff it extends outside the lattice or overlaps any empty
    positive-volume subcell. The 3D prefix sum counts those cells exactly even
    when expanded boxes overlap. This never checks just the corners.
    """
    def __init__(self,b):
        self.cuts=[np.unique(b[:,:,k]) for k in range(3)]
        grid=np.zeros(tuple(map(len,self.cuts)),np.int32)
        for lo,hi in b:
            cells=tuple(slice(np.searchsorted(c,a),np.searchsorted(c,z)) for c,a,z in zip(self.cuts,lo,hi))
            grid[cells]=1
        grid[1:,1:,1:]=1-grid[:-1,:-1,:-1]
        grid[0,:,:]=0;grid[:,0,:]=0;grid[:,:,0]=0
        for k in range(3):np.cumsum(grid,axis=k,dtype=np.int32,out=grid)
        self.table=grid

    def check(self,boxes):
        q=boxes.reshape(-1,2,3);assert np.isfinite(q).all() and np.all(q[:,1]>q[:,0])
        lo=[];hi=[];bad=np.zeros(len(q),bool)
        for k,c in enumerate(self.cuts):
            a=np.searchsorted(c,q[:,0,k],side='right')-1
            z=np.searchsorted(c,q[:,1,k],side='left')
            bad |= (a<0)|(z>=len(c))
            lo.append(np.clip(a,0,len(c)-1));hi.append(np.clip(z,0,len(c)-1))
        count=np.zeros(len(q),np.int32)
        for mask in range(8):
            ids=tuple((hi if mask&(1<<k) else lo)[k] for k in range(3))
            count+=(1 if bin(mask).count('1')%2 else -1)*self.table[ids]
        assert np.all(count>=0)
        return (bad|(count>0)).reshape(boxes.shape[:2])


def run(case,sign,vx,wz,unions):
    m,d=load();ids=np.flatnonzero(np.isin(m.geom_group,[2,3])&(m.geom_contype!=0))
    assert m.opt.timestep==DT and len(ids)==34
    yaw0=-sign*.7;home=d.qpos[7:].copy()
    d.qpos[:2]=[-2.6,0.];d.qpos[3:7]=[math.cos(yaw0/2),0.,0.,math.sin(yaw0/2)];mj.mj_forward(m,d)
    ctl=Locomotion(m,d);phases=[('startup',4,0.,0.)]
    if sign:phases.extend([('turn',4,0.,sign*.20),('hold',1,0.,0.),('normalize',3,0.,0.),('settle',1,0.,0.)])
    phases.append(('advance',10,vx,wz));phase_stats=[];contacts=[];fall=False
    n=sum(round(p[1]/DT) for p in phases);b=np.empty((n,len(ids),2,3));j=0
    for phase,duration,u,w in phases:
        start=j;length=round(duration/DT);xy0=d.qpos[:2].copy()
        R=d.body('base_link').xmat;heading0=math.atan2(R[3],R[0]);A=axes(heading0)
        if phase=='normalize':
            assert ctl._idle;old=ctl._hold_target.copy()
        if phase=='advance':
            assert ctl._idle
            for item in (ctl._policy.history,ctl._action,ctl._trim,ctl.command):item.fill(0.)
            qstart=d.qpos[7:].copy();entry=j-round(.1/DT)
        trace=np.empty((length,5))
        for k in range(length):
            if phase=='normalize':
                assert ctl._idle;alpha=(k+1)/length
                ctl._hold_target[:]=(1-alpha)*old+alpha*home
            t=d.time;ctl.step(u,0.,w);mj.mj_forward(m,d)
            assert abs(d.time-t-DT)<1e-10 and not d.qfrc_applied.any() and not d.xfrc_applied.any()
            R=d.body('base_link').xmat
            fall |= bool(not .18<d.qpos[2]<.48 or R[8]<.85 or not np.isfinite(d.qpos).all())
            for ct in d.contact:
                pair={m.geom(ct.geom1).name,m.geom(ct.geom2).name}
                if not ('floor' in pair and pair.intersection({'FL','FR','RL','RR'})) and len(contacts)<10:
                    contacts.append(dict(t=float(d.time),pair=sorted(pair)))
            b[j]=bounds(m,d,ids);j+=1
            trace[k,:2]=(d.qpos[:2]-xy0)@A
            trace[k,2:]=[math.atan2(R[3],R[0]),math.atan2(R[7],R[8]),math.asin(-R[6])]
        yaw=np.unwrap(trace[:,2])-heading0
        phase_stats.append(dict(phase=phase,start_step=start,end_step=j,duration_s=duration,vx=u,wz=w,
           forward_m=float(trace[-1,0]),lateral_m=float(trace[-1,1]),peak_lateral_m=float(abs(trace[:,1]).max()),
           initial_yaw_rad=heading0,final_yaw_rad=float(trace[-1,2]),delta_yaw_rad=float(yaw[-1]),
           peak_delta_yaw_rad=float(abs(yaw).max()),max_abs_roll_rad=float(abs(trace[:,3]).max()),
           max_abs_pitch_rad=float(abs(trace[:,4]).max()),final_xyz=d.qpos[:3].tolist(),
           joint_max_abs_error_vs_home_rad=float(abs(d.qpos[7:]-home).max()),
           final_xy_speed_mps=float(np.linalg.norm(d.qvel[:2])),final_yaw_rate_rps=float(d.qvel[5])))
    assert j==n
    stats={}
    for key,union in unions.items():
        fail=union.check(b)
        for phase in phase_stats:
            sl=fail[phase['start_step']:phase['end_step']]
            phase.setdefault('failed_aabbs',{})[key]=int(sl.sum())
        hit=np.argwhere(fail[entry:]);detail=None
        if len(hit):
            row,col=hit[0];id=int(ids[col]);detail=dict(t_from_advance_s=(float(row)+1)*DT-.1,
                geom=id,body=m.body(m.geom_bodyid[id]).name,aabb=b[entry+row,col].tolist())
        stats[key]=dict(whole_failed=int(fail.sum()),entry_and_advance_failed=int(fail[entry:].sum()),
                        advance_failed=int(fail[-5000:].sum()),first_entry_failure=detail)
    record=dict(name=case,sign=sign,initial_yaw_rad=yaw0,steps=n,primitive_count=len(ids),
                total_aabbs=n*len(ids),entry_aabbs=(n-entry)*len(ids),phases=phase_stats,
                containment=stats,contacts=contacts,fall=fall,entry_angles_rad=qstart.tolist(),
                entry_versus_home_max_rad=float(abs(qstart-home).max()))
    print(case,phase_stats[-1]['forward_m'],phase_stats[-1]['peak_lateral_m'],
          {key:v['entry_and_advance_failed'] for key,v in stats.items()},contacts,fall,flush=True)
    return record,b[entry:].copy()


def main():
    OUT.mkdir(exist_ok=True);before=hashes();low=BodyEnvelope('low_speed_straight');cruise=CruiseEnvelope()
    unions=dict(low_raw=Union(low.raw),low_expanded=Union(low.primitives),cruise_expanded=Union(cruise.primitives))
    cases=[('baseline',0,.15,0.),('left',1,.15,0.),('right',-1,.15,0.),
           ('arc_plus',0,.12,.02),('arc_minus',0,.12,-.02)]
    data=[];slabs=[];widths={}
    for i,case in enumerate(cases):
        rec,b=run(*case,unions);data.append(rec)
        rec['entry_versus_baseline_max_rad']=float(abs(np.asarray(rec['entry_angles_rad'])-data[0]['entry_angles_rad']).max())
        # Include only the final 0.10 s of entry hold and 10s forward motion.
        # Add guard before outward quantization, NOT out of the margin budget.
        b[:, :,0]-=.003;b[:,:,1]+=.003;slabs.append(fit(b))
        if i in (2,4):
            raw=merge(low.raw,*slabs);tiles=expand(raw,low.margins)
            width=float(tiles[:,1,1].max()-tiles[:,0,1].min())
            widths['including_arc_probes' if i==4 else 'straight_only']=dict(raw_tiles=len(raw),
                width_m=width,total_gap_m=.514-width,less_than_494mm=width<.494)
    report=dict(authorized_for_navigation=False,source_sha256=before,sources_identical=hashes()==before,
                cases=data,diagnostic_fit=widths,guard_xyz_m=.003,all_original_margins=vars(low.margins),
                method='full analytic AABBs, exact 3D orthogonal subdivision of closed box union + empty-cell integral queries',
                caveat='all cases in wide aisle, not a doorway. Expanded inclusion cannot spend safety margins; no holdout. Arcs are probes only.')
    assert report['sources_identical'];(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(widths,indent=2))


if __name__=='__main__':main()
