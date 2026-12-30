"""Independent fast CTS experiment. Run from root: OPENBLAS_NUM_THREADS=1 /home/chudy/miniconda3/envs/unitree-rl/bin/python -B tests/profile_fast.py
Only simulated motor torques after initialization. This is NOT navigation authorization.
"""
import json,math,hashlib,sys,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.dont_write_bytecode=True
import numpy as np
import mujoco as mj
from profile_cruise import (ROOT,DT,FEET,STEP,axes,sha,merge,fit_new,certify,expand,braking,
                            load,bounds,Locomotion,FILES,BodyEnvelope,FIT_GUARD)
OUT=ROOT/'tests/fast_results'
FILE=ROOT/'exploration/fast_tiles.json'
legacy=json.loads((ROOT/'exploration/cruise_tiles.json').read_text())
cruise=np.asarray(legacy['raw'],float)
TRAIN={
 'straight':[(9.,.5,0)],
 'fast_stop_restart':[(2.304,.5,0),(1.13,0,0),(2.46,.5,0)],
 'cruise':[(1.8,.25,0),(2.74,.5,0),(1.94,.25,0),(2.152,.5,0)],
 'approach':[(2.52,.15,0),(2.11,.5,0),(1.81,.15,0),(1.47,.5,0)],
 'turn_left':[(2.52,.5,0),(1.13,0,.2),(1.85,.5,0),(1.14,0,-.2),(1.51,.15,0)],
 'turn_right':[(2.76,.5,0),(1.21,0,-.2),(1.91,.5,0),(1.27,0,.2),(1.83,.25,0)],
 'turn_stop':[(1.45,0,.2),(1.26,0,0),(2.782,.5,0),(1.132,0,0),(1.74,0,-.2),(1.57,.5,0)],
 'brake_shift':[(2.64,.5,0),(1.124,0,0),(1.54,.25,0),(1.11,0,0),(2.124,.5,0),(1.55,.15,0)],
 'turn_start':[(1.374,0,-.2),(1.894,.5,0),(1.292,0,.2),(2.336,.5,0)],
 'short':[(.544,.5,0),(1.184,0,0),(.678,.5,0),(.59,.15,0),(1.23,.5,0),(1.25,0,0),(1.208,.5,0)]}
HOLD={
 'reverse_axis':[(8.418,.5,0)],
 'alt_cruise':[(2.338,.5,0),(1.452,.25,0),(2.098,.5,0),(1.322,.15,0)],
 'alt_slow':[(1.268,.15,0),(1.968,.5,0),(1.018,.15,0),(1.488,.25,0),(1.732,.5,0)],
 'alt_left':[(1.418,.25,0),(1.598,.5,0),(1.23,0,.2),(1.816,.5,0),(1.39,0,-.2),(1.876,.5,0)],
 'alt_right':[(1.02,0,-.2),(2.422,.5,0),(1.32,0,.2),(2.288,.5,0),(1.322,.25,0)],
 'alt_restart':[(1.886,.5,0),(1.294,0,0),(1.272,0,-.2),(1.116,0,0),(2.23,.5,0)],
 'alt_emergency':[(.944,.5,0),(1.284,0,0),(2.458,.5,0),(1.476,0,0),(1.974,.5,0)]}

# Same 2 ms joint-only simulator loop as profile_cruise.simulate, with the
# additional request and a separate legacy full-box inclusion check.
def simulate(item):
    name, phases, start, frozen = item
    m,d=load();ids=np.flatnonzero(np.isin(m.geom_group,[2,3]) & (m.geom_contype!=0))
    assert len(ids)==34 and m.nu==12 and m.opt.timestep==DT
    # The ONLY base state write is at initialization, before constructing CTS.
    d.qpos[:2]=start[:2];d.qpos[3:7]=[math.cos(start[2]/2),0.,0.,math.sin(start[2]/2)]
    mj.mj_forward(m,d);ctrl=Locomotion(m,d)
    schedule=[(4.,0.,0.)]+phases+[(2.,0.,0.)]
    lengths=[round(t/DT) for t,_,_ in schedule]
    boxes=np.empty((sum(lengths),len(ids),2,3));state=np.empty((len(boxes)+1,8))
    state[0]=[d.qpos[0],d.qpos[1],start[2],0.,0.,0.,0.,0.]
    j=0;contacts=[];fall=False;minfeet=4
    for (_,vx,wz),steps in zip(schedule,lengths):
        assert vx*wz==0 and vx in (0.,.15,.25,.50) and abs(wz)<=.2
        for _ in range(steps):
            before=d.time;ctrl.step(vx,0.,wz);mj.mj_forward(m,d)
            assert abs(d.time-before-DT)<1e-10 and not d.qfrc_applied.any() and not d.xfrc_applied.any()
            R=d.body('base_link').xmat.reshape(3,3)
            yaw=math.atan2(R[1,0],R[0,0]);roll=math.atan2(R[2,1],R[2,2]);pitch=math.asin(-R[2,0])
            assert np.isfinite(d.qpos).all()
            fall |= bool(not .18<d.qpos[2]<.48 or R[2,2]<.85)
            feet=set()
            for ct in d.contact:
                pair={m.geom(ct.geom1).name,m.geom(ct.geom2).name}
                if 'floor' in pair and FEET.intersection(pair):feet.update(FEET.intersection(pair))
                elif len(contacts)<20: contacts.append(dict(time=float(d.time),geoms=sorted(pair)))
            minfeet=min(minfeet,len(feet))
            boxes[j]=bounds(m,d,ids)
            j+=1;state[j]=[d.qpos[0],d.qpos[1],yaw,*d.qvel[:2],d.qvel[5],roll,pitch]
    state[:,2]=np.unwrap(state[:,2]);cursor=0;segments=[];stops=[]
    for h,((_,vx,wz),steps) in enumerate(zip(schedule,lengths)):
        samples=state[cursor:cursor+steps+1];cursor+=steps
        rel=(samples[:,:2]-samples[0,:2])@axes(samples[0,2])
        seg=dict(start_s=(cursor-steps)*DT,duration_s=steps*DT,vx_mps=vx,wz_rps=wz,
                 forward_m=float(rel[-1,0]),lateral_m=float(rel[-1,1]),
                 max_abs_lateral_m=float(abs(rel[:,1]).max()),delta_yaw_rad=float(samples[-1,2]-samples[0,2]))
        segments.append(seg)
        if vx or wz:
            steady=samples[min(round(.6/DT),steps//2):]
            c,s=np.cos(steady[:,2]),np.sin(steady[:,2]);speed=steady[:,3]*c+steady[:,4]*s
            seg.update(mean_body_vx_mps=float(speed.mean()),mean_wz_rps=float(steady[:,5].mean()),
                       steady_samples=len(steady),steady_bias_mps=float(speed.mean()-vx))
        elif h:
            # Worst excursion, not just the final signed position. Use the yaw
            # AT REQUEST and include any delay until the next 50 Hz policy tick.
            moving=(np.linalg.norm(samples[:,3:5],axis=1)>.02)|(abs(samples[:,5])>.05)
            last=np.flatnonzero(moving);settle=int(last[-1]+1) if len(last) else 0
            settled=bool(steps-settle>=round(.2/DT))
            prev=schedule[h-1]
            stops.append(dict(from_vx_mps=prev[1],from_wz_rps=prev[2],stop_time_s=seg['start_s'],
                start_speed_mps=float(np.linalg.norm(samples[0,3:5])),settled=settled,
                settle_s=settle*DT if settled else None,
                peak_forward_m=float(rel[:,0].max()),peak_abs_side_m=float(abs(rel[:,1]).max()),
                peak_abs_yaw_rad=float(abs(samples[:,2]-samples[0,2]).max()),
                final_forward_m=seg['forward_m'],final_side_m=seg['lateral_m']))
    legacy=certify(cruise,boxes)
    tiles=fit_new(boxes) if frozen is None and not legacy['all_raw_contained'] else None
    profile=(merge(cruise,tiles) if tiles is not None else cruise) if frozen is None else frozen
    proof=certify(profile,boxes)
    rec=dict(case=name,start_xy_yaw=start,steps=len(boxes),seconds=DT*len(boxes),
        primitive_count=len(ids),aabbs_sha256=sha(boxes),nonfoot_contacts=contacts,fall=fall,
        min_supporting_feet=minfeet,max_abs_roll_rad=float(abs(state[:,6]).max()),
        max_abs_pitch_rad=float(abs(state[:,7]).max()),segments=segments,stops=stops,
        cruise_certificate=legacy,raw_certificate=proof,certificate_against='frozen_raw' if frozen is not None else 'per_case_raw_then_union')
    return rec,tiles



def sources():
    return {k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in FILES+('exploration/cruise_tiles.json','tests/profile_fast.py','exploration/body_envelope.py') if 'diagnostics.npz' not in k}

def run(workers):
    OUT.mkdir(exist_ok=True);old=BodyEnvelope('general_slow');h=sources()
    assert legacy['validated'] and sha(cruise)==legacy['raw_sha256'] and sha(old.raw)==legacy['base_general_slow_raw_sha256']
    assert vars(old.margins)==legacy['margins'] and sha(expand(cruise,old.margins))==legacy['expanded_sha256']
    for k in ('robot/go2.xml','robot/sensors.xml','scene.xml','office.xml','locomotion.py','locomotion_assets/go2_cts_150k.npz'):assert h[k]==legacy['source_sha256'][k]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        train=list(pool.map(simulate,[(k,v,(-2.65,-.20,0.),None) for k,v in TRAIN.items()]))
        added=[x for _,x in train if x is not None]
        raw=merge(cruise,*added) if added else cruise.copy()
        raw.setflags(write=False);frozen=sha(raw);expanded=expand(raw,old.margins)
        print('FROZEN',frozen,len(raw),'legacy training misses',[(r['case'],r['cruise_certificate']['failed_aabbs']) for r,_ in train],flush=True)
        preserved=all(((expanded[:,0]<=l+1.e-12).all(1)&(expanded[:,1]>=u-1.e-12).all(1)).any() for l,u in expand(cruise,old.margins))
        union=certify(raw,np.vstack([cruise]+added));assert preserved and union['all_raw_contained']
        held=list(pool.map(simulate,[(k,v,(2.55,-.15,math.pi+(-.046 if i%2 else .038)),raw) for i,(k,v) in enumerate(HOLD.items())]))
    assert sha(raw)==frozen and h==sources()
    fit=[r for r,_ in train];test=[r for r,_ in held];cases=fit+test
    speed=[braking(cases,v) for v in (.15,.25,.5)]
    valid=all(r['raw_certificate']['all_raw_contained'] and not r['nonfoot_contacts'] and not r['fall'] for r in cases) and all(s['all_settled'] for s in speed)
    minimum={.15:1.12,.25:1.20,.5:1.40}  # Never weaken previously established runtime guards.
    horizon={str(s['command_mps']):max(minimum[s['command_mps']],math.ceil(10*(.45+s['worst']['settle_s']+.25))/10) if s['all_settled'] else None for s in speed}
    summary=dict(profile='general_fast',validated=valid,raw_sha256=frozen,expanded_sha256=sha(expanded),source_sha256=h,margins=vars(old.margins),base_general_slow_raw_sha256=sha(old.raw),base_general_cruise_raw_sha256=sha(cruise),raw_tiles=len(raw),width_m=float(expanded[:,1,1].max()-expanded[:,0,1].min()),expanded_bounds_m=[expanded[:,0].min(0).tolist(),expanded[:,1].max(0).tolist()],limits=dict(forward_mps=[.15,.25,.5],yaw_limit_rps=.2,mixed_commands=False,reverse_limit_mps=0.,lateral_limit_mps=0.),training_aabbs=sum(34*r['steps'] for r in fit),holdout_aabbs=sum(34*r['steps'] for r in test),empirical_only=True,grants_navigation_permission=False,fit_guard_xyz_m=FIT_GUARD.tolist(),tile_xz_m=STEP,suggested_min_horizon_s=horizon)
    report=dict(**summary,cruise_expanded_preserved=preserved,training_union_proof=union,fit_cases=fit,holdout_cases=test,tracking_and_stops=speed,steps=sum(r['steps'] for r in cases),assumed_max_stale_age_s=.45,extra_stop_reserve_s=.25,mujoco=mj.__version__,numpy=np.__version__)
    if valid:
        FILE.write_text(json.dumps(dict(**summary,raw=raw.tolist()),indent=2,allow_nan=False)+'\n');report['tiles_file_sha256']=hashlib.sha256(FILE.read_bytes()).hexdigest()
    (OUT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(valid,summary['width_m'],speed[-1],horizon,[(r['case'],r['raw_certificate']['failed_aabbs'],len(r['nonfoot_contacts']),r['fall']) for r in cases]);return valid
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=5)
    if not run(p.parse_args().workers):raise SystemExit('Not qualified; see report')
