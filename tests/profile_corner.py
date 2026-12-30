"""Offline only. OPENBLAS_NUM_THREADS=1 /home/chudy/miniconda3/envs/unitree-rl/bin/python -B tests/profile_corner.py

All control after initialization uses the existing 12 joint CTS interface only.
For each requested arc the ideal reference starts at its measured entry pose.
Tracking envelopes are reported separately, not consumed from body margins.
"""
import argparse,hashlib,json,math,sys
from concurrent.futures import ProcessPoolExecutor
sys.dont_write_bytecode=True
import numpy as np
import mujoco as mj
from profile_cruise import (ROOT,DT,FEET,STEP,axes,sha,merge,fit_new,certify,expand,
                            load,bounds,Locomotion,BodyEnvelope,FIT_GUARD)
OUT=ROOT/'tests/corner_results';FILE=ROOT/'exploration/corner_tiles.json'
legacy=json.loads((ROOT/'exploration/fast_tiles.json').read_text());fast=np.asarray(legacy['raw'],float)
RATES=(.18,.10,.05,-.18,-.10,-.05)


def cases(hold):
    for i,w in enumerate(RATES):
        s=math.copysign(1,w)
        if not hold:
            phases=[(1.86,.15,0),(3.72,.12,w),(1.31,0,0),(1.17,0,-s*.2),(2.46,.12,-w),(1.7,.15,0),(.82,0,s*.2),(1.62,.12,w)]
        else:
            phases=[(.946,0,-s*.2),(1.254,0,0),(1.396,.12,w),(1.428,.15,0),(2.374,.12,-w),(.956,0,s*.2),(1.728,.15,0),(2.912,.12,w)]
        yield 'switch_%+.2f'%w,phases
        # Constant-curvature test including ~90-degree nominal turns for .18.
        yield 'sustain_%+.2f'%w,[(1.112 if hold else 1.62,.15,0),(7.914 if hold else 8.74,.12,w)]
    for s in (-1,1):
        phases=[(1.442,.12,.05*s),(2.652,.12,.18*s),(2.144,.12,-.1*s),(1.036,0,0),(1.682,.15,0),(.982,0,.2*s)] if hold else [(1.8,.12,.18*s),(1.5,.12,.1*s),(1.6,.12,.05*s),(1.2,.15,0),(1.2,0,0),(1.,0,-.2*s)]
        yield 'chained_%+d'%s,phases


def simulate(item):
    name,phases,start,frozen=item
    m,d=load();ids=np.flatnonzero(np.isin(m.geom_group,[2,3]) & (m.geom_contype!=0))
    assert len(ids)==34 and m.nu==12 and m.opt.timestep==DT
    d.qpos[:2]=start[:2];d.qpos[3:7]=[math.cos(start[2]/2),0.,0.,math.sin(start[2]/2)]
    mj.mj_forward(m,d);ctrl=Locomotion(m,d)
    schedule=[(4.,0.,0.)]+phases+[(2.,0.,0.)];counts=[round(t/DT) for t,_,_ in schedule]
    boxes=np.empty((sum(counts),len(ids),2,3));state=np.empty((len(boxes)+1,8))
    state[0]=[d.qpos[0],d.qpos[1],start[2],0.,0.,0.,0.,0.]
    j=0;contacts=[];fall=False;minfeet=4
    for (_,vx,wz),steps in zip(schedule,counts):
        assert (vx==.12 and wz in RATES) or (vx==.15 and wz==0) or (vx==0 and abs(wz) in (0,.2))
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
                elif len(contacts)<20:contacts.append(dict(time=float(d.time),geoms=sorted(pair)))
            minfeet=min(minfeet,len(feet));boxes[j]=bounds(m,d,ids)
            j+=1;state[j]=[d.qpos[0],d.qpos[1],yaw,*d.qvel[:2],d.qvel[5],roll,pitch]
    state[:,2]=np.unwrap(state[:,2]);cursor=0;segments=[];stops=[]
    for h,((_,v,w),steps) in enumerate(zip(schedule,counts)):
        samples=state[cursor:cursor+steps+1];cursor+=steps
        rel=(samples[:,:2]-samples[0,:2])@axes(samples[0,2]);da=samples[:,2]-samples[0,2]
        if v or w:
            if v!=.12:continue
            t=DT*np.arange(len(samples));expected=np.column_stack((v/w*np.sin(w*t),v/w*(1-np.cos(w*t))))
            err=rel-expected;cross=-np.sin(w*t)*err[:,0]+np.cos(w*t)*err[:,1]
            xy=np.linalg.norm(err,axis=1);angle=da-w*t;steady=samples[min(round(.6/DT),steps//2):]
            c,s=np.cos(steady[:,2]),np.sin(steady[:,2]);speed=steady[:,3]*c+steady[:,4]*s
            seg=dict(start_s=(cursor-steps)*DT,duration_s=steps*DT,vx_mps=v,wz_rps=w,delta_yaw_rad=float(da[-1]),
                     mean_body_vx_mps=float(speed.mean()),mean_body_vy_mps=float((steady[:,4]*c-steady[:,3]*s).mean()),
                     mean_wz_rps=float(steady[:,5].mean()),steady_samples=len(steady),entry_from=schedule[h-1][1:],
                     peak_xy_m=float(xy.max()),peak_cross_m=float(abs(cross).max()),peak_yaw_rad=float(abs(angle).max()))
            for duration in (.45,1.2,1.4):
                n=round(duration/DT)+1
                seg['window_'+str(duration)]=dict(peak_xy_m=float(xy[:n].max()),peak_cross_m=float(abs(cross[:n]).max()),peak_yaw_rad=float(abs(angle[:n]).max()))
            segments.append(seg)
        elif h:
            moving=(np.linalg.norm(samples[:,3:5],axis=1)>.02)|(abs(samples[:,5])>.05)
            last=np.flatnonzero(moving);settle=int(last[-1]+1) if len(last) else 0
            settled=bool(steps-settle>=round(.2/DT));prev=schedule[h-1]
            stops.append(dict(from_vx_mps=prev[1],from_wz_rps=prev[2],settled=settled,settle_s=settle*DT if settled else None,
                 peak_forward_m=float(rel[:,0].max()),peak_abs_side_m=float(abs(rel[:,1]).max()),peak_abs_yaw_rad=float(abs(da).max())))
    base=certify(fast,boxes);added=fit_new(boxes) if frozen is None and not base['all_raw_contained'] else None
    profile=(merge(fast,added) if added is not None else fast) if frozen is None else frozen
    proof=base if np.array_equal(profile,fast) else certify(profile,boxes)
    rec=dict(case=name,start_xy_yaw=start,schedule=schedule,steps=len(boxes),aabbs_sha256=sha(boxes),nonfoot_contacts=contacts,fall=fall,
             min_supporting_feet=minfeet,max_abs_roll_rad=float(abs(state[:,6]).max()),max_abs_pitch_rad=float(abs(state[:,7]).max()),
             segments=segments,stops=stops,fast_certificate=base,raw_certificate=proof)
    return rec,added


def sources():
    names=tuple(legacy['source_sha256'])+('exploration/fast_tiles.json','tests/profile_corner.py')
    return {k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in names}


def main(workers):
    OUT.mkdir(exist_ok=True);old=BodyEnvelope('general_slow');h=sources()
    assert legacy['validated'] and sha(fast)==legacy['raw_sha256'] and sha(old.raw)==legacy['base_general_slow_raw_sha256']
    assert vars(old.margins)==legacy['margins'] and sha(expand(fast,old.margins))==legacy['expanded_sha256']
    for k,v in legacy['source_sha256'].items():assert h[k]==v,k
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fit=list(pool.map(simulate,[(k,v,(-1.35,-.1,-math.copysign(.36,v[-1][-1])),None) for k,v in cases(False)]))
        added=[x for _,x in fit if x is not None];raw=merge(fast,*added) if added else fast.copy()
        raw.setflags(write=False);frozen=sha(raw);expanded=expand(raw,old.margins)
        print('FROZEN',frozen,len(raw),'training misses',[(r['case'],r['fast_certificate']['failed_aabbs']) for r,_ in fit],flush=True)
        preserved=all(((expanded[:,0]<=l+1.e-12).all(1)&(expanded[:,1]>=u-1.e-12).all(1)).any() for l,u in expand(fast,old.margins))
        union=certify(raw,np.vstack([fast]+added));assert preserved and union['all_raw_contained']
        held=list(pool.map(simulate,[(k,v,(1.35,-.14,math.pi-math.copysign(.277,v[-1][-1])),raw) for k,v in cases(True)]))
    assert sha(raw)==frozen and h==sources()
    train=[r for r,_ in fit];test=[r for r,_ in held];allcases=train+test
    tracking={};stops=[s for r in allcases for s in r['stops']];arcs=[s for s in stops if s['from_vx_mps']==.12]
    for w in RATES:
        segs=[s for r in allcases for s in r['segments'] if s['wz_rps']==w]
        stats={k:float(np.average([s[k] for s in segs],weights=[s['steady_samples'] for s in segs])) for k in ('mean_body_vx_mps','mean_body_vy_mps','mean_wz_rps')}
        for k in ('peak_xy_m','peak_cross_m','peak_yaw_rad'):
            stats[k]=max(s[k] for s in segs)
            for window in ('window_0.45','window_1.2','window_1.4'):stats.setdefault(window,{})[k]=max(s[window][k] for s in segs)
        stats['segments']=len(segs);tracking[str(w)]=stats
    valid=all(r['raw_certificate']['all_raw_contained'] and not r['nonfoot_contacts'] and not r['fall'] for r in allcases) and all(s['settled'] for s in stops)
    worst={k:max(s[k] for s in arcs if s[k] is not None) for k in ('peak_forward_m','peak_abs_side_m','peak_abs_yaw_rad','settle_s')}
    horizon=dict(legacy['suggested_min_horizon_s']);horizon['0.12']=max(1.4,math.ceil(10*(.45+worst['settle_s']+.25))/10)
    limits=dict(legacy['limits'],forward_mps=[.12,.15,.25,.5],mixed_commands=True,mixed_vx_mps=.12,mixed_yaw_rps=list(RATES))
    summary=dict(profile='general_corner',validated=valid,raw_sha256=frozen,expanded_sha256=sha(expanded),source_sha256=h,margins=vars(old.margins),base_general_slow_raw_sha256=sha(old.raw),base_general_cruise_raw_sha256=legacy['base_general_cruise_raw_sha256'],raw_tiles=len(raw),width_m=float(expanded[:,1,1].max()-expanded[:,0,1].min()),expanded_bounds_m=[expanded[:,0].min(0).tolist(),expanded[:,1].max(0).tolist()],limits=limits,training_aabbs=sum(34*r['steps'] for r in train),holdout_aabbs=sum(34*r['steps'] for r in test),empirical_only=True,grants_navigation_permission=False,fit_guard_xyz_m=FIT_GUARD.tolist(),tile_xz_m=STEP,suggested_min_horizon_s=horizon)
    assert set(summary)==set(legacy)-{'raw'}
    report=dict(**summary,fast_raw_sha256=sha(fast),fast_expanded_preserved=preserved,training_union_proof=union,fit_cases=train,holdout_cases=test,tracking=tracking,arc_stops=len(arcs),worst_arc_stop=worst,steps=sum(r['steps'] for r in allcases),assumed_max_stale_age_s=.45,extra_stop_reserve_s=.25,mujoco=mj.__version__,numpy=np.__version__)
    if valid:
        FILE.write_text(json.dumps(dict(**summary,raw=raw.tolist()),indent=2,allow_nan=False)+'\n');report['tiles_file_sha256']=hashlib.sha256(FILE.read_bytes()).hexdigest()
    (OUT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(valid,summary['width_m'],worst,horizon,[(r['case'],r['raw_certificate']['failed_aabbs'],len(r['nonfoot_contacts']),r['fall']) for r in allcases]);return valid
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6)
    if not main(p.parse_args().workers):raise SystemExit('Not qualified; see report')
