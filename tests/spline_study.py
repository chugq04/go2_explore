"""Audit spline proposals, calibrated turns and simulator-applied commands.

The start is the first matching 10 Hz physical sample. We keep the original
planned origin, never fit the trajectory to the robot after execution.
A completed turn is not a coverage or smooth-handoff certificate.
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline


def reference(entry,t):
    # Compare an older controller to its own exact nominal primitive.
    t=np.clip(t,0.,entry['expected_s'])
    x,y,yaw=entry['pose']
    w=entry['omega']
    theta=yaw+w*t
    exact=np.column_stack((x+.12/w*(np.sin(theta)-math.sin(yaw)),
                           y+.12/w*(math.cos(yaw)-np.cos(theta))))
    if 'spline' not in entry:
        return exact,theta
    spec=entry['spline']
    if spec['degree']!=3 or abs(spec['duration_s']-entry['expected_s'])>1.e-8:
        raise ValueError('Invalid turn interval')
    curve=BSpline(spec['knots_s'],spec['control_xy_m'],3,extrapolate=False)
    v=curve(t,1)
    xy=curve(t)
    if not np.isfinite([xy,v]).all() or np.linalg.norm(xy-exact,axis=1).max()>.001:
        raise ValueError('Reference differs from qualified primitive')
    return xy,np.arctan2(v[:,1],v[:,0])


def stats(errors):
    if not len(errors):
        return None
    limits=np.percentile(np.abs(errors),[95,100],axis=0)
    return dict(samples=len(errors),cross_p95_m=float(limits[0,0]),yaw_p95_rad=float(limits[0,1]),
                cross_max_m=float(limits[1,0]),yaw_max_rad=float(limits[1,1]))


def turns(events,commands,track,until):
    mask=(commands[:,1]!=0.) & (commands[:,3]!=0.)
    if np.any((commands[mask,1]!=.12)|(commands[mask,2]!=0.)|(np.abs(commands[mask,3])!=.18)):
        raise ValueError('Unqualified mixed command')
    out=[]
    traces=[]
    for i,entry in enumerate(events):
        if entry['event']!='enter':
            continue
        terminal=next((q for q in events[i+1:] if q['event'] in ('exit','stop','enter')),None)
        finish=min(until,terminal['t']) if terminal else until
        outcome=terminal['event'] if terminal and terminal['event']!='enter' and terminal['t']<=until else 'incomplete'
        # Match within the action and up to 350 ms of command transport.
        use=(mask & (commands[:,0]>=entry['t']) & (commands[:,0]<min(until,finish+.35))
             & (commands[:,3]==entry['omega']))
        mask[use]=False
        applied=commands[use,0]
        rec=dict(start_s=entry['t'],end_s=finish,omega=entry['omega'],spline='spline' in entry,
                 result=outcome,abort=terminal.get('reason') if outcome=='stop' else None,
                 applied_samples=len(applied),errors=None)
        out.append(rec)
        if 'spline' in entry:
            checks=entry['tracking']
            rec.update(previews=len(checks),vetoes=sum(not q['allowed'] for q in checks),
                       lookahead_range_s=[min(q['lookahead_s'] for q in checks),
                                          max(q['lookahead_s'] for q in checks)] if checks else None)
        if not len(applied):
            continue
        rec.update(first_applied_s=float(applied[0]),last_applied_s=float(applied[-1]),
                   gaps=int(np.sum(np.diff(applied)>.11)))
        measured=track[(track[:,0]>=applied[0]) & (track[:,0]<min(until,applied[-1]+.1))]
        if not len(measured):
            continue
        t=measured[:,0]-applied[0]
        xy,yaw=reference(entry,t)
        delta=measured[:,1:3]-xy
        cross=-delta[:,0]*np.sin(yaw)+delta[:,1]*np.cos(yaw)
        angle=(measured[:,3]-yaw+np.pi)%(2*np.pi)-np.pi
        errors=np.column_stack((cross,angle))
        rec['errors']=stats(errors)
        traces.append(dict(t=t,xy=xy,actual=measured[:,1:3],errors=errors,record=rec))
    if np.any(mask):
        raise ValueError('Unattributed applied turn')
    return out,traces


def summarize(folder):
    from departure_study import read
    row,verified,report=read(folder)
    commands=np.asarray(report['applied_command_samples'])
    with np.load(folder/'exploration_map.npz') as data:
        track=data['trajectory']
    if np.any(np.diff(track[:,0])<=0.) or np.any(np.diff(track[:,0])>.35):
        raise ValueError('Missing or out-of-order LIO trajectory')
    until=verified['return_started_s']
    detail,traces=turns(report['corner_events'],commands,track,until)
    selections=[s for s in report['selection_events'] if s['mode']=='repair']
    attempts=[a for s in selections for a in s.get('spline_attempts',[])]
    accepted=[s for s in selections if s.get('guide_method')=='spline' and s['accepted']]
    follow=[]
    for s in accepted:
        end=min([until]+[g['time'] for g in report['goals'] if g['time']>s['time']])
        t0=s['time']
        forward=commands[(commands[:,0]>=t0)&(commands[:,0]<end)&(commands[:,1]>0.)]
        poses=track[(track[:,0]>=t0)&(track[:,0]<end)]
        # Diagnostic only. Another command in this interval cannot establish
        # goal attainment or that new camera evidence came from this detour.
        follow.append(dict(t=t0,goal=s['goal'],forward_samples=len(forward),
                           min_goal_m=float(np.linalg.norm(poses[:,1:3]-s['goal'][:2],axis=1).min())
                           if len(poses) else None))
    return dict(run=folder.name,commit=row['commit'],repair_decisions=len(selections),
                fits=len(attempts),rebound_fits=sum(a['planes']>0 for a in attempts),
                candidates=sum(a['reason']=='proposed' for a in attempts),
                verified=sum(a.get('verified',False) for a in attempts),
                selected=sum(s.get('guide_method')=='spline' for s in selections),
                accepted=len(accepted),following_windows=follow,
                turn_entries=len(detail),spline_entries=sum(q['spline'] for q in detail),
                applied_turns=sum(q['applied_samples']>0 for q in detail),
                completed_turns=sum(q['result']=='exit' and q['applied_samples']>0 for q in detail),
                tracking=stats(np.vstack([v['errors'] for v in traces])) if traces else None,
                home_observations=sum(q['event']=='home_reobservation' for q in report['return_home']['events']),
                turns=detail),traces


def plot(run,traces,output):
    """One row per applied turn. Show interruptions with the same axes."""
    os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'mapping_output/mpl'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties
    if not traces:
        raise ValueError('No measured turns to plot')
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    ink='#17344c'
    green='#008375'
    red='#bc443e'
    n=len(traces)
    fig,axes=plt.subplots(n,3,figsize=(12,2.40*n+1.75),squeeze=False,
                          gridspec_kw={'width_ratios':[1.05,1.35,1.35]})
    fig.subplots_adjust(left=.08,right=.967,top=1.-1.32/(2.40*n+1.75),bottom=.58/(2.40*n+1.75),
                        hspace=.62,wspace=.36)
    fig.text(.04,1.-.32/(2.40*n+1.75),'Go2  |  转弯参考与 FAST-LIO2 实测轨迹',
             fontproperties=font,fontsize=17,color=ink)
    fig.text(.04,1.-.67/(2.40*n+1.75),
        f"{run['commit'][:7]}     MuJoCo     {run['run']}     虚线为参考轨迹，实线为实测轨迹。时间从首次物理转弯指令采样开始。",
        fontproperties=font,fontsize=10,color=ink)
    for i,(ax,row) in enumerate(zip(axes,traces)):
        rec=row['record']
        completed=rec['result']=='exit'
        color=green if completed else red
        origin=row['xy'][0]
        ax[0].plot(*(row['xy']-origin).T,color=ink,ls='--',lw=2,zorder=3)
        ax[0].plot(*(row['actual']-origin).T,color=color,lw=2.3)
        ax[0].scatter(*(row['actual'][-1]-origin),color=color,s=35,zorder=4)
        ax[0].set_aspect('equal',adjustable='datalim')
        direction='左转' if rec['omega']>0 else '右转'
        status='交接' if completed else '中止' if rec['result']=='stop' else '未完成'
        ax[0].set_title(f"{i+1}    {direction} · {status}   ({rec['start_s']:.1f} s)",
                        fontproperties=font,color=color,fontsize=11)
        ax[0].set_xlabel('相对起点的平面位移 (m)',fontproperties=font,color=ink,fontsize=9)
        for j,(label,scale,margin) in enumerate([('横向误差 (cm)',100.,6.),('航向误差 (rad)',1.,.1)]):
            a=ax[j+1]
            y=row['errors'][:,j]*scale
            a.fill_between(row['t'],-margin,margin,color='#ebf3f6')
            a.axhline(0,color='#a2b0b8',lw=.8)
            a.plot(row['t'],y,color=color,lw=2.)
            a.set_xlim(0,max(.1,row['t'][-1]))
            ylim=max(margin*1.15,abs(y).max()*1.1)
            a.set_ylim(-ylim,ylim)
            a.set_xlabel('时间 (s)',fontproperties=font,color=ink,fontsize=9)
            a.set_title(f"{label}     |P95|  {np.percentile(abs(y),95):.3f}",
                        fontproperties=font,color=ink,fontsize=11)
        for a in ax:
            a.spines[['top','right']].set_visible(False)
            a.spines[['left','bottom']].set_color('#bdcbd4')
            a.tick_params(labelsize=8,colors=ink)
            a.grid(alpha=.2)
    fig.savefig(output,dpi=155,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folders',nargs='+',type=Path)
    parser.add_argument('--plot-last',type=Path)
    args=parser.parse_args()
    runs=[summarize(f) for f in args.folders]
    if args.plot_last:
        plot(*runs[-1],args.plot_last)
    print(json.dumps([item[0] for item in runs],indent=2,allow_nan=False))
