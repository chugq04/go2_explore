"""Recheck physical runs and measure dwell anywhere before protective return."""
import argparse
import json
import os
from pathlib import Path
import shlex
import numpy as np

def check_applied_commands(commands, sim_s, enabled):
    """Require the simulator's complete 10 Hz stream, including stops and return."""
    commands=np.asarray(commands,dtype=float)
    if (commands.ndim!=2 or commands.shape[1]!=4 or not len(commands)
            or not np.isfinite(commands).all() or not np.isfinite(sim_s)
            or not np.allclose(commands[:,0],np.arange(1,len(commands)+1)/10.,rtol=0.,atol=1.e-5)
            or len(commands)!=int(np.floor(sim_s*10+1.e-6))):
        raise ValueError('Missing or invalid 10 Hz physical command samples')
    side=commands[commands[:,2]!=0.]
    if len(side) and not (enabled and np.all(abs(side[:,2])==.15) and np.all(side[:,[1,3]]==0.)):
        raise ValueError('Unqualified side command')


def read(folder,gui=True):
    """No inference of success from a command line or an unfinished GUI."""
    from verify_local_trials import verify
    if not __debug__:
        raise ValueError('Evidence verification requires assertions')
    row=json.loads((folder/('gui_trial.json' if gui else 'local_trial.json')).read_text())
    verified=verify(folder,row)
    report=json.loads((folder/'exploration.json').read_text())
    launch=json.loads((folder/'launch.json').read_text())
    cmd=shlex.split((folder/'command.txt').read_text())
    physics=report['physics_evaluation']
    perf=physics['performance']
    check_applied_commands(report['applied_command_samples'],row['sim_s'],
                           report['config'].get('lateral_observation',False))
    if (int(cmd[cmd.index('--stride')+1])!=row['stride'] or physics['steps']<=0
            or abs(perf['sim_s']-row['sim_s'])>.01
            or ('--lateral-observation' in cmd)!=bool(report['config'].get('lateral_observation'))):
        raise ValueError(f'{folder}: inconsistent simulator execution')
    if gui:
        # For historical controls run_options did not exist. Retain the
        # external command, rendering times and GUI logs as separate evidence.
        options=launch.get('run_options')
        if (set(cmd) & {'--unpaced','--headless','--no-rviz'} or '--exit-on-finish' not in cmd
                or not (perf['render_p95_ms'] or 0)>0.
                or not all((folder/name).exists() for name in ('rviz.log','session.rviz','camera_panel.log'))
                or (options is not None and options!=dict(stride=row['stride'],headless=False,
                    unpaced=False,rviz=True,camera_panel=True))):
            raise ValueError(f'{folder}: no verified paced rendering')
    elif not {'--unpaced','--headless','--no-rviz'}<=set(cmd) or perf['render_p95_ms'] is not None:
        raise ValueError(f'{folder}: incompatible headless diagnostic')
    return row,verified,report


def lateral_evidence(goals,commands,track,rows,until):
    """Match the applied 10 Hz command to LIO and 1 Hz camera checkpoints."""
    result=[]
    remaining=abs(commands[:,2])>1.e-8
    for goal in goals:
        item=goal['search'].get('lateral')
        if item is None:
            continue
        t0=goal['time']
        t1=min(until,item.get('end_s',until)+.8)
        cmd=remaining & (commands[:,0]>=t0) & (commands[:,0]<t1)
        remaining[cmd]=False
        step=track[(track[:,0]>=t0)&(track[:,0]<t1)]
        entry=dict(**item,selected_s=t0,applied_samples=int(cmd.sum()),verified=False)
        result.append(entry)
        if not cmd.any() or len(step)<2:
            continue
        signed_speed=commands[cmd,2]
        if not (np.sign(signed_speed)==np.sign(item['distance_m'])).all():
            raise ValueError('Applied side command has the wrong sign')
        yaw=step[0,3]
        delta=step[:,1:3]-step[0,1:3]
        lateral=delta@[-np.sin(yaw),np.cos(yaw)]
        forward=delta@[np.cos(yaw),np.sin(yaw)]
        view=[r for r in rows if t0<=r['t']<t1 and r['planner']['active_search']=='lateral_observation']
        entry.update(measured_m=float(lateral[-1]),drift_m=float(abs(forward).max()),
                     peak_yaw_rad=float(abs(np.unwrap(step[:,3])-yaw).max()),
                     first_applied_s=float(commands[cmd,0][0]),last_applied_s=float(commands[cmd,0][-1]))
        if len(view)>=2:
            entry.update(checkpoint_s=[view[0]['t'],view[-1]['t']],
                         confirmed_delta=view[-1]['cells']-view[0]['cells'])
        entry['verified']=bool(item.get('result')=='reached' and entry['drift_m']<=.08
            and entry['peak_yaw_rad']<=.10 and entry.get('confirmed_delta',0)>0
            and abs(entry['measured_m']-item['distance_m'])<=.08)
    if remaining.any():
        raise ValueError('Unattributed lateral command')
    return result


def side_exits(moves,commands,track,rows,until):
    """Diagnostic only. End each window before the next side step or return.

    The first positive physical forward sample is not proof of motion. Report
    the LIO displacement separately, including time to clear half a metre.
    """
    records=[]
    for i,move in enumerate(moves):
        if not move['applied_samples']:
            continue
        start=move['last_applied_s']
        end=min(until,moves[i+1]['selected_s']) if i+1<len(moves) else until
        part=commands[(commands[:,0]>start)&(commands[:,0]<end)]
        forward=part[part[:,1]>.01]
        first=float(forward[0,0]) if len(forward) else None
        waiting=part if first is None else part[part[:,0]<first]
        turns=waiting[np.abs(waiting[:,3])>.03,3]
        row=dict(last_side_s=start,observed_until_s=end,first_forward_s=first,
                 delay_s=round(first-start,3) if first is not None else None,
                 pivot_s=len(turns)/10.,command_abs_rad=float(abs(turns).sum()/10.),
                 command_net_rad=float(turns.sum()/10.),net_6s_m=None,
                 clear_half_m_s=None,confirmed_delta=None,checkpoint_s=None)
        records.append(row)
        if first is None:
            continue
        origin=np.array([np.interp(first,track[:,0],track[:,k]) for k in (1,2)])
        after=track[(track[:,0]>=first)&(track[:,0]<end)]
        dist=np.linalg.norm(after[:,1:3]-origin,axis=1)
        if (dist>=.50).any():
            row['clear_half_m_s']=float(after[dist>=.50,0][0]-start)
        stop=first+6.
        if stop<end and stop<=track[-1,0]:
            xy=np.array([np.interp(stop,track[:,0],track[:,k]) for k in (1,2)])
            row['net_6s_m']=float(np.linalg.norm(xy-origin))
        view=[r for r in rows if first<=r['t']<=stop and r['t']<end]
        if len(view)>=2:
            row.update(checkpoint_s=[view[0]['t'],view[-1]['t']],
                       confirmed_delta=view[-1]['cells']-view[0]['cells'])
    return records


def retrace_by_phase(track, until, end, expected_m):
    """Split one full route so a return over the outbound trail is retained."""
    from flow_study import retrace_samples
    from route_metrics import anchored_path
    path=anchored_path(track[(track[:,0]>=4.) & (track[:,0]<=end)])
    arc=np.r_[0.,np.linalg.norm(np.diff(path[:,1:3],axis=0),axis=1).cumsum()]
    split=np.interp(until,path[:,0],arc)
    _,_,opposite,step=retrace_samples(path)
    repeated=opposite<.35
    if not np.isclose(repeated.sum()*step,expected_m):
        raise ValueError('Inconsistent full-route retrace evidence')
    outgoing=(np.arange(len(opposite))+.5)*step<split
    return dict(exploration_m=float((outgoing & repeated).sum()*step),
                return_m=float((~outgoing & repeated).sum()*step))


def largest_pivot(track,intervals):
    """Sum pure turns across pauses until ANY translation (including side).

    Command effort and unwrapped LIO heading are distinct observations. A
    full rotation in one direction does not register as a counterturn.
    """
    groups=[]
    group=None
    for event in intervals:
        if event['kind'] in ('translation','mixed'):
            group=None
        if event['kind']!='turn_only':
            continue
        if group is None:
            group=dict(start_s=event['start'],pivot_s=0.,command_abs_rad=0.,command_net_rad=0.)
            groups.append(group)
        delta=event['duration']*event['velocity'][2]
        group['end_s']=event['end']
        group['pivot_s']+=event['duration']
        group['command_abs_rad']+=abs(delta)
        group['command_net_rad']+=delta
    if not groups:
        return None
    best=max(groups,key=lambda g:g['command_abs_rad'])
    times=[best['start_s'],best['end_s']]
    yaw=np.interp(times,track[:,0],np.unwrap(track[:,3]))
    best['lio_net_rad']=float(yaw[1]-yaw[0])
    xy=np.column_stack([np.interp(times,track[:,0],track[:,k]) for k in (1,2)])
    best['lio_displacement_m']=float(np.linalg.norm(xy[1]-xy[0]))
    return best


def summarize(folder,gui=True,observations=False,exits=False):
    from dwell import measure
    from flow_study import motion
    from route_metrics import command_intervals
    row,verified,r=read(folder,gui)
    with np.load(folder/'exploration_map.npz') as z:
        track=z['trajectory']
    commands=np.asarray(r['applied_command_samples'])
    end=verified['return_started_s']
    events=r['local_motion']['events']
    perf=r['physics_evaluation']['performance']
    pose=track[track[:,0]<end]
    dist=np.linalg.norm(pose[:,1:3]-r['return_home']['home'][:2],axis=1)
    times={str(k):float(pose[dist>=k,0][0]) if (dist>=k).any() else None for k in range(1,5)}
    side=commands[(commands[:,0]<end) & (abs(commands[:,2])>1.e-8)]
    rows=[json.loads(line) for line in (folder/'mission.jsonl').read_text().splitlines()]
    dwell=measure(track,end,events,home=r['return_home']['home'])
    longest=dwell['longest']
    intervals=command_intervals(commands,longest['start_s'],longest['end_s'])
    longest['command_seconds']={k:round(sum(i['duration'] for i in intervals if i['kind']==k),3)
        for k in ('turn_only','translation','mixed','zero_or_subthreshold')}
    decisions=[s for s in r['selection_events'] if s['time']<end]
    def rejected(s):
        return s.get('proposed')=='homeward_camera_view' and s['status']=='CORRIDOR_RETRACE_REJECTED'
    longest['closing_rejections']=sum(rejected(s) and longest['start_s']<=s['time']<longest['end_s']
                                      for s in decisions)
    summary=dict(run=folder.name,version=row['commit'],paced_gui=gui,layout=row['layout'],
        stride=row['stride'],budget_s=row['budget_s'],sim_s=row['sim_s'],steps=r['physics_evaluation']['steps'],
        wall_s=perf['wall_s'],render_p95_ms=perf['render_p95_ms'],real_time_factor=perf['real_time_factor'],
        lateral_enabled=bool(r['config'].get('lateral_observation')),applied_side_samples=len(side),
        lateral_goals=lateral_evidence(r['goals'],commands,track,rows,end),
        first_m_s=times,departure_time_s=end,trigger=row['trigger'],state=row['state'],
        contacts=row['contacts'],fell=row['fell'],home=row['home'],error_m=row['home_error_m'],
        certified=row['certified'],missing=row['missing'],unknown_geometry=row['unknown_geometry'],
        dwell=dwell,opposite=retrace_by_phase(track,end,commands[-1,0],row['opposite_m']),
        closing_rejections=sum(map(rejected,decisions)),
        closing_options_filtered=sum(s.get('finishing_retraces',0) for s in decisions)
            if any('finishing_retraces' in s for s in decisions) else None,
        intervals=[])
    if exits:
        summary['side_exits']=side_exits(summary['lateral_goals'],commands,track,rows,end)
        summary['side_choices']=[dict(t=s['time'],sides=s['lateral_ranked'],
            candidates=s.get('lateral_exits'),selected=s.get('proposed')=='lateral_observation',
            status=s['status'],accepted=s['accepted']) for s in decisions
            if s.get('lateral_ranked') is not None]
    if observations:
        special=('branch_comparison','residual_view','observation_exit','pivot_preview','fallback_reserve',
                 'short_bend','corridor_veto','corridor_escape_checks','home_link')
        # Same dwell geometry, with separate diagnostic intervals. The
        # published exploration-only acceptance gate stays unchanged.
        terminal=r['return_home']['events'][-1]
        finish=terminal['time']
        if terminal['event'] not in ('succeeded','failed') or finish<end:
            raise ValueError('Missing return terminal event')
        whole=measure(track,finish,events)
        home_track=track[track[:,0]>=end-1.e-7]
        if len(home_track)==0 or abs(home_track[0,0]-end)>1.e-7:
            raise ValueError('Missing measured pose at return trigger')
        home=measure(home_track,finish,events) if finish-end>=.1-1.e-7 else None
        def periods(record):
            return {key:record[key] for key in ('longest','most')} if record else None
        summary['observations']=dict(
            full_dwell=periods(whole),return_dwell=periods(home),
            largest_pivot=largest_pivot(track,command_intervals(commands,track[0,0],end)),
            max_selection_wall_s=max((s['worker_wall_s'] for s in decisions
                                      if s.get('worker_wall_s') is not None),default=None),
            rejected_approaches=sum(s.get('reserve_rejections',0) for s in decisions)
                if any('reserve_rejections' in s for s in decisions) else None,
            home_detours_filtered=sum(s.get('home_detours_filtered',0) for s in decisions)
                if any('home_detours_filtered' in s for s in decisions) else None,
            home_detours_vetoed=sum(s['status']=='DEFER_HOME_DETOUR' for s in decisions),
            home_link_rejections=sum(s.get('home_link_rejections',0) for s in decisions)
                if any('home_link_rejections' in s for s in decisions) else None,
            home_link_handoff_vetoes=sum(s['status'] in ('HOME_LINK_LOST','RECHECK_HOME_LINK_AT_ARRIVAL')
                                         for s in decisions),
            short_bend_checks=[dict(t=s['time'],accepted=s['accepted'],**s['short_bend'])
                               for s in decisions if s.get('short_bend')],
            goals=[dict(time=g['time'],space=g['search'].get('search_space'),
                        **{k:g['search'][k] for k in special if k in g['search']})
                   for g in r['goals'] if g['time']<end and any(k in g['search'] for k in special)])
    for limit in [100.,120.,end]:
        if limit>end:
            continue
        before=motion(track,commands,limit)
        idx=pose[:,0]<=limit
        summary['intervals'].append(dict(until_s=limit,peak_m=float(dist[idx].max()),
            end_m=float(dist[idx][-1]),opposite_m=before['opposite_m'],
            pivot_s=before['pivot_s'],zero_s=before['zero_s'],mixed_s=before['mixed_s']))
    return summary,pose[:,0],dist,row


def plot(runs,output):
    from local_trial import ROOT
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'mapping_output'/'mpl'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig,(ax,bar)=plt.subplots(2,1,figsize=(12,7.4),gridspec_kw={'height_ratios':[2.6,1]})
    fig.subplots_adjust(left=.105,right=.97,top=.84,bottom=.085,hspace=.46)
    ink='#17344c'
    full=all('observations' in rec for rec,*_ in runs)
    scope='上图为探索期，底图另列全程' if full else '只统计返航前'
    fig.text(.055,.93,'Go2   /   离开起点后，是否又在局部徘徊？',color=ink,fontproperties=font,size=20)
    fig.text(.055,.877,'MuJoCo 图形闭环   ·   雷达步幅 1   ·   每版一次   ·   FAST-LIO2 位姿   ·   '+scope,
             color='#506678',fontproperties=font,size=12)
    longest=0.
    for i,(rec,t,d,_) in enumerate(runs):
        name=rec['version'][:7]
        colors=('#53627b','#c75e37','#8344a4','#cd890d','#2f6fbb','#00796b','#c52967')
        color=colors[i%len(colors)]
        ax.plot(t,d,color=color,lw=2,label=name)
        dwell=rec['dwell']['longest']['seconds']
        total=rec['observations']['full_dwell']['longest']['seconds'] if full else dwell
        longest=max(longest,total)
        if full:
            bar.barh(name,total,height=.61,color=color,alpha=.28)
        bar.barh(name,dwell,height=.61,color=color)
        label=f"{dwell:.1f} / {total:.1f} s" if full else f"{dwell:.1f} s"
        bar.text(max(total+.6,26.) if full else total+.6,name,label,va='center',color=ink)
    bar.axvline(25,ls='--',color='#ab1a36',lw=1.5)
    bar.invert_yaxis()
    bar.set_xlim(0,max(34 if full else 28,longest*1.16))
    title=('半径 0.5 米内最长连续驻留　深色为探索期，浅色延伸至全程最大值　虚线为探索期 25 秒上限'
           if full else '同一半径 0.5 米区域内的最长连续驻留时间，虚线为 25 秒上限')
    bar.set_title(title,fontproperties=font,loc='left',size=12,color=ink)
    ax.legend(ncol=min(len(runs),7),loc='upper left',frameon=False)
    ax.set_ylim(0,max(max(r[2]) for r in runs)*1.19)
    ax.set_xlabel('仿真时间（秒）',fontproperties=font)
    ax.set_ylabel('距起点（米）',fontproperties=font)
    for a in (ax,bar):
        a.spines[['top','right','left']].set_visible(False)
        a.grid(axis='x',alpha=.2)
        a.tick_params(colors=ink)
        a.set_axisbelow(True)
    fig.savefig(output,dpi=160)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',type=Path,nargs='+')
    parser.add_argument('--headless-diagnostic',action='store_true')
    parser.add_argument('--side-exits',action='store_true',help='Audit the motion following applied side steps')
    parser.add_argument('--observations',action='store_true',help='Include pivot and approach diagnostics')
    parser.add_argument('--plot',type=Path)
    args=parser.parse_args()
    runs=[summarize(f,not args.headless_diagnostic,args.observations,args.side_exits) for f in args.folders]
    if args.plot:
        keys=('mujoco','scene_sha256','body_sha256','budget_s','stride','traffic')
        if (args.headless_diagnostic or len({tuple(r[3][k] for k in keys) for r in runs})!=1
                or any(r[3]['stride']!=1 or r[3]['traffic'] or not r[3]['local_navigation'] for r in runs)
                or len({r[0]['version'] for r in runs})!=len(runs)):
            raise ValueError('Use one matched static GUI run per control version')
        plot(runs,args.plot)
    print(json.dumps([r[0] for r in runs],indent=2,allow_nan=False))
