"""Offline comparison of camera goals, applied motion and planner rejections."""
from collections import Counter
import argparse
import json
from pathlib import Path
import numpy as np

from glide_study import evaluate, summary, read, OUT, draw, tables, plain
from preview_visual_route import load, ROOT
from exploration import residual_views
from exploration.async_select import snapshot
from exploration import glide,aisle
from scipy import ndimage as ndi

from PIL import Image,ImageDraw,ImageFont
from route_metrics import command_intervals

DEST=OUT/'residual'


def upper_band(path):
    """Actual 80x60 pixel-centre pattern. Level posture only, no exemptions."""
    rig=read(ROOT/'robot/calibration.json')
    K=np.asarray(rig['K'])
    T=np.asarray(rig['T_base_from_camera_optical'])
    w,h=rig['resolution']
    u,v=np.meshgrid((np.arange(80)+.5)*w/80-.5,(np.arange(60)+.5)*h/60-.5)
    rays=np.column_stack(((u.ravel()-K[0,2])/K[0,0],(v.ravel()-K[1,2])/K[1,1],np.ones(4800)))
    rays/=np.linalg.norm(rays,axis=1,keepdims=True)
    with np.load(path/'camera_at_return.npz') as z:
        reach=json.loads(str(z['metadata_json']))['max_range_m']
    with np.load(path/'targets_at_return.npz') as z:
        t=z['targets'][:,:,1:]
        c=z['confirmed'][:,:,1:]
        above=np.arange(t.shape[2])*float(z['resolution_m'])>=2.4
    return dict(assumed_base_m=.30,level_camera_max_z_m=.30+T[2,3]+reach*(rays@T[2,:3]).max(),
                targets_from_2_4m=int(t[:,:,above].sum()),
                unconfirmed_from_2_4m=int((t & ~c)[:,:,above].sum()),exemptions=0)


def replay():
    """A plausibility check. Uses the final sensor map, never execution credit."""
    folder=ROOT/'mapping_output/20261230_001009_505647'
    e=load(folder)
    r=read(folder/'exploration.json')
    e.now=206.
    e.history=[row for row in e.history if row[0]<=e.now]
    e.pose=np.array(e.history[-1][1:4])
    e.map.current_pose=(*e.pose,0.)
    e.last_plan_info=next(g['search'] for g in reversed(r['goals']) if g['time']<e.now)
    commands=np.array(r['applied_command_samples'])
    e.last_active_motion=commands[(commands[:,0]<=e.now)&np.any(commands[:,1:]!=0,axis=1),0][-1]
    state=snapshot(e)
    path,gain,info=residual_views.waiting(state)
    assert residual_views.fresh(e,path)
    assert path[0][:2]==path[1][:2]
    return dict(run=folder.name,time_s=e.now,executed=False,final_map_and_camera=True,
                assumed_level_height_m=e.base_height,last_motion_sample_s=e.last_active_motion,
                path=path,estimated=gain,info=info)


def split_leg():
    folder=ROOT/'mapping_output/20261230_003655_914120'
    e=load(folder)
    r=read(folder/'exploration.json')
    previous,goal=r['goals'][13:15]
    e.now=goal['time']
    e.history=[p for p in e.history if p[0]<=e.now]
    e.pose=np.array(previous['goal'])
    e.map.current_pose=(*e.pose,0.)
    e.last_plan_info=previous['search']
    leg=[tuple(e.pose),tuple(goal['goal'])]
    d=float(np.linalg.norm(e.pose[:2]-np.array(goal['goal'][:2])))
    clear=ndi.distance_transform_edt(~e.grid['obstacle'])*e.map.resolution
    path,_,info=glide.gap_branch(e,(leg,0.,dict(search_space='forward_corridor')),clear)
    exit_plan=info['survey_exit']
    assert d<2.1 and .75-1.e-7<=info['length_m']<=d+1.e-7
    assert np.allclose(path[-1],np.add(leg[0],np.subtract(leg[-1],leg[0])*info['length_m']/d))
    assert e.valid(*path) and aisle.pair_clear(e,path,exit_plan)
    assert exit_plan['continuation']['continuation']['branch_return']
    return dict(run=folder.name,time_s=e.now,executed=False,final_map_and_camera=True,
                assumed_level_height_m=e.base_height,original_m=d,previous_min_m=2.1,
                original_leg=leg,approach=path,extra_observations_credited=0,info=info)


def mouth_check():
    folder=ROOT/'mapping_output/20261230_004034_498910'
    e=load(folder)
    previous,goal=read(folder/'exploration.json')['goals'][10:12]
    e.now=goal['time']
    e.history=[p for p in e.history if p[0]<=e.now]
    e.pose=np.array(previous['goal'])
    e.map.current_pose=(*e.pose,0.)
    e.last_plan_info=previous['search']
    g=tuple(goal['goal'])
    leg=[tuple(e.pose),(*e.pose[:2],g[2]),g]
    clear=ndi.distance_transform_edt(~e.grid['obstacle'])*e.map.resolution
    path,_,info=glide.closed_detour(e,(leg,0.,dict(search_space='forward_corridor')),clear)
    first=info['survey_exit']
    assert all(e.valid(u,v) for u,v in zip(path,path[1:]))
    assert aisle.pair_clear(e,path,first) and first['continuation']['branch_return']
    yaw=np.arctan2(*np.subtract(first['end'],first['via'])[::-1])
    assert aisle.pair_clear(e,[(*first['end'],yaw)],first['continuation'])
    return dict(run=folder.name,time_s=e.now,executed=False,final_map_and_camera=True,
                assumed_level_height_m=e.base_height,nominal_leg=leg,approach=path,
                extra_observations_credited=0,info=info)


def trim_check():
    from exploration.curve import arc_pose,exit_path
    folder=ROOT/'mapping_output/20261230_004804_145055'
    e=load(folder)
    r=read(folder/'exploration.json')
    old=next(c for c in r['corner_events'] if c['event']=='trim')
    e.now=old['t']
    e.pose=np.asarray(old['pose'])
    e.goal=np.array(r['goals'][5]['goal'])
    e.map.current_pose=(*e.pose,0.)
    axis=np.array([np.cos(e.goal[2]),np.sin(e.goal[2])])
    projected=(*(e.goal[:2]-(e.goal[:2]-e.pose[:2])@axis*axis),e.goal[2])
    assert aisle.keep_approach(e,projected,axis)
    a,b=r['corner_events'][-2:]
    e.now=a['t']
    e.history=[s for s in e.history if s[0]<=e.now]
    e.pose=np.array(a['pose'])
    end=arc_pose(e.pose,a['omega'],a['expected_s'])
    path=exit_path(end,a['target'])
    rejection=next(t for t in r['selection_events'] if abs(t['time']-b['t'])<.001)
    assert b['reason']=='exit_recheck' and rejection['status']=='DEFER_HOME_DETOUR'
    assert glide.near_home_detour(e,path,arrival=end,elapsed=a['expected_s'])
    return dict(run=folder.name,executed=False,final_map=True,prior_cut=old,
                original_endpoint=e.goal,would_retain=True,
                old_arc=a,recorded_stop=b,rejection=rejection,nominal_exit=path,
                would_veto_before_entry=True)


def drift_check():
    folder=ROOT/'mapping_output/20261230_005201_438827'
    e=load(folder)
    g=read(folder/'exploration.json')['goals']
    assert g[8]['search']['merged_straight'] and g[8]['search']['abandoned']
    route=[(*g[6]['goal'][:2],g[8]['goal'][2]),tuple(g[8]['goal'])]
    rows=[]
    for t in (94.3,98.3,103.3,109.39):
        e.pose=np.asarray(min(e.history,key=lambda s:abs(s[0]-t))[1:4])
        e.map.current_pose=(*e.pose,0.)
        row=dict(time=t,pose=e.pose,cross_track_m=abs(e.pose[1]-route[-1][1]))
        for flag,key in ((False,'original'),(True,'early')):
            f=e.follower
            f.set_path(route)
            f.last_speed_mode='approach'
            f.guard_slow_drift=flag
            cmd=f.command(e.pose,e.valid,cruise_ok=lambda p:False)
            row[key]=dict(command=cmd,reason=f.reason)
        rows.append(row)
    assert rows[1]['original']['command'][0]>0 and rows[1]['early']['command'][2]<0
    assert all(rows[-1][k]['reason']=='unsafe_swept_horizon' for k in ('original','early'))
    return dict(run=folder.name,executed=False,final_map_only=True,merged_leg=route,
                independent_single_commands=True,cruise_disabled=True,rows=rows)


def outward_check():
    folder=ROOT/'mapping_output/20261230_005557_088905'
    e=load(folder)
    goals=read(folder/'exploration.json')['goals']
    def anchor(index):
        prev,current=goals[index-1:index+1]
        e.pose=np.array(prev['goal'])
        e.map.current_pose=(*e.pose,0.)
        e.now=current['time']
        e.last_plan_info=prev['search']
        q=tuple(current['goal'])
        return [tuple(e.pose)]+[(*e.pose[:2],q[2])]*(abs(e.pose[2]-q[2])>1.e-6)+[q]
    leg=anchor(17)
    e.history=[s for s in e.history if s[0]<=e.now]
    assert residual_views.costly_departure(e,leg,goals[17]['search'])
    original=anchor(12)
    e.history=[s for s in e.history if s[0]<=e.now]
    clear=ndi.distance_transform_edt(~e.grid['obstacle'])*e.map.resolution
    path,_,info=glide.gap_branch(e,(original,0.,dict(search_space='forward_corridor')),clear)
    assert info['gap_branch']['extra_floor']==0 and info['survey_exit']['extra_targets']>=50
    assert aisle.pair_clear(e,path,info['survey_exit'])
    assert info['survey_exit']['continuation']['continuation']['branch_return']
    return dict(run=folder.name,executed=False,final_map_and_camera=True,
                assumed_level_height_m=e.base_height,history_until=e.now,nominal_leg=original,
                proposal=path,info=info,late_time=goals[17]['time'],late_leg=leg,
                would_defer_late_leg=True)


def timeline(items):
    """Show the actual sequence: an observed reverse turn can be intentional."""
    colors={'turn_only':'#cb7b18','mixed':'#008461','translation':'#315e82','zero_or_subthreshold':'#c2cbd5'}
    im=Image.new('RGB',(1480,193+128*len(items)),'#f7f9fb')
    canvas=ImageDraw.Draw(im)
    def label(x,y,s,size=19,bold=False):
        face='Bold' if bold else 'Regular'
        font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+face+'.ttc',size,index=2)
        canvas.text((x,y),s,font=font,fill='#15314a')
    label(40,13,'Go2   /   时间轴上的转弯、停顿与补扫',34,True)
    for i,(k,v) in enumerate(zip(colors,('原地转向','低速弧线','直行','零速或低于门槛'))):
        x=40+180*i
        canvas.rectangle((x,92,x+21,110),fill=colors[k])
        label(x+31,82,v)
    label(865,82,'下方标记为已接收的观察任务，按实际记录的区间绘制',18)
    x0=218
    def xpos(t):
        return x0+5*t
    for t in range(0,241,20):
        x=xpos(t)
        label(x-10,127,str(t)+' s',17)
        canvas.line((x,161,x,im.height-30),fill='#d4dde4')
    for i,(r,_,cmd) in enumerate(items):
        y=182+128*i
        label(39,y-11,r['variant'],17,True)
        label(39,y+23,r['run'][9:15],17)
        for s in command_intervals(cmd,4.,r['return_started']):
            canvas.rectangle((xpos(s['start']),y,xpos(s['end']),y+32),fill=colors[s['kind']])
        for g in r['observations']+r['residual_views']:
            obs=g['search'].get('side_observation') or g['search']['residual_view']
            if 'end_s' not in obs:continue
            a,b=xpos(g['time']),xpos(obs['end_s'])
            canvas.line((a,y+42,b,y+42),width=4,fill='#8745a6')
            label(a,y+49,'侧扫' if 'side_observation' in g['search'] else '原地补扫',16)
    im.save(DEST/'timeline.png')


def study(paths):
    DEST.mkdir(exist_ok=True)
    items=[]
    groups=Counter()
    for path in paths:
        item=evaluate(path)
        row=item[0]
        items.append(item)
        log=read(path/'exploration.json')
        row['window']=path.parent.name=='window'
        row['upper_band']=upper_band(path)
        tag=row['build'][:8]
        if row['window']:
            row['variant']='原窗口版'
        else:
            groups[tag]+=1
            row['variant']=('原 glide' if tag=='0b9cfd0e' else tag)+' 第%d次'%groups[tag]
        row['residual_views']=[g for g in log['goals'] if g['search'].get('residual_view')]
        row['mouth_goals']=[g for g in log['goals'] if g['search'].get('mouth')]
        row['decision_log']='selection_events' in log
        events=log.get('selection_events',[])
        row['rejections']=dict(Counter(ev['status'] for ev in events if not ev['accepted']))
        row['accepted_events']=sum(ev['accepted'] for ev in events)
        if row['decision_log']:
            assert row['accepted_events']==len(log['goals'])
        assert not row['completion_certified'] or log['coverage']['state']=='COVERAGE_COMPLETE'
        if not row['window']:
            assert row['physical_receipt']
        summary(row)
    rows=[p[0] for p in items]
    for name in ('budget_s','reference','safety'):
        assert all(r[name]==rows[0][name] for r in rows),name
    for name,data in [('trials',rows),('replay',replay()),('junction',split_leg()),
                      ('mouth',mouth_check()),('trim',trim_check()),('drift',drift_check()),
                      ('outward',outward_check())]:
        (DEST/(name+'.json')).write_text(json.dumps(data,default=plain,indent=2,allow_nan=False)+'\n')
    tables(rows,DEST)
    md=DEST/'results.md'
    text=md.read_text()
    for r in rows:
        if r['window']:
            name=r['run']
            text=text.replace('../../../mapping_output/'+name,'window/'+name)
    md.write_text(text)
    with md.open('a') as f:
        print('\n## 在线行为与缺口\n',file=f)
        print('每次转身记录其间新增的已登记地面三帧确认数，括号内为其中低顶数。问号表示动作结束前已转入其他阶段。接续以控制器确认出口为准。\n',file=f)
        print('| 开始 | 版本 | 侧扫 | 原地补扫 | 弧线接续 / 进入 | 50 cm 重走 / 反向 m | 地面缺口 / 其中低顶 | 非地面缺口 | 未知几何 | 全覆盖认证 |',file=f)
        print('|---|---|---|---|---:|---:|---:|---:|---:|---|',file=f)
        for r in rows:
            def hits(events,key):
                a=[g['search'][key] for g in events]
                return '、'.join('%s (%s)'%(s.get('new_floor','?'),s.get('new_low_floor','?')) for s in a) or '—'
            turns=hits(r['observations'],'side_observation')
            pivots=hits(r['residual_views'],'residual_view')
            c=Counter(event['event'] for event in r['corners'])
            ref=r['total']['sensitivity_cm']['50']
            t=r['online_at_departure']
            print(f"| {r['run'][9:15]} | {r['variant']} | {turns} | {pivots} | {c['exit']} / {c['enter']} | "
                  f"{ref['repeat_m']:.2f} / {ref['opposite_m']:.2f} | {t['floor']['missing']} / {t['low_roof_floor']['missing']} | "
                  f"{t['nonfloor']['missing']} | {t['unknown_geometry_units']} | {'通过' if r['completion_certified'] else '未通过'} |",file=f)
        print('\n## 候选复查与返程触发\n',file=f)
        for r in rows:
            rej='，'.join(f'{k} × {v}' for k,v in r['rejections'].items()) or '无拒绝'
            label=f"接收 {r['accepted_events']} 个目标，{rej}" if r['decision_log'] else '旧版未记录逐次复查'
            print(f"- {r['run']}，{r['trigger']}，{r['return_failure'] or '已停稳'}。{label}。",file=f)
        print('\n## 路口与相机高度\n',file=f)
        print('支路、连接段与平行返回段按接收目标计数。高处目标为返航前已登记的 2.4 到 2.5 米非地面目标。\n',file=f)
        print('| 开始 | 保留直行 / 实际提前转弯 | 支路预案 / 入口改道 / 连接 / 平行返回 | 弧线中断 | 高处缺口 / 目标 |',file=f)
        print('|---|---:|---:|---|---:|',file=f)
        for r in rows:
            c=Counter(e['event'] for e in r['corners'])
            legs=Counter(g['search'].get('branch_leg') for g in r['survey_pairs'])
            stops='、'.join(e['reason'] for e in r['corners'] if e['event']=='stop') or '—'
            h=r['upper_band']
            print(f"| {r['run'][9:15]} | {c['keep_approach']} / {c['trim']} | "
                  f"{len(r['gap_previews'])} / {len(r['mouth_goals'])} / {legs['link']} / {legs['return']} | "
                  f"{stops} | {h['unconfirmed_from_2_4m']} / {h['targets_from_2_4m']} |",file=f)
    draw(items,'all_runs.png',DEST)
    timeline(items)
    draw([v for v in items if not v[0]['window'] and v[0]['build'][:8] in ('0b9cfd0e',rows[-1]['build'][:8])],
         'comparison.png',DEST)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',type=Path,nargs='+')
    study(parser.parse_args().folders)
