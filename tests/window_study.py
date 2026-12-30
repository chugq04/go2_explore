"""Offline checks for paced graphical runs. Never feeds the planner."""
import argparse
from collections import Counter
import json
from pathlib import Path

from glide_study import evaluate, summary, read, OUT, draw, tables, plain
from route_metrics import command_intervals
import residual_study

DEST=OUT/'window'


def analyze(path,index):
    row,track,cmd=evaluate(path)
    log=read(path/'exploration.json')
    events=log['selection_events']
    assert sum(v['accepted'] for v in events)==len(log['goals'])
    assert not row['completion_certified'] or log['coverage']['state']=='COVERAGE_COMPLETE'
    row['row_sweeps']=bool(log['config'].get('row_sweeps'))
    row['row_passes']=[g for g in log['goals'] if g['search'].get('row_pass')]
    row['variant']='截图运行' if not index else ('桌排策略' if row['row_sweeps'] else '窗口验证')+f' {index}'
    row['residual_views']=[g for g in log['goals'] if g['search'].get('residual_view')]
    row['rejections']=dict(Counter(v['status'] for v in events if not v['accepted']))
    row['bend_checks']=[v for v in events if v.get('bend_check')]
    row['upper_band']=residual_study.upper_band(path)
    row['applied_last_sample']=cmd[-1].tolist()
    row['controller_last_command']=log['return_home']['last_command']
    row['shallow_entries']=[g for g in log['goals'] if g['search'].get('shallow_entry')]
    row['wall_extensions']=[g for g in log['goals'] if g['search'].get('wall_extension')]
    row['return_unsafe']=log['return_home']['failure_reason']=='current_pose_unsafe'
    if row['return_unsafe']:
        row['return_rejection']=log.get('last_rejection')
    row['render']=(log.get('physics_evaluation') or {}).get('performance')
    row['rviz']=any('OpenGl version' in line for line in (path/'rviz.log').read_text().splitlines())
    if index:
        assert row['physical_receipt'] and row['rviz'] and row['render']['render_p95_ms']>0
    # This threshold is for diagnostics on these archived runs only.
    # Did the estimated trace cross the middle of the back aisle before return?
    row['crossed_back_aisle']=None
    if row['boundary']['trusted']:
        left,right,bottom,top=row['boundary']['bounds']
        back=track[(track[:,0]<=row['return_started']) & (track[:,2]>top-.25*(top-bottom))]
        row['crossed_back_aisle']=bool(len(back) and back[:,1].min()<(left+right)/2<back[:,1].max())
    # Direct intersection of recorded camera actions with pivot-only commands.
    turns=command_intervals(cmd,4.,row['return_started'])
    camera_turn=0.
    for g in row['observations']+row['residual_views']:
        obs=g['search'].get('side_observation') or g['search']['residual_view']
        if 'end_s' in obs:
            camera_turn+=sum(max(0.,min(obs['end_s'],t['end'])-max(g['time'],t['start']))
                             for t in turns if t['kind']=='turn_only')
    row['observation_pivot_s']=camera_turn
    summary(row)
    return row,track,cmd


def study(paths):
    items=[analyze(p,i) for i,p in enumerate(paths)]
    rows=[r for r,_,_ in items]
    for key in ('budget_s','reference','safety','camera_route'):
        if not all(r[key]==rows[0][key] for r in rows):
            raise ValueError('Different '+key)
    (DEST/'trials.json').write_text(json.dumps(rows,indent=2,allow_nan=False,default=plain)+'\n')
    tables(rows,DEST)
    md=DEST/'results.md'
    text=md.read_text().replace('../../../mapping_output/'+paths[0].name,'baseline/'+paths[0].name)
    for r in rows:
        if r['row_sweeps']:
            prefix=f"/{r['run']}/exploration.json) | "
            text=text.replace(prefix+'glide |',prefix+'rows |')
    text+='''

## 窗口、路径交接和视觉证据

相机观察时间只计已记录的侧扫和原地补扫区间内的原地转向指令。弧线仅统计控制器的接续记录。远侧通过表示返航前，估计轨迹在感知边界上方四分之一区域内到过横向中线两侧。此指标仅供离线诊断。

| 运行 | 版本 | 渲染 P95 ms | 实时率 | 远侧通过 | 接续 / 入弯 | 观察转向 s | 重走 50 / 75 cm，m | 反向重走 50 / 75 cm，m | 探索冲突快照 / 返航包络失败 |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
'''
    for r in rows:
        perf=r['render']
        render='%.2f | %.3f'%(perf['render_p95_ms'],perf['real_time_factor']) if perf else '— | —'
        rates=r['total']['sensitivity_cm']
        pair=lambda key:' / '.join('%.2f'%rates[k][key] for k in ('50','75'))
        count=Counter(c['event'] for c in r['corners'])
        crossed={True:'是',False:'否',None:'边界未确认'}[r['crossed_back_aisle']]
        text+=f"| {r['variant']} | {r['build'][:8]} | {render} | {crossed} | "
        text+=f"{count['exit']} / {count['enter']} | {r['observation_pivot_s']:.1f} | {pair('repeat_m')} | {pair('opposite_m')} | {len(r['conflicts'])} / {int(r['return_unsafe'])} |\n"
    text+='''
以下为开始返航时的在线缺口。低顶是地面缺口的子集，使用在线雷达判别。离线桌下分区单独统计。未认证的任务不能报告为覆盖成功。

| 运行 | 地面 | 其中低顶 | 非地面 | 其中 2.4 至 2.5 m | 未知几何 | 穿越目标 | 触发 | 认证 |
|---|---:|---:|---:|---:|---:|---:|---|---|
'''
    for r in rows:
        a=r['online_at_departure']
        text+=f"| {r['variant']} | {a['floor']['missing']} | {a['low_roof_floor']['missing']} | "
        text+=f"{a['nonfloor']['missing']} | {r['upper_band']['unconfirmed_from_2_4m']} | {a['unknown_geometry_units']} | "
        text+=f"{len(r['portal_goals'])} | {r['trigger']} | {'通过' if r['completion_certified'] else '未通过'} |\n"
    text+="\n## 控制器与物理回执\n\n控制器最后请求和驱动最后一次采样分别列出，不能据零速请求推断已经停稳。失败样本路程只计到仿真结束。\n\n"
    text+="| 运行 | 返航 s | 末次请求 m/s | 末次采样 m/s | 结束距离 m | 返航失败原因 | 提前续行 / 朝向起点补扫 |\n|---|---:|---:|---:|---:|---|---:|\n"
    for r in rows:
        n=sum(g['search']['residual_view']['trigger']=='face_home' for g in r['residual_views'])
        text+=f"| {r['variant']} | {r['return_s']:.1f} | {r['controller_last_command'][0]:.2f} | {r['applied_last_sample'][1]:.2f} | "
        text+=f"{r['home_error_m']:.3f} | {r['return_failure'] or '—'} | {len(r['wall_extensions'])} / {n} |\n"
    text+="""
## 观察期间的在线证据

只统计观察开始时已登记且尚未确认的地面目标。在对应动作区间结束时检查是否满足三帧。低顶使用当时的高度掩码，可能包含其他组件，无法精确归为离线桌下分区。相邻的正常行走和返航观测另计。

| 运行 | 动作 | 区间 s | 新确认地面格 | 其中低顶格 |
|---|---|---:|---:|---:|
"""
    for r in rows:
        for g in sorted(r['observations']+r['residual_views'],key=lambda a:a['time']):
            ob=g['search'].get('side_observation') or g['search']['residual_view']
            if 'end_s' not in ob:
                continue
            kind=ob.get('trigger','侧扫')
            text+=f"| {r['variant']} | {kind} | {g['time']:.1f}–{ob['end_s']:.1f} | {ob['new_floor']} | {ob['new_low_floor']} |\n"
    text+="\n## 桌排路线目标\n\n记录接收时的仿真时间和末端坐标。接收目标后，实时地图与运动校验仍可中止该段。\n\n"
    text+="| 运行 | 时间 s | 类型 | 目标 XY m | 通道估计宽度 m | 预测新增目标 | 中止原因 |\n|---|---:|---|---|---:|---:|---|\n"
    for r in rows:
        for g in r['row_passes']:
            data=g['search']['row_pass']
            x,y=g['goal'][:2]
            stop=g['search'].get('abandoned',{}).get('reason','—')
            gap='—' if data['estimated_gap_m'] is None else '%.2f'%data['estimated_gap_m']
            text+=f"| {r['variant']} | {g['time']:.1f} | {data['stage']} | {x:.2f}, {y:.2f} | {gap} | {data['predicted_targets']} | {stop} |\n"
    md.write_text(text)
    draw(items,'comparison.png',DEST)
    residual_study.DEST=DEST
    residual_study.timeline(items)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',nargs='*',type=Path)
    study([DEST/'baseline/20261230_141611_989142',*parser.parse_args().runs])
