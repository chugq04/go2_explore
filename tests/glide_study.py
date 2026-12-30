"""Offline study of applied actions, repeated routes and D435i first-hit evidence."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from flow_study import OUT,analyze,tables,draw,plain,read

DEST=OUT/'glide'
BASELINES=('20261229_215848_374295','20261229_220841_608266','20261229_225310_762830')


def evaluate(path):
    r=read(path/'exploration.json')
    item=analyze(path,DEST)
    row,track,commands=item
    row['conflicts']=sorted(p.name for p in path.glob('conflict_*.json'))
    row['build']=hashlib.sha256(json.dumps(r['source_hashes_at_launch'],sort_keys=True).encode()).hexdigest()
    row['observations']=[g for g in r['goals'] if 'side_observation' in g['search']]
    row['bend_previews']=[g for g in r['goals'] if 'reserved_bend' in g['search']]
    row['gap_previews']=[g for g in r['goals'] if 'gap_branch' in g['search']]
    row['junction_watches']=[g for g in r['goals'] if g['search'].get('junction_watch')]
    row['home_lanes']=[g for g in r['goals'] if g['search'].get('home_lane')]
    row['abandoned']=[g for g in r['goals'] if g['search'].get('abandoned')]
    row['portal_goals']=[g for g in r['goals'] if g['search'].get('portal')]
    row['first_goal_s']=r['goals'][0]['time'] if r['goals'] else None
    row['first_forward_sample_s']=next((t for t,v,_,_ in commands if v>0),None)
    row['bypasses']=[g for g in r['goals'] if g['search'].get('search_space')=='verified_camera_bypass']
    row['refined_goals']=sum(bool(g['search'].get('refined_heading')) for g in r['goals'])
    # A physical receipt, estimate-based settling, and camera completion are
    # three different checks. Keep missing receipts and failed runs visible.
    row['physical_receipt']=bool(r.get('physics_evaluation'))
    row['confirmed_while_away']=row['online_at_departure']['floor']['confirmed']
    if row['camera_route']=='glide' and (not row['zero_reverse'] or row['planner_error']):
        raise AssertionError('Check controller or worker '+path.name)
    return item


def summary(r):
    b=r['before']
    pct=' / '.join('%.2f'%(100*r['departure'][group]['fraction']) for group in ('floor','under_desks','nonfloor'))
    print(r['run'],r['build'][:8],pct,'home',r['home_success'],'contacts',r['contacts'],'fell',r['fell'],
          'conflicts',len(r['conflicts']),'looks',len(r['observations']),'bends',len(r['bend_previews']),
          'branches',len(r['gap_previews']),'pair',len(r['survey_pairs']),
          'home_lanes',len(r['home_lanes']),'watches',len(r['junction_watches']),
          'arcs',len(r['applied_arcs']),'counter',len(b['counterturns']),
          'length %.2f, turn %.1f, idle %.1f, repeat35 %.2f, repeat50 %.2f'%(
            r['full']['length_m'],b['pivot_s'],b['zero_s'],r['total']['repeat_m'],
            r['total']['sensitivity_cm']['50']['repeat_m']))


def main(folders):
    DEST.mkdir(exist_ok=True)
    items=[evaluate(path) for path in folders]
    rows=[v[0] for v in items]
    for name in ('budget_s','reference','safety'):
        if any(r[name]!=rows[0][name] for r in rows):
            raise ValueError('Incompatible '+name)
    builds={}
    for row in rows:
        if row['camera_route']=='glide':
            group=builds.setdefault(row['build'],[])
            group.append(row['run'])
            row['variant']='方案 %d    第 %d 次'%(list(builds).index(row['build'])+1,len(group))
        summary(row)
    (DEST/'trials.json').write_text(json.dumps(rows,indent=2,allow_nan=False,default=plain)+'\n')
    tables(rows,DEST)
    with (DEST/'results.md').open('a') as out:
        print('\n## 同预算路线与观察记录\n',file=out)
        print('每次侧扫显示动作区间内新增三帧确认的已登记地面格 / 其中低顶格。无侧扫记录用横线表示。预选拐点只统计已接收的路径，实际弧线以指令为准。\n',file=out)
        print('| 开始时间 | 版本 | 50 cm 重走 / 反向 (m) | 最长零速 (s) | 侧扫新增 | 预选拐点 | 机身占据冲突记录 | 全覆盖认证 |',file=out)
        print('|---|---|---:|---:|---|---:|---:|---|',file=out)
        for r in rows:
            name=r.get('variant',r['camera_route'])
            radius=r['total']['sensitivity_cm']['50']
            events=[g['search']['side_observation'] for g in r['observations']]
            hits='，'.join('%s / %s'%(s.get('new_floor','?'),s.get('new_low_floor','?')) for s in events) or '—'
            print(f"| {r['run'][9:15]} | {name} | {radius['repeat_m']:.2f} / {radius['opposite_m']:.2f} | "
                  f"{r['before']['longest_zero_s']:.1f} | {hits} | {len(r['bend_previews'])} | "
                  f"{len(r['conflicts'])} | {'通过' if r['completion_certified'] else '未通过'} |",file=out)
        print('\n## 转弯、支路与保护返航\n',file=out)
        print('弧线发出混合指令后可能因复核失败停止。完成次数仅计控制器确认接续的出口。'
              '支路三列依次为接收到路口的目标、接收到横向连接段的目标和接收到平行回程的目标。'
              '目标接收不保证整段走完。重走与反向重走包含返航。\n',file=out)
        print('| 开始时间 | 弧线完成 / 进入 | 中断原因 | 支路 / 连接 / 回程 | 75 cm 重走 / 反向 (m) | 返航触发 | 返航失败原因 |',file=out)
        print('|---|---:|---|---:|---:|---|---|',file=out)
        for r in rows:
            exits=sum(c['event']=='exit' for c in r['corners'])
            starts=sum(c['event']=='enter' for c in r['corners'])
            stops=', '.join(c['reason'] for c in r['corners'] if c['event']=='stop') or '—'
            kinds=[g['search'].get('branch_leg') for g in r['survey_pairs']]
            radius=r['total']['sensitivity_cm']['75']
            print(f"| {r['run'][9:15]} | {exits} / {starts} | {stops} | "
                  f"{len(r['gap_previews'])} / {kinds.count('link')} / {kinds.count('return')} | "
                  f"{radius['repeat_m']:.2f} / {radius['opposite_m']:.2f} | "
                  f"{r['trigger']} | {r['return_failure'] or '—'} |",file=out)
        print('\n## 启动和剩余任务\n',file=out)
        print('首目标为接收时间，首前进为首次记录到正速度的采样时间。'
              '缺口与未知量均使用返航触发时的在线证据。各次目标集会变化。\n',file=out)
        print('| 日期与时间 | 源码组 | 首目标 / 首前进 (s) | 绕障目标 | 穿桌目标 | 地面缺口 / 其中低顶 | 非地面缺口 | 未知几何 |',file=out)
        print('|---|---|---:|---:|---:|---:|---:|---:|',file=out)
        for r in rows:
            status=r['online_at_departure']
            t=' / '.join('—' if v is None else f'{v:.3f}' for v in (r['first_goal_s'],r['first_forward_sample_s']))
            print(f"| {r['run'][:15]} | {r['build'][:8]} | {t} | {len(r['bypasses'])} | {len(r['portal_goals'])} | "
                  f"{status['floor']['missing']} / {status['low_roof_floor']['missing']} | "
                  f"{status['nonfloor']['missing']} | {status['unknown_geometry_units']} |",file=out)
    draw(items,'all_runs.png',DEST)
    if builds:
        latest=list(builds.values())[-1]
        chosen=[p for p in items if p[0]['run'] in (*BASELINES[-2:],*latest)]
        draw(chosen,'comparison.png',DEST)
        if len(builds)>=2:
            # Include both trials of the build first demonstrating the
            # parallel exit as well as all repeats of the latest build.
            anchors=('20261229_234413_973498','20261229_234718_945364')
            paired=[p for p in items if p[0]['run'] in (*anchors,*latest)]
            draw(paired,'junction_comparison.png',DEST)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folders',nargs='+',type=Path)
    main(p.parse_args().folders)
