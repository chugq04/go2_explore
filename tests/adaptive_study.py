"""Independent post-run D435i audit and matched route metrics per layout."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import camera_reference as audit
from camera_study import read,fast_windows
from compare_camera_routes import measure
from flow_study import motion,applied_arcs,plain
from route_metrics import anchored_path
from mapping.sim_layout import load_layout,xml

DEST=ROOT/'tests/camera_audit_results/adaptive'
LABEL={'office':'双排桌','oblique':'斜放单桌和柜体','islands':'三组独立障碍，无桌'}
LEGACY={'20261230_153959_906566','20261230_154800_919678'}
refs={}


def reference(folder,start):
    legacy=folder.name in LEGACY
    spec=read(folder/'sim_layout.json') if not legacy else {'layout':'office'}
    layout=spec['layout']
    source=((ROOT/'scene.xml').read_bytes()+(ROOT/'office.xml').read_bytes()
            if layout=='office' else xml(layout).encode())
    digest=hashlib.sha256(source).hexdigest()
    if not legacy and digest!=spec['xml_sha256']:
        raise ValueError('Different simulator layout')
    key=(digest,tuple(start))
    if key not in refs:
        params=dict(layout=layout,xml_sha256=digest)
        # Avoid regenerating a few million static first hits per trial.
        # A mismatched start, fixture, code, model or lattice forces a rebuild.
        for path in DEST.glob('*.npz'):
            if len(path.stem)!=64:
                continue
            meta=read(path.with_suffix('.json'))
            if (meta.get('fixture')!=params or meta['initial_estimate']!=start.tolist()
                    or meta['mujoco']!=audit.mj.__version__
                    or any(audit.sha(ROOT/name)!=v for name,v in meta['sources'].items())):
                continue
            with np.load(path,allow_pickle=False) as z:
                f,s,d=z['floor'],z['surface'],z['desk']
            fingerprint=hashlib.sha256(f.astype('<i8').tobytes()+s.astype('<i8').tobytes()
                                       +d.tobytes()).hexdigest()
            if fingerprint==path.stem==meta['target_sha256']:
                refs[key]=(f,s,d,fingerprint)
                break
        else:
            refs[key]=audit.reference(start,loader=lambda:load_layout(layout),out=DEST,fixture=params)
    return layout,refs[key]


def check_evidence(folder, ref, report):
    """Reconstruct the decision masks independently from class-specific counts."""
    with np.load(folder/'targets_at_return.npz') as target:
        assert target['resolution_m']==.1 and target['floor_layer']==0
        assert target['nonfloor_z_index_offset']==1
        origin=target['origin_xy_cells']
        targets=target['targets']
        confirmed=target['confirmed']
    counts=np.zeros(targets.shape,dtype=np.int64)
    with np.load(folder/'camera_at_return.npz') as camera:
        cells=camera['cells']
        for layer in ('floor','nonfloor'):
            ids=cells.copy()
            ids[:,:2]-=origin
            ids[:,2]=0 if layer=='floor' else cells[:,2]+1
            valid=((ids>=0)&(ids<targets.shape)).all(axis=1)
            if layer=='nonfloor':
                valid &= ids[:,2]>0
            # Votes on opposite sides of ground zero cannot be added.
            np.maximum.at(counts,tuple(ids[valid].T),camera[layer+'_counts'][valid])
    assert np.array_equal(counts>=3,confirmed) and not (confirmed&~targets).any()
    gaps=targets&~confirmed
    result={}
    for i,(key,section) in enumerate((('floor',np.s_[:,:,0]),('nonfloor',np.s_[:,:,1:]))):
        missing=gaps[section]
        bins=np.bincount(counts[section][missing],minlength=3)
        assert int(bins.sum())==report[key]['missing']
        result[key]=dict(zero_one_two_frames=bins.tolist())
        # A dynamic fixture has no matching static reference. Its saved
        # first-hit counts still have to reproduce the decision masks.
        if ref is None:
            continue
        holes=np.argwhere(missing)
        holes[:,:2]+=origin
        common=set(map(tuple,holes))&set(map(tuple,ref[i]))
        result[key]['also_in_static_reference']=len(common)
    return result


def branch_intervals(folder, log):
    """Bracket accepted decisions with the saved 1 Hz camera reports."""
    accepted=log['goals']
    reviews=[]
    goals=[(i,g) for i,g in enumerate(accepted) if 'branch_comparison' in g['search']]
    if not goals:
        return reviews
    samples=[json.loads(t) for t in (folder/'mission.jsonl').read_text().splitlines()]
    for i,g in goals:
        s=g['search']
        end=log['return_home']['started']
        if i+1<len(accepted):
            end=min(end,accepted[i+1]['time'])
        # No interpolation, no mixing in the next command or return.
        rows=[q for q in samples if g['time']<=q['t']<end]
        item=dict(**s['branch_comparison'],local_selected=bool(s.get('residual_view')),
                  start_s=g['time'],next_goal_or_return_s=end,measured=None)
        if len(rows)>=2:
            item['measured']=dict(first_s=rows[0]['t'],last_s=rows[-1]['t'])
            for key in ('floor','nonfloor'):
                item['measured'][key]=int(rows[-1]['coverage_decision'][key]['confirmed']-
                                          rows[0]['coverage_decision'][key]['confirmed'])
        reviews.append(item)
    return reviews


def trial(folder):
    log=read(folder/'exploration.json')
    cfg=log['config']
    launch=read(folder/'launch.json')
    sources=launch['source_hashes']
    assert launch['config']==cfg and launch['hardware_connection'] is False
    assert log['source_hashes_at_launch']==sources and not log['truth_used_for_planning']
    assert not cfg.get('sim_layout') and not cfg.get('layout')
    if folder.name not in LEGACY:
        with zipfile.ZipFile(DEST/(folder.name+'_sources.zip')) as z:
            for key,digest in sources.items():
                assert hashlib.sha256(z.read(key)).hexdigest()==digest
            for key in ('scene.xml','office.xml','mapping/sim_layout.py','run_office.py'):
                assert z.read(key)==(ROOT/key).read_bytes()
            assert json.loads(z.read('sim_layout.json'))==read(folder/'sim_layout.json')
    track=np.load(folder/'exploration_map.npz')['trajectory']
    layout,ref=reference(folder,track[0,1:4])
    before=audit.evaluate(folder,ref,'camera_at_return.npz',out=DEST)
    final=audit.evaluate(folder,ref,out=DEST)
    cmd=np.array(log['applied_command_samples'])
    home=log['return_home']
    row=measure(folder)
    events=log['selection_events']
    goals=[g['search'] for g in log['goals']]
    policy='rows' if cfg.get('row_sweeps') else cfg['camera_route']
    if policy=='adaptive':
        assert not any('row_pass' in g for g in goals)
    row.update(layout=layout,policy=policy,
        config_sha256=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),
        build=hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest(),
        reference=ref[3],departure=before['height_separated'],final=final['height_separated'],
        trigger=home['trigger'],failure=home['failure_reason'],switch=home['started'],
        state=log['run_state'],certified=log['camera_completion_certified'],
        physics=log['physics_evaluation'],rviz='OpenGl version' in (folder/'rviz.log').read_text(),
        online=log['camera_at_return']['coverage'],camera_frames=before['frames'],
        gap_evidence=check_evidence(folder,ref,log['camera_at_return']['coverage']),
        transport=log['camera_frame_transport'],speed=fast_windows(folder,cmd),
        time_limit=cfg['exploration_time_limit_s'],body=log['body_envelope']['expanded_sha256'],
        planning_interpolation=cfg['planning_interpolation_m'],
        before=motion(track,cmd,home['started']),total=motion(track,cmd,cmd[-1,0]),
        applied_arcs=applied_arcs(track,cmd),corners=dict(Counter(v['event'] for v in log['corner_events'])),
        goal_counts=dict(Counter(g['search_space'] if 'search_space' in g else 'other' for g in goals)),
        adaptive_selected=sum(bool(g.get('adaptive')) for g in goals),
        passage_checks=dict(Counter(g['passage_connectivity'] for g in goals if 'passage_connectivity' in g)),
        branch_reviews=branch_intervals(folder,log),
        portal_selected=sum(bool(g.get('portal')) for g in goals),
        closing_selected=sum('closing_view' in g for g in goals),
        guarded_preview=sum(bool(g.get('guarded_preview')) for g in goals),
        exits_predicted=sum(bool(g.get('exit_prediction')) for g in goals),
        rejections=dict(Counter(v['status'] for v in events if not v['accepted'])),
        worker_error=log['candidate_worker']['error'],
        worker_p95_s=float(np.percentile([v['worker_wall_s'] for v in events],95)) if events else None,
        changes=log['mode_events'])
    print(folder.name,policy,layout,row['build'][:8],row['state'],row['home_success'],
          'm',round(row['full']['length_m'],2),'opposite',row['total']['opposite_m'],
          'selected',row['adaptive_selected'],'gaps',row['online']['floor']['missing'],flush=True)
    return row,folder,track,ref


def pct(x):
    return '—' if x is None else f'{x*100:.2f}'


def panels(items,filename='routes.png'):
    # Plot full reference lattice without a table/room template.
    w,h=580,610
    columns=min(2,len(items))
    rows=(len(items)+columns-1)//columns
    im=Image.new('RGB',(w*columns+36,h*rows+145),'#f4f7f9')
    d=ImageDraw.Draw(im)
    def label(x,y,s,size=17,bold=False,color='#173251'):
        font='/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if bold else 'Regular')+'.ttc'
        d.text((x,y),s,font=ImageFont.truetype(font,size,index=2),fill=color)
    label(30,14,'Go2    /    探索轨迹与返航前的地面盲区',29,True)
    for i,(title,color) in enumerate([('地面三帧确认','#78cdbc'),('缺少证据','#ed8066'),
                                       ('自主探索','#154373'),('保护返航','#8746bc')]):
        x=32+i*154
        d.rectangle((x,77,x+16,92),fill=color)
        label(x+24,69,title,17)
    for i,(r,folder,track,ref) in enumerate(items):
        x0=34+w*(i%columns)
        dy=h*(i//columns)
        label(x0,120+dy,LABEL[r['layout']]+'   /   '+r['policy']+'   '+r['run'][9:15],21,True)
        with np.load(folder/'camera_at_return.npz') as z:
            seen=set(map(tuple,z['cells'][z['floor_counts']>=3,:2].tolist()))
        floor=ref[0]
        lo=floor.min(axis=0)
        hi=floor.max(axis=0)
        def xy(p):
            return (x0+5*(10*p[0]-lo[0]),174+dy+5*(hi[1]+1-10*p[1]))
        for a,b in floor:
            x,y=x0+5*(a-lo[0]),174+dy+5*(hi[1]-b)
            d.rectangle((x,y,x+3,y+3),fill='#78cdbc' if (a,b) in seen else '#ed8066')
        for part,color in ((track[track[:,0]<=r['switch']],'#154373'),
                           (track[track[:,0]>=r['switch']],'#8746bc')):
            if len(part)<2:continue
            line=[xy(p) for p in anchored_path(part)[:,1:3]]
            if len(line)<2:continue
            d.line(line,fill='white',width=7)
            d.line(line,fill=color,width=4)
            points=np.asarray(line)
            along=np.r_[0.,np.linalg.norm(np.diff(points,axis=0),axis=1).cumsum()]
            for s in np.arange(63.,along[-1]-12.,155.):
                center=points[np.searchsorted(along,s)]
                v=points[np.searchsorted(along,s+9)]-points[np.searchsorted(along,s-9)]
                if np.linalg.norm(v)<8.:continue
                v/=np.linalg.norm(v)
                side=np.array([-v[1],v[0]])
                marker=[center+v*10,center-v*6+side*7,center-v*6-side*7]
                d.polygon(list(map(tuple,marker)),fill=color,outline='white')
        x,y=xy(track[0,1:3])
        d.ellipse((x-7,y-7,x+7,y+7),outline='#173251',fill='white',width=4)
        text='地面 '+pct(r['departure']['floor']['fraction'])+'%%    全程 %.2f m    反向重走 %.2f m'%(
            r['full']['length_m'],r['total']['opposite_m'])
        label(x0,638+dy,text,18,True)
        label(x0,674+dy,('返航停稳' if r['home_success'] else '返航失败')+'    '+r['state'],17)
    label(34,im.height-45,'圆点表示起点，箭头表示行进方向。轨迹来自 FAST-LIO2，地面以各布局的独立有限参考集核验。',16)
    im.save(DEST/filename)


def main(folders):
    DEST.mkdir(exist_ok=True)
    items=[trial(folder) for folder in folders]
    rows=[v[0] for v in items]
    for key in ('time_limit','body','planning_interpolation'):
        assert len({r[key] for r in rows})==1
    for layout in LABEL:
        assert len({r['reference'] for r in rows if r['layout']==layout})<=1
    (DEST/'trials.json').write_text(json.dumps(rows,indent=2,allow_nan=False,default=plain)+'\n')
    lines=['# 各布局的带窗口记录','',
        '按同一布局内的相机参考集比较。路程和反向重走含返程，转向、零速和视觉匹配统计至发起返航。失败时路程截断。','',
        '| 运行 | 布局 | 策略 | 版本 | 自适应段 | 全程 m | 反向重走 m | 原地转向 s | 零速 s | 弧线完成 / 进入 | 开阔速度 m/s | 停稳误差 cm | 接触 / 跌倒 |',
        '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        name=r['run']
        title='['+name[9:15]+'](../../../mapping_output/'+name+'/exploration.json)'
        speed=r['speed']['median_mps']
        home='%.2f'%(100*r['home_error_m']) if r['home_success'] else '失败'
        safety='%d / %d'%(len(r['contacts']),r['fell']) if r['physics'] else '无回执'
        c=r['corners']
        lines.append('| '+' | '.join([title,LABEL[r['layout']],r['policy'],r['build'][:8],
            str(r['adaptive_selected']),'%.2f'%r['full']['length_m'],'%.2f'%r['total']['opposite_m'],
            '%.1f'%r['before']['pivot_s'],'%.1f'%r['before']['zero_s'],
            '%d / %d'%(c.get('exit',0),c.get('enter',0)),'%.3f'%speed if speed else '—',home,safety])+' |')
    lines+=['','| 运行 | 返航前地面 / 桌下 / 非地面 % | 含返程地面 / 桌下 / 非地面 % | 在线缺地面 / 非地面格 | 未知几何单元 | 触发原因 | 任务 | 归档 |',
            '|---|---|---|---:|---:|---|---|---|']
    for r in rows:
        name=r['run']
        def show(phase):
            return ' / '.join(pct(r[phase][key]['fraction']) for key in ('floor','under_desks','nonfloor'))
        cells=' / '.join(str(r['online'][k]['missing']) for k in ('floor','nonfloor'))
        link='历史运行' if name in LEGACY else '[源码]('+name+'_sources.zip)'
        lines.append('| '+' | '.join(['['+name[9:15]+']('+name+'_departure.json)',show('departure'),show('final'),
                     cells,str(r['online']['unknown_geometry_units']),r['trigger'],r['state'],link])+' |')
    lines+=['','## 选路与执行','',
            '下表分开统计探索和返程。后继段和弧线的预测仅影响排序，实际入弯与完成次数见上表。顺路补扫仍属于探索。','',
            '| 运行 | 探索 m | 返程 m | 探索反向重走 m | 后继段有增益 | 可入弯预览 | 顺路补扫 | 选点 P95 s | 返航失败原因 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        d=r['explore']['length_m']
        lines.append('| '+' | '.join([r['run'][9:15],'%.2f'%d,'%.2f'%(r['full']['length_m']-d),
                     '%.2f'%r['before']['opposite_m'],str(r['exits_predicted']),str(r['guarded_preview']),
                     str(r['closing_selected']),'%.2f'%r['worker_p95_s'] if r['worker_p95_s'] else '—',
                     str(r['failure'] or '—')])+' |')
    lines+=['','## 通过实时复核的支路选择和低顶通道','',
            '表中为已接收的目标。支路连通性使用当前已测通道估算，不代表对可达性的完整证明。多次接受仅代表多次选点。','',
            '| 运行 | 单通道 / 有替代 / 不足 / 段短 | 支路比较次数 | 选择原地观察 | 整段低顶穿越目标 |',
            '|---|---:|---:|---:|---:|']
    for r in rows:
        reviews=r['branch_reviews']
        types=Counter(r['passage_checks'])
        types.update(v['connectivity'] for v in reviews if v['local_selected'])
        checks=' / '.join(str(types[t]) for t in ('single','alternative','insufficient','short'))
        lines.append('| '+' | '.join([r['run'][9:15],checks,str(len(reviews)),
                     str(sum(v['local_selected'] for v in reviews)),str(r['portal_selected'])])+' |')
    if any(r['branch_reviews'] for r in rows):
        lines+=['','### 支路比较后的新增证据','',
                '预测列为加权目标数每秒。实测列取接受目标至下一目标或返航前，区间内首尾两条 1 Hz 报告的确认格数变化。含执行、等待和传感器延迟，不作因果归因。','',
                '| 运行 | 选点时刻 s | 决定 | 原计划 m | 本地 / 往返预测 | 实测区间 s | 新增地面 / 非地面格 |',
                '|---|---:|---|---:|---:|---:|---:|']
        for r in rows:
            for item in r['branch_reviews']:
                obs=item['measured']
                lines.append('| '+' | '.join([r['run'][9:15],'%.1f'%item['start_s'],
                    '转向观察' if item['local_selected'] else '沿原段行走',
                    '%.2f'%item['proposed_length_m'],'%.1f / %.1f'%(item['local_rate'],item['excursion_rate']),
                    '%.1f–%.1f'%(obs['first_s'],obs['last_s']) if obs else '—',
                    '%d / %d'%(obs['floor'],obs['nonfloor']) if obs else '—'])+' |')
    lines+=['','## 返航前缺口的相机帧数','',
            '从地面和非地面票数独立重建确认掩码，并逐格核对在线记录。交集是在线缺口中也被有限静态参考集采到的格数，未出现在参考集的格子仍保留为未决。','',
            '| 运行 | 地面 0 / 1 / 2 帧 | 与参考集交集 | 非地面 0 / 1 / 2 帧 | 与参考集交集 | 近距离反向转头次数 |',
            '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        fields=[r['run'][9:15]]
        for key in ('floor','nonfloor'):
            gap=r['gap_evidence'][key]
            fields.extend([' / '.join(map(str,gap['zero_one_two_frames'])),str(gap['also_in_static_reference'])])
        fields.append(str(len(r['before']['counterturns'])))
        lines.append('| '+' | '.join(fields)+' |')
    # Only group runs using the very same sources AND planner configuration.
    groups={}
    for item in items:
        r=item[0]
        if r['policy']=='adaptive':
            groups.setdefault((r['build'],r['config_sha256']),[]).append(item)
    matched=[(key,group) for key,group in groups.items() if set(q[0]['layout'] for q in group)==set(LABEL)]
    if matched:
        lines+=['','## 同一版本的跨布局对照','',
                '按源码清单和完整规划配置的 SHA-256 分组。每张图第一格为有物理回执的旧桌排策略基线，另三格为同一版本各布局的末次运行。完整表格保留全部试验。','']
        baseline=[q for q in items if q[0]['policy']=='rows' and q[0]['physics']][-1:]
        for (build,cfg),group in matched:
            name='routes_'+build[:8]+'_'+cfg[:8]+'.png'
            last={q[0]['layout']:q for q in group}
            panels(baseline+[last[k] for k in LABEL],name)
            index='、'.join(item[0]['run'][9:15] for item in group)
            lines.append(f'- [源码 `{build[:8]}`，配置 `{cfg[:8]}`]({name})。运行 {index}。')
    if len(matched)>=2:
        (prev,prev_cfg),first=matched[-2]
        (last,last_cfg),second=matched[-1]
        if prev_cfg==last_cfg:
            lines+=['','### 同配置两次实测的变化','',
                f'按场景计算 `{last[:8]}` 减 `{prev[:8]}`，每个版本取对应布局的末次样本。里程含返程，转向和匹配率统计至保护返航前。单次差值不能解释为单个模块的因果效果。','',
                '| 布局 | 全程 m | 反向重走 m | 原地转向 s | 地面百分点 | 非地面百分点 | 最大连通地面缺口格数（前 → 后） |',
                '|---|---:|---:|---:|---:|---:|---:|']
            for layout in LABEL:
                a,b=[next(q[0] for q in reversed(group) if q[0]['layout']==layout)
                     for group in (first,second)]
                def delta(section,key):
                    return b[section][key]-a[section][key]
                def change(key):
                    return 100*(b['departure'][key]['fraction']-a['departure'][key]['fraction'])
                ok=a['home_success'] and b['home_success']
                holes='%d → %d'%(a['departure']['floor']['largest_cells'],b['departure']['floor']['largest_cells'])
                lines.append('| '+' | '.join([LABEL[layout],
                    '%+.2f'%delta('full','length_m') if ok else '返航失败',
                    '%+.2f'%delta('total','opposite_m') if ok else '返航失败',
                    '%+.1f'%delta('before','pivot_s'),'%+.2f'%change('floor'),
                    '%+.2f'%change('nonfloor'),holes])+' |')
    (DEST/'results.md').write_text('\n'.join(lines)+'\n')
    # Last tested build for each layout, plus the last complete row baseline.
    chosen={}
    for item in items:
        r=item[0]
        if r['policy']=='adaptive' or r['physics']:
            chosen[r['policy'],r['layout']]=item
    panels(sorted(chosen.values(),key=lambda item:(item[0]['policy']=='adaptive',
                 list(LABEL).index(item[0]['layout']))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',nargs='+',type=Path)
    main(parser.parse_args().folders)
