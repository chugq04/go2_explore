"""Compare measured LIO routes and applied simulation commands. Offline only."""
import argparse
from pathlib import Path
import json
import hashlib
import zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from camera_study import OUT,read
from visual_route_study import record
from route_metrics import anchored_path,command_intervals,bouts
from tests.audit_view_run import restore,plain
from exploration.return_route import plan_return

DEST=OUT/'flow'


def bend_replay(folder,r):
    """Locate an earlier safe pivot on the same planned line. Offline only."""
    from scipy import ndimage as ndi
    from preview_visual_route import load
    from exploration import aisle
    from exploration.async_select import snapshot
    from exploration.sweep import choose_sweep
    e=load(folder)
    e.now=86.
    e.history=[q for q in e.history if q[0]<=e.now]
    e.pose=np.array(e.history[-1][1:4])
    e.map.current_pose=(*e.pose,0.)
    commands=np.array(r['applied_command_samples'])
    e.last_command=commands[commands[:,0]<=e.now][-1,1:]
    prior,goal=[g for g in r['goals'] if g['time']<e.now][-2:]
    e.goal=np.array(goal['goal'])
    e.last_plan_info=goal['search']
    e.follower.set_path([tuple(prior['goal']),tuple(e.goal)])
    s=snapshot(e,e.goal)
    clear=ndi.distance_transform_edt(~e.grid['obstacle'])*e.map.resolution
    if choose_sweep(s,clear) or choose_sweep(s,clear,refine=True):
        raise AssertionError('Expected no ordinary sweep at original vertex')
    path,gain,info=aisle.earlier_bend(s,clear)
    if not aisle.adopt_bend(e,dict(path=path,info=info,epoch=e._route_epoch)):
        raise AssertionError('Expected a safe earlier bend on this map')
    return dict(run=folder.name,replay_only=True,executed=False,final_map_and_ledger=True,
                history_until=e.now,pose=e.pose,applied=e.last_command,path=path,
                predicted_gain=gain,info=info)


def paired_replay(folder,r):
    """Evaluate a prior committed waypoint against later sensor data only."""
    from scipy import ndimage as ndi
    from preview_visual_route import load
    from exploration import aisle
    e=load(folder)
    e.now=159.
    goal=next(g for g in reversed(r['goals']) if g['time']<e.now)
    e.history=[p for p in e.history if p[0]<=e.now]
    e.pose=np.array(goal['goal'])
    e.last_plan_info=goal['search']
    e.map.current_pose=(*e.pose,0.)
    clear=ndi.distance_transform_edt(~e.grid['obstacle'])*e.map.resolution
    first=aisle.paired_view(e,clear)
    if not first or not aisle.pair_clear(e,first[0],first[2]['survey_exit']):
        raise AssertionError('Missing first leg or braking clearance')
    e.pose=np.array(first[0][-1])
    e.last_plan_info=first[2]
    e.now+=13.
    second=aisle.paired_view(e,clear)
    if not second or not all(e.valid(a,b) for leg in (first,second) for a,b in zip(leg[0],leg[0][1:])):
        raise AssertionError('Invalid handoff')
    return dict(run=folder.name,replay_only=True,executed=False,final_map_and_ledger=True,
                anchor_goal_time=goal['time'],history_until=159.,base_height_m=e.base_height,
                first_leg=first,second_leg_at_nominal_endpoint=second)


def offset_replay(folder):
    e,r=restore(folder)
    if r['return_home']['last_plan']['reason']!='unsafe_home':
        raise ValueError('Expected a blocked exact start pose')
    initial=hashlib.sha256(e.map.hits.tobytes()+e.map.free.tobytes()).hexdigest()
    path,meta=plan_return(e,max_wall_s=8.)
    if not path and meta['reason']=='unsafe_home':
        if e.valid(e.start,e.start):
            raise AssertionError('Expected blocked centre')
        cell=tuple(e.last_rejection['details']['voxel'])
        if initial!=hashlib.sha256(e.map.hits.tobytes()+e.map.free.tobytes()).hexdigest():
            raise AssertionError('Map changed')
        return dict(run=folder.name,replay_only=True,final_map=True,executed=False,path=[],
                    planning=meta,blocked_start=cell,raw_hits=e.map.raw_hit_history[cell],
                    free_frames=e.map.free_scan_counts[cell],unchanged_sha256=initial)
    if not path or meta['method']!='offset_home_approach':
        raise AssertionError(meta)
    a,b=path[-2:]
    reach=.15*e.follower.horizon
    end=(b[0]+reach*np.cos(b[2]),b[1]+reach*np.sin(b[2]),b[2])
    if (not all(e.valid(u,v) for u,v in zip(path,path[1:])) or not e.valid(a,end)
            or np.linalg.norm(e.start[:2]-b[:2])>.12 or e.valid(e.start,e.start)):
        raise AssertionError('Invalid offset test')
    cell=tuple(e.last_rejection['details']['voxel'])
    if initial!=hashlib.sha256(e.map.hits.tobytes()+e.map.free.tobytes()).hexdigest():
        raise AssertionError('Map changed')
    return dict(run=folder.name,replay_only=True,final_map=True,executed=False,path=path,
                planning=meta,blocked_start=cell,raw_hits=e.map.raw_hit_history[cell],
                free_frames=e.map.free_scan_counts[cell],extra_braking_endpoint=end,
                unchanged_sha256=initial)


def retrace_samples(path):
    """Compare 5cm arc length samples, not visits to quantized pose cells."""
    s=np.r_[0.,np.linalg.norm(np.diff(path[:,1:3],axis=0),axis=1).cumsum()]
    step=.05
    d=np.arange(step/2,s[-1],step)
    def pos(t):
        return np.column_stack([np.interp(t,s,path[:,i]) for i in (1,2)])
    xy=pos(d)
    u=pos(d+.20)-pos(d-.20)
    u/=np.maximum(1.e-9,np.linalg.norm(u,axis=1,keepdims=True))
    nearest=np.full(len(d),np.inf)
    opposite=np.full(len(d),np.inf)
    for i in range(30,len(d)):
        distances=np.linalg.norm(xy[:i-29]-xy[i],axis=1)
        nearest[i]=distances.min()
        opposed=(u[:i-29]@u[i])<-.70710678
        if opposed.any():
            opposite[i]=distances[opposed].min()
    return xy,nearest,opposite,step


def retraced(path):
    xy,nearest,opposite,step=retrace_samples(path)
    def at(radius):
        return dict(repeat_m=float((nearest<radius).sum()*step),opposite_m=float((opposite<radius).sum()*step))
    return dict(**at(.35),sensitivity_cm={str(cm):at(cm/100.) for cm in (25,35,50,75)})


def motion(track,commands,stop):
    intervals=command_intervals(commands,4.,stop)
    segments=bouts(intervals)
    duration=lambda kind:float(sum(v['duration'] for v in intervals if v['kind']==kind))
    events=[v for v in segments if v['kind']=='turn_only']
    drives=[v for v in segments if v['kind']=='translation']
    arc=[v for v in segments if v['kind']=='mixed']
    # Count switches of pivot direction separated by little travel. A single
    # front-and-back shuffle can register more than one such event.
    pivots=[]
    for v in intervals:
        if v['kind']=='turn_only':
            side=int(np.sign(v['velocity'][2]))
            if pivots and pivots[-1][2]==side and v['start']-pivots[-1][1]<.25:
                pivots[-1][1]=v['end']
            else:
                pivots.append([v['start'],v['end'],side])
    def pos(t):
        return np.array([np.interp(t,track[:,0],track[:,j]) for j in (1,2)])
    counter=[]
    for a,b in zip(pivots,pivots[1:]):
        if a[2]!=b[2] and b[0]-a[1]<4. and np.linalg.norm(pos(a[1])-pos(b[0]))<.50:
            counter.append([round(a[1],3),round(b[0],3)])
    path=anchored_path(track[(track[:,0]>=4.)&(track[:,0]<=stop)])
    holds=[v for v in segments if v['kind']=='zero_or_subthreshold']
    return dict(**retraced(path),pivot_s=duration('turn_only'),pivot_bouts=len(events),
                longest_zero_s=max((v['duration'] for v in holds),default=0.),
                pauses_over_2s=[v for v in holds if v['duration']>2.],
                mixed_s=duration('mixed'),mixed_bouts=len(arc),translation_bouts=len(drives),
                zero_s=duration('zero_or_subthreshold'),counterturns=counter,
                yaw_command_abs_rad=float(sum(abs(v['velocity'][2])*v['duration'] for v in intervals)),
                reverse=any(v['reverse'] for v in intervals))


def applied_arcs(track,commands):
    # 10 Hz applied samples, with a separate LIO motion check. Control
    # transport and sensor latency mean the interval endpoints are approximate.
    mixed=(commands[:,1]>.01)&(abs(commands[:,3])>.03)
    ids=np.flatnonzero(np.diff(np.r_[False,mixed,False])).reshape(-1,2)
    slow=(commands[:,1]==.15)&(commands[:,3]==0.)
    samples=[]
    for i,j in ids:
        rows=commands[i:j]
        if not ((rows[:,1]==.12)&(rows[:,2]==0.)&(rows[:,3]==rows[0,3])).all() or abs(rows[0,3])!=.18:
            raise AssertionError('Unqualified mixed command')
        start=commands[i-1,0]
        end=commands[j-1,0]
        lo=i
        while lo>0 and slow[lo-1]:lo-=1
        hi=j
        while hi<len(commands) and slow[hi]:hi+=1
        xy=np.array([np.interp([start,end],track[:,0],track[:,k]) for k in (1,2)])
        yaw=np.interp([start,end],track[:,0],np.unwrap(track[:,3]))
        samples.append(dict(start_s=start,end_s=end,duration_s=end-start,omega=rows[0,3],
                            slow_samples_before=i-lo,slow_samples_after=hi-j,
                            estimated_displacement_m=float(np.linalg.norm(xy[:,1]-xy[:,0])),
                            estimated_yaw_degrees=float(np.degrees(yaw[1]-yaw[0]))))
    return samples


def analyze(folder,dest=DEST):
    r=read(folder/'exploration.json')
    m=record(folder)
    manifest=read(folder/'launch.json')
    if manifest['hardware_connection'] or r['truth_used_for_planning']:
        raise ValueError('Expected simulated sensor planning')
    if manifest['source_hashes']!=r['source_hashes_at_launch']:
        raise ValueError('Inconsistent manifests')
    archive=(dest if m['camera_route']=='glide' else DEST)/(folder.name+'_sources.zip')
    if not archive.exists() and m['camera_route']=='roof':
        archive=OUT/'route/roof_sources.zip'
    with zipfile.ZipFile(archive) as z:
        if {k:hashlib.sha256(z.read(k)).hexdigest() for k in z.namelist()}!=manifest['source_hashes']:
            raise ValueError('Wrong source archive for '+folder.name)
    with np.load(folder/'exploration_map.npz') as z:
        track=z['trajectory']
    commands=np.asarray(r['applied_command_samples'])
    switch=r['return_home']['started']
    m['corners']=r.get('corner_events',[])
    m['survey_pairs']=[g for g in r['goals'] if g['search'].get('survey_exit') or g['search'].get('survey_followup')]
    if folder.name=='20261229_223610_751424':
        replay=paired_replay(folder,r)
        (DEST/(folder.name+'_pair.json')).write_text(json.dumps(replay,indent=2,default=plain)+'\n')
    if folder.name=='20261229_224535_565732':
        replay=bend_replay(folder,r)
        (DEST/(folder.name+'_bend.json')).write_text(json.dumps(replay,indent=2,default=plain)+'\n')
    m['applied_arcs']=applied_arcs(track,commands)
    plan=r['return_home']['last_plan'] or {}  # Already inside the arrival disk.
    m['return_method']=plan.get('method')
    m['return_plan_reason']=plan.get('reason')
    if m['return_plan_reason']=='unsafe_home' and dest==DEST:
        dump=offset_replay(folder)
        (DEST/(folder.name+'_offset.json')).write_text(json.dumps(dump,indent=2,default=plain)+'\n')
    m['before']=motion(track,commands,switch)
    m['total']=motion(track,commands,commands[-1,0])
    m['return_started']=switch
    m['blocked_routes']=r['blocked_routes']
    m['archive']=str(archive.relative_to(OUT))
    return m,track,commands


def tables(rows,dest=DEST):
    def label(r):
        name=r['run']
        return f"[{name[9:15]}](../../../mapping_output/{name}/exploration.json)"
    lines=['# 运行明细','',
           '下表的原地转向、反向纠偏、弧线、零速均只统计探索阶段。距离单位为米，时间单位为仿真秒。未到家的距离按实际结束时刻截断。','',
           '| 开始时间 | 策略 | 路程 探索 / 全程 | 重走 探索 / 全程 | 反向重走 探索 / 全程 | 原地转向 | 反向纠偏次数 | 弧线次数 / 秒 | 零速总和 / 最长 | 停稳误差 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        a,b=r['before'],r['total']
        error='%.2f cm'%(r['home_error_m']*100) if r['home_success'] else '失败'
        lines.append(f"| {label(r)} | {r['camera_route']} | {r['explore']['length_m']:.2f} / {r['full']['length_m']:.2f} | "
                     f"{a['repeat_m']:.2f} / {b['repeat_m']:.2f} | {a['opposite_m']:.2f} / {b['opposite_m']:.2f} | "
                     f"{a['pivot_s']:.1f} | {len(a['counterturns'])} | {a['mixed_bouts']} / {a['mixed_s']:.1f} | "
                     f"{a['zero_s']:.1f} / {a['longest_zero_s']:.1f} | {error} |")
    lines.extend(['','地面、桌下地面与非地面为同一有限参考集的匹配百分比，分别给出返航前和结束时的数值。速度为开阔区持续 0.50 m/s 指令下的 1 秒 FAST-LIO 位移中位数。空白表示没有合格窗口。','',
                  '| 开始时间 | 返航前 地面 / 桌下 / 非地面 | 结束时 地面 / 桌下 / 非地面 | 速度 m/s | 物理接触事件 / 跌倒 | 轨迹和证据 | 代码 |',
                  '|---|---:|---:|---:|---|---|---|'])
    for r in rows:
        scores=[' / '.join(f"{100*r[phase][k]['fraction']:.2f}" for k in ('floor','under_desks','nonfloor'))
                for phase in ('departure','final')]
        v=r['fast_windows']['median_mps']
        speed=f'{v:.3f}' if v is not None else ''
        physics='无回执' if r['contacts'] is None else f"{len(r['contacts'])} / {int(r['fell'])}"
        lines.append(f"| {label(r)} | {scores[0]} | {scores[1]} | {speed} | {physics} | "
                     f"[地面图](../{r['run']}_floor.png) | [源码快照](../{r['archive']}) |")
    (dest/'results.md').write_text('\n'.join(lines)+'\n')


def draw(items,filename,dest=DEST):
    # Common LIO coordinates and scale. Overlay actual mixed-command samples.
    w,h=725,715
    n=len(items)
    im=Image.new('RGB',(2*w+40,155+h*((n+1)//2)),'#f6f8fb')
    d=ImageDraw.Draw(im)
    def text(x,y,s,size=20,bold=False,color='#15314a'):
        name='Bold' if bold else 'Regular'
        font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+name+'.ttc',size,index=2)
        d.text((x,y),s,font=font,fill=color)
    text(40,15,'Go2    /    实际行走轨迹与转弯',35,True)
    text(41,78,'同一办公室     ·     240 秒探索预算     ·     FAST-LIO 平面位置     ·     每格 1 米',19)
    for x,label,color in [(40,'探索','#17456c'),(200,'低速弧线','#00886d'),(415,'保护返航','#a455be'),(644,'起点','#da7d17'),(770,'开始返航','#dc543d'),(990,'桌面投影范围，仅供离线比较','#d9d8cd')]:
        d.rectangle((x,127,x+18,142),fill=color)
        text(x+28,117,label,19)
    for i,(r,tr,c) in enumerate(items):
        x,y=42+(i%2)*w,160+(i//2)*h
        name={'lanes':'优先沿通道前进','roof':'截图对应的侧扫配置','flow':'通道优先与低速弧线',
              'glide':'沿途主动补扫'}[r['camera_route']]
        name={'20261229_215848_374295':'原侧扫配置（无窗口）',
              '20261229_222055_416565':'首轮低速弧线','20261229_222523_183061':'增加偏置进场',
              '20261229_223114_417855':'加入起点冲突复测',
              '20261229_223510_942360':'全程轨迹记忆（早停）',
              '20261229_223610_751424':'全程轨迹记忆（复跑）',
              '20261229_224535_565732':'两段联选版',
              '20261229_225310_762830':'增加提前转弯检查'}.get(r['run'],name)
        name=r.get('variant',name)+'  ·  '+('返航停稳' if r['home_success'] else '返航失败')
        a=r['before']
        text(x,y,name,22,True)
        text(x+405,y+8,r['run'],16,False,'#586c7a')
        text(x,y+48,'探索重走 %.2f m    原地转向 %.1f s    弧线 %.1f s    零速 %.1f s'%(
             a['repeat_m'],a['pivot_s'],a['mixed_s'],a['zero_s']),18,True)
        def xy(p):
            return (x+55+57*(p[0]+1.6),y+94+57*(8.-p[1]))
        for j in range(-1,9):
            d.line((xy((j,-1.5)),xy((j,8.))),fill='#dbe4eb',width=1)
            d.line((xy((-1.5,j)),xy((8.5,j))),fill='#dbe4eb',width=1)
        with np.load(OUT/(r['reference']+'.npz')) as ref:
            for u,v in ref['floor'][ref['desk']]:
                d.rectangle((xy((.1*u,.1*(v+1))),xy((.1*(u+1),.1*v))),fill='#d9d8cd')
        t=r['return_started']
        for region,col,width in [(tr[tr[:,0]<=t],'#17456c',5),(tr[tr[:,0]>=t],'#a455be',3)]:
            if len(region)>1:
                d.line([xy(p[1:3]) for p in region],fill=col,width=width)
        for q in tr[::35]:
            if q[0]>t:break
            p=xy(q[1:3])
            u=np.array([np.cos(q[3]),-np.sin(q[3])])
            side=np.array([-u[1],u[0]])
            d.polygon([tuple(p+8*u),tuple(p-6*u+5*side),tuple(p-6*u-5*side)],fill='#17456c')
        mixed=(c[:,1]>.01)&(abs(c[:,3])>.03)
        for a0,b0 in zip(tr,tr[1:]):
            if mixed[min(len(c)-1,np.searchsorted(c[:,0],b0[0]))]:
                d.line((xy(a0[1:3]),xy(b0[1:3])),fill='#00886d',width=8)
        for q,col in [(tr[0],'#da7d17'),(tr[np.argmin(abs(tr[:,0]-t))],'#dc543d')]:
            i0,j0=xy(q[1:3])
            d.ellipse((i0-8,j0-8,i0+8,j0+8),fill=col,outline='white',width=2)
        text(x,y+648,'返航前参考匹配率     地面 %.2f%%     桌下 %.2f%%     非地面 %.2f%%'%tuple(
             r['departure'][k]['fraction']*100 for k in ('floor','under_desks','nonfloor')),18)
    im.save(dest/filename)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',nargs='+',type=Path)
    args=parser.parse_args()
    DEST.mkdir(exist_ok=True)
    items=[analyze(folder) for folder in args.runs]
    rows=[p[0] for p in items]
    for name in ('budget_s','reference','safety'):
        if any(m[name]!=rows[0][name] for m in rows):
            raise ValueError('Incompatible '+name)
    (DEST/'trials.json').write_text(json.dumps(rows,indent=2,allow_nan=False,default=plain)+'\n')
    tables(rows)
    draw(items,'all_runs.png')
    featured={'20261229_215848_374295','20261229_220841_608266',
              '20261229_224535_565732','20261229_225310_762830'}
    draw([p for p in items if p[0]['run'] in featured] or items,'comparison.png')
    for r in rows:
        print(r['run'],r['camera_route'],r['before'],r['total']['repeat_m'],r['home_success'])
