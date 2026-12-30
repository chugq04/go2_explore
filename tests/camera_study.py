"""Join offline D435i audit with paired run metrics and draw phase-specific maps.

Run tests/camera_reference.py on these same folders first. No input is modified.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from compare_camera_routes import measure

OUT=Path(__file__).resolve().parent/'camera_audit_results'


def read(path):
    return json.loads(path.read_text())


def get_audit(folder, departure=False):
    name=folder.name+('_departure' if departure else '')
    data=read(OUT/(name+'.json'))
    if data['evidence_sha256']!=hashlib.sha256((folder/data['evidence']).read_bytes()).hexdigest():
        raise ValueError('Rerun camera_reference.py for '+folder.name)
    return data


def draw(folder, run, departure, final):
    if not departure['height_separated'] or not final['height_separated']:
        raise ValueError('Drawing requires height-separated observations')
    if departure['reference_sha256']!=final['reference_sha256']:
        raise ValueError('Different references for the two phases')
    with np.load(OUT/(final['reference_sha256']+'.npz')) as ref:
        floor=ref['floor']
        desk=ref['desk']
    with np.load(folder/'exploration_map.npz') as archive:
        track=archive['trajectory']
    t=run['return_home']['started']
    lo=floor.min(axis=0)
    hi=floor.max(axis=0)
    size=6
    im=Image.new('RGB',(1430,900),'#f6f8fa')
    d=ImageDraw.Draw(im)
    def label(pos,string,height=20,bold=False,color='#193047'):
        path='/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if bold else 'Regular')+'.ttc'
        d.text(pos,string,fill=color,font=ImageFont.truetype(path,height,index=2))
    label((42,18),'Go2  /  相机可见地面与剩余盲区',34,True)
    label((43,79),'离线独立参考集    ·    10 cm 地面格    ·    同格至少 3 帧相机首交点    ·    '+folder.name,18)
    colors=['#76c4b4','#e66755','#143451','#754eb8','#686565']
    for x,color,txt in zip((46,233,440,666,891),colors,
            ('已确认地面','缺少相机证据','探索轨迹','返航轨迹','桌面投影范围（仅用于离线分区）')):
        d.rectangle((x,136,x+18,151),fill=color)
        label((x+27,127),txt,19)
    for i,item in enumerate([departure,final]):
        x0=50+700*i
        y0=232
        scores=item['height_separated']
        title='返航开始前' if not i else '含返程观测'
        label((x0,175),title+'     地面 %.2f%%     桌下 %.2f%%'%(
            100*scores['floor']['fraction'],100*scores['under_desks']['fraction']),23,True)
        with np.load(folder/item['evidence'],allow_pickle=False) as cam:
            ok=set(map(tuple,cam['cells'][cam['floor_counts']>=3,:2]))
        for a,b in floor:
            x,y=x0+size*(a-lo[0]),y0+size*(hi[1]-b)
            d.rectangle((x,y,x+size-2,y+size-2),fill=colors[0 if (a,b) in ok else 1])
        def xy(p):
            return (x0+size*(10*p[0]-lo[0]),y0+size*(hi[1]+1-10*p[1]))
        # Thin outline only. Individual missing cells stay visible.
        for side in (False,True):
            cells=floor[desk & ((floor[:,1]>np.median(floor[:,1]))==side)]
            if not len(cells):continue
            left,bottom=xy(cells.min(axis=0)/10)
            right,top=xy((cells.max(axis=0)+1)/10)
            d.rectangle((left,top,right,bottom),outline=colors[4],width=2)
        for j,part in enumerate((track[track[:,0]<=t],track[track[:,0]>=t])):
            if j>i or len(part)<2:continue
            path=[xy(p) for p in part[:,1:3]]
            d.line(path,fill='white',width=6)
            d.line(path,fill=colors[2+j],width=3)
        x,y=xy(track[0,1:3])
        d.ellipse((x-7,y-7,x+7,y+7),outline=colors[2],fill='white',width=4)
        label((x0,784),'未确认地面 %d 格      最大连通缺口 %d 格'%(
            scores['floor']['missing'],scores['floor']['largest_cells']),19,True)
    label((46,843),'白底为参考集之外的区域。圆点表示起点。返程新增的观测不计入出发前的完成判定。',18)
    im.save(OUT/(folder.name+'_floor.png'))


def fast_windows(folder, commands):
    """One-second LIO displacement within uninterrupted 0.50 m/s command runs."""
    with np.load(folder/'exploration_map.npz') as data:
        track=data['trajectory']
    forward=np.isclose(commands[:,1],.50,atol=1e-6)
    changes=np.flatnonzero(np.diff(np.r_[False,forward,False].astype(int)))
    velocities=[]
    for begin,end in changes.reshape(-1,2):
        t0=commands[begin,0]+.4
        t1=commands[min(end,len(commands)-1),0]
        while t0+1.<=t1 and t0+1.<=track[-1,0]:
            delta=[np.diff(np.interp([t0,t0+1.],track[:,0],track[:,axis]))[0] for axis in (1,2)]
            velocities.append(float(np.linalg.norm(delta)))
            t0+=1.
    return dict(windows=len(velocities),median_mps=float(np.median(velocities)) if velocities else None,
                measured_mps=velocities)


def analyze(folder):
    r=read(folder/'exploration.json')
    audit=get_audit(folder)
    metrics=measure(folder)
    c=np.asarray(r['applied_command_samples'])
    h=r['return_home']
    metrics.update(budget_s=min(r['config']['max_duration_s'],r['config'].get('exploration_time_limit_s',float('inf'))),
                   state=r['run_state'], trigger=h['trigger'], reference=audit['reference_sha256'],
                   recorded_distance_m=r['distance_estimated_m'], tick=r['performance'].get('tick_s'),
                   max_forward_command=float(c[:,1].max()), handoffs=r['handoffs'],
                   fast_windows=fast_windows(folder,c),
                   zero_reverse=bool((c[:,1]>=-1.e-8).all()),
                   final=audit['height_separated'] or audit['diagnostic_band_proxy'],
                   legacy_proxy_only=not bool(audit['height_separated']))
    if (folder/'camera_at_return.npz').is_file():
        departure=get_audit(folder,True)
        metrics['departure']=departure['height_separated']
        if r['camera_at_return'].get('masks'):
            metrics['missing_target_audit']={}
            with np.load(OUT/(audit['reference_sha256']+'.npz')) as ref:
                reference=dict(floor=set(map(tuple,ref['floor'])),nonfloor=set(map(tuple,ref['surface'])))
            for filename,summary in ((r['camera_at_return']['masks'],r['camera_at_return']['coverage']),
                                     ('camera_targets.npz',r['latest_camera_targets'])):
                with np.load(folder/filename,allow_pickle=False) as data:
                    missing=data['targets']&~data['confirmed']
                    if (int(missing[:,:,0].sum())!=summary['floor']['missing']
                            or int(missing[:,:,1:].sum())!=summary['nonfloor']['missing']):
                        raise ValueError('Inconsistent camera target masks for '+folder.name)
                    groups=metrics['missing_target_audit'][filename]={}
                    for name,mask in (('floor',missing[:,:,0]),('nonfloor',missing[:,:,1:])):
                        ids=np.argwhere(mask)
                        ids[:,:2]+=data['origin_xy_cells']
                        overlap=len(set(map(tuple,ids)) & reference[name])
                        groups[name]=dict(missing=len(ids),also_in_reference=overlap,
                                          absent_from_finite_reference=len(ids)-overlap)
        metrics['component_goals']=[g for g in r['goals'] if g.get('search',{}).get('component_inspection')]
        draw(folder,r,departure,audit)
    return metrics


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',nargs='+',type=Path)
    metrics=[analyze(f) for f in p.parse_args().runs]
    if len({m['reference'] for m in metrics})!=1:
        raise ValueError('Different initial registrations, do not pool results')
    (OUT/'study.json').write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')
    for m in metrics:
        print(m['run'],m['state'],m['trigger'],round(m['home_error_m'],3),m['full'])
