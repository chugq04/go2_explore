"""Draw measured and estimated tracks at identical scale. Offline only."""
import json
from pathlib import Path
import sys

from PIL import Image,ImageDraw,ImageFont
import numpy as np
from window_manual import estimate, DEST,OUT
from route_metrics import anchored_path


def samples(track):
    xy=anchored_path(track)[:,1:3]
    s=np.r_[0.,np.linalg.norm(np.diff(xy,axis=0),axis=1).cumsum()]
    ticks=(np.arange(int(s[-1]/.05))+.5)*.05
    def pos(at):
        return np.column_stack([np.interp(at,s,col) for col in xy.T])
    delta=pos(ticks+.20)-pos(ticks-.20)
    return pos(ticks),delta/np.maximum(np.linalg.norm(delta,axis=1,keepdims=True),1.e-8)


def compare(first,second):
    """Longest ordered match with a heading constraint, no spatial alignment."""
    a,u=samples(first)
    b,v=samples(second)
    distance=np.linalg.norm(a[:,None]-b[None,:],axis=-1)
    aligned=(u@v.T)>=np.cos(np.pi/4)
    result={}
    for cm in (35,50,75):
        matched=np.zeros(len(b)+1,dtype=int)
        for mask in (distance<=cm/100.)&aligned:
            # Each point is either skipped, or paired once with a later
            # point in the second sequence. No traversal earns credit twice.
            row=np.maximum(matched[1:],matched[:-1]+mask)
            matched[1:]=np.maximum.accumulate(row)
        result[cm]=dict(length_m=float(matched[-1]*.05),manual_fraction=float(matched[-1]/max(1,len(a))),
                        autonomous_fraction=float(matched[-1]/max(1,len(b))))
    return result


def render(paths):
    info=json.loads((DEST/'trials.json').read_text())
    by_name={r['run']:r for r in info}
    baseline=json.loads((DEST/'manual_estimate.json').read_text())
    traces=[('手动示范   ·   预测日志重建',estimate(),None,baseline['length_m'],baseline['repeat']['opposite_m'])]
    table=['# 手动与自主轨迹的顺序匹配','',
           '两条全程轨迹分别按 5 厘米等距采样，以前后各 20 厘米的位移估计方向，要求夹角不超过 45°。在相同坐标系下计算最长顺序匹配，每个采样点只计一次。按 35、50、75 厘米给出容差敏感性。手动数据来自预测日志，位置存在误差。匹配长度只衡量路线相似程度，不能证明视觉覆盖或穿越安全。','',
           '| 版本 | 全程 m | 匹配长度 m，35 / 50 / 75 cm | 50 cm 占手动长度 | 50 cm 占自主长度 | 返航 |',
           '|---|---:|---:|---:|---:|---|']
    alignments={}
    for item in info:
        root=DEST/'baseline' if item['variant']=='截图运行' else Path(__file__).resolve().parents[1]/'mapping_output'
        p=root/item['run']
        with np.load(p/'exploration_map.npz') as z:
            tr=z['trajectory']
            match=compare(traces[0][1],tr[(tr[:,0]>=4.)&(tr[:,0]<=item['applied_last_sample'][0])])
        alignments[item['run']]=match
        values=' / '.join('%.2f'%m['length_m'] for m in match.values())
        table.append(f"| {item['variant']} | {item['full']['length_m']:.2f} | {values} | {match[50]['manual_fraction']:.1%} | {match[50]['autonomous_fraction']:.1%} | {'停稳' if item['home_success'] else '失败'} |")
    (DEST/'ordered_match.json').write_text(json.dumps(alignments,indent=2)+'\n')
    (DEST/'ordered_match.md').write_text('\n'.join(table)+'\n')
    for p in [DEST/'baseline'/info[0]['run'],*paths]:
        r=by_name[p.name]
        with np.load(p/'exploration_map.npz') as z:
            tr=z['trajectory']
        label=r['variant']+'   ·   '+('保护返航停稳' if r['home_success'] else '返航失败')
        traces.append((label,tr,r['return_started'],r['full']['length_m'],r['total']['opposite_m']))
    with np.load(OUT/(info[0]['reference']+'.npz')) as z:
        roof=z['floor'][z['desk']]
    draw(traces,roof,'manual_comparison.png')
    if len(paths)>=2:
        draw(traces[:2]+traces[-2:],roof,'manual_latest.png')


def draw(traces,roof,filename):
    w,h=706,678
    img=Image.new('RGB',(w*2+68,177+h*((len(traces)+1)//2)),'#f3f6f7')
    d=ImageDraw.Draw(img)
    def text(x,y,msg,size=20,strong=False,fill='#143349'):
        style='Bold' if strong else 'Regular'
        font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+style+'.ttc',size,index=2)
        d.text((x,y),msg,font=font,fill=fill)
    text(44,19,'Go2   /   手动示范与自主探索',36,True)
    text(46,82,'同一比例，每格 1 米     ·     轨迹按 FAST-LIO 坐标显示     ·     35 厘米内的反向重走含返航',20)
    for x,label,color in [(46,'手动估计','#b65e0a'),(241,'自主探索','#145479'),(432,'保护返航','#9e459d'),(628,'起点','#009275'),(785,'结束','#d84b3d'),(948,'桌面投影，仅供离线对照','#d5d4c8')]:
        d.rectangle((x,136,x+18,152),fill=color)
        text(x+28,125,label,20)
    for i,(title,q,stop,length,opposite) in enumerate(traces):
        x,y=40+i%2*w,174+i//2*h
        d.rounded_rectangle((x,y,x+688,y+h-20),radius=14,fill='white')
        text(x+26,y+16,title,23,True)
        text(x+26,y+60,'路程 %.2f 米      反向重走 %.2f 米'%(length,opposite),19)
        def xy(p):
            return np.array((x+42+58*(p[0]+1.9),y+97+58*(8.-p[1])))
        for j in range(-1,9):
            d.line([tuple(xy(p)) for p in ((-1.5,j),(8.8,j))],fill='#e0e7eb')
            d.line([tuple(xy(p)) for p in ((j,-1.2),(j,8.))],fill='#e0e7eb')
        for a,b in roof:
            d.rectangle([tuple(xy(p)) for p in ((a*.1,b*.1+.1),(a*.1+.1,b*.1))],fill='#d5d4c8')
        segments=[(q,'#b65e0a')] if stop is None else [(q[q[:,0]<=stop],'#145479'),(q[q[:,0]>=stop],'#9e459d')]
        for part,c in segments:
            if len(part)<2:continue
            pts=[tuple(xy(p[1:3])) for p in part]
            d.line(pts,fill=c,width=5)
            last=part[0]
            for pose in part[1:]:
                if np.linalg.norm(pose[1:3]-last[1:3])<1.25:continue
                v=xy(pose[1:3]);u=np.array([np.cos(pose[3]),-np.sin(pose[3])])
                side=np.array([-u[1],u[0]])
                d.polygon([tuple(v+10*u),tuple(v-8*u+7*side),tuple(v-8*u-7*side)],fill=c)
                last=pose
        for p,radius,c in [(q[0],11,'#009275'),(q[-1],6,'#d84b3d')]:
            a,b=xy(p[1:3])
            d.ellipse((a-radius,b-radius,a+radius,b+radius),fill=c,outline='white',width=2)
    img.save(DEST/filename)


if __name__=='__main__':
    render([Path(p) for p in sys.argv[1:]])
