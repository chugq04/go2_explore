"""Offline FAST-LIO trajectory and first-hit audit. No scene geometry."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def draw(folder,out):
    r=json.loads((folder/'exploration.json').read_text())
    return_t=r['camera_at_return']['time_s']
    lo,hi,bottom,top=r['boundary_inference']['bounds']
    track=np.load(folder/'exploration_map.npz')['trajectory']
    data=np.load(folder/'targets_at_return.npz')
    targets=data['targets'][:,:,0]
    confirmed=targets & data['confirmed'][:,:,0]
    gap=targets & ~confirmed
    res=float(data['resolution_m'])
    origin=data['origin_xy_cells']*res
    image=Image.new('RGB',(1960,1220),'#f6f8fa')
    brush=ImageDraw.Draw(image)
    ink='#142f44'
    blue='#114da1'
    teal='#9bdbcf'
    tangerine='#ee7e3c'
    gray='#546876'
    def label(x,y,text,size=30,color=ink,bold=False):
        font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+
                               ('Bold' if bold else 'Regular')+'.ttc',size)
        brush.text((x,y),text,font=font,fill=color)
    label(68,34,'Go2   /   相机地面观测与行走轨迹',48,bold=True)
    label(70,112,f'MuJoCo     ·     FAST-LIO2     ·     {folder.name}     ·     {r["run_state"]}',27,gray)
    scale=min(1120/(hi-lo),940/(top-bottom))
    def pix(x,y):
        return round(70+(x-lo)*scale),round(1135-(y-bottom)*scale)
    brush.rectangle([pix(lo,top),pix(hi,bottom)],fill='#e6ebef')
    for mask,color in ((confirmed,teal),(gap,tangerine)):
        for x,y in np.argwhere(mask)*res+origin:
            if x+res>=lo and x<=hi and y+res>=bottom and y<=top:
                brush.rectangle([pix(max(x,lo),min(y+res,top)),pix(min(x+res,hi),max(y,bottom))],fill=color)
    brush.rectangle([pix(lo,top),pix(hi,bottom)],outline='#6c8191',width=3)
    pts=[pix(x,y) for t,x,y,_ in track]
    brush.line(pts,fill='white',width=14,joint='curve')
    brush.line(pts,fill=blue,width=8,joint='curve')
    home=[pix(x,y) for t,x,y,_ in track if t>=return_t]
    if len(home)>1:
        brush.line(home,fill='#7b2a94',width=8)
    # Prefer labels clear of other timestamps and of the trajectory.
    labels=[]
    line=np.asarray(pts)
    for i in range(20,int(return_t),20):
        j=int(np.searchsorted(track[:,0],i))
        if j>=len(pts):continue
        x,y=pts[j]
        brush.ellipse((x-7,y-7,x+7,y+7),fill='white',outline=blue,width=3)
        for dx,dy in ((12,-40),(12,9),(-55,-40),(-55,9),(-17,18),(-17,-50)):
            a,b=x+dx,y+dy
            if min(a-70,b-180,1150-a,1100-b)<0:continue
            if any(abs(a-u)<50 and abs(b-v)<32 for u,v in labels):continue
            if ((abs(line[:,0]-a-19)<26)&(abs(line[:,1]-b-17)<19)).any():continue
            labels.append((a,b))
            brush.rounded_rectangle((a-3,b+1,a+43,b+35),radius=5,fill='#f6f8fa')
            label(a,b,str(i),22,blue,bold=True)
            break
    x,y=pts[0]
    brush.ellipse((x-13,y-13,x+13,y+13),fill=ink,outline='white',width=4)
    label(1250,193,'返航前的地面格',36,bold=True)
    for i,(c,text) in enumerate(((teal,'已确认  '+str(int(confirmed.sum()))+' 格'),
            (tangerine,'未确认  '+str(int(gap.sum()))+' 格'),('#e6ebef','未纳入在线地面目标'),
            (blue,'探索轨迹  /  每 20 秒标时'),('#7b2a94','返航轨迹'),(ink,'初始位置'))):
        y=290+73*i
        brush.rectangle([1250,y+5,1285,y+40],fill=c)
        label(1310,y,text,30)
    brush.line([(1250,764),(1865,764)],fill='#c3ced6',width=2)
    label(1250,806,'证据要求',32,bold=True)
    label(1250,875,'10 cm 地面格内至少 3 帧相机首交点',28,gray)
    label(1250,931,'激光雷达仅提供定位与几何约束',28,gray)
    label(1250,987,'在线目标随观测增加，不代表全部表面',28,gray)
    label(1250,1056,'返航触发  /  '+r['camera_at_return']['trigger'],25,gray)
    image.resize((1470,915),Image.Resampling.LANCZOS if hasattr(Image,'Resampling') else Image.LANCZOS).save(out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    draw(a.folder,a.output)
