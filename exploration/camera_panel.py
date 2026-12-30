"""Read-only local ROS camera evidence dashboard; these are depth rays, NOT RGB.

Launch in the clean ROS Humble environment:
    python3 -m exploration.camera_panel
No simulator imports, publishers, services, parameters or motion commands.
Closing this independent window terminates only this subscriber process.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

BG='#09111f';CARD='#121e30';TEXT='#e5edf7';MUTED='#8fa6c2';CYAN='#46d7ed';GREEN='#61dfb5';GOLD='#ffcf73'


def font(size):
    for p in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf'):
        if Path(p).is_file():return ImageFont.truetype(p,size)
    return ImageFont.load_default()


def array(value,columns):
    a=np.asarray(value,dtype=float)
    if a.size==0:return np.empty((0,columns))
    if a.ndim!=2 or a.shape[1]!=columns:raise ValueError('Expected Nx%d array'%columns)
    return a[np.isfinite(a).all(axis=1)]


def parse_message(text):
    a=json.loads(text) if isinstance(text,str) else dict(text)
    K=np.asarray(a.get('K',[]),float)
    res=a.get('resolution',[640,480])
    if K.shape!=(3,3) or not np.isfinite(K).all() or K[0,0]<=0 or K[1,1]<=0:raise ValueError('Invalid camera K')
    if len(res)!=2 or any(not 1<=int(v)<=4096 for v in res):raise ValueError('Invalid image resolution')
    raw=np.asarray(a.get('points',[]),float).reshape(-1,3)
    valid=np.isfinite(raw).all(axis=1)&(raw[:,2]>0)
    labels=np.asarray(a.get('confirmed',np.zeros(len(raw),bool)),bool)
    if labels.shape!=(len(raw),):raise ValueError('Confirmation labels must match rays')
    a['points']=raw[valid];a['confirmed']=labels[valid];a['K']=K;a['resolution']=tuple(map(int,res))
    for key,n in (('trajectory',2),('surfaces',2),('missing_floor',2),('world_points',3)):
        a[key]=array(a.get(key,[]),n)
    for key,n in (('pose',3),('home',2)):
        v=np.asarray(a.get(key,[0.]*n),float)
        if v.shape!=(n,) or not np.isfinite(v).all():raise ValueError('Invalid '+key)
        a[key]=v
    for key in ('stamp','speed','distance_home'):
        v=float(a.get(key,0.))
        if not math.isfinite(v):raise ValueError('Invalid '+key)
        a[key]=v
    a['confirmed_cells']=max(0,int(a.get('confirmed_cells',0)))
    return a


def depth_raster(a):
    """Project optical x-right/y-down/z-forward; keep nearest sample per pixel.

    Unmeasured image pixels stay dark. Display splats are only visualization,
    never additional evidence. Euclidean range provides the false-colour depth.
    """
    w,h=a['resolution'];p=a['points'];K=a['K']
    z=np.full(w*h,np.inf);label=np.zeros(w*h,bool)
    if len(p):
        u=np.rint(K[0,0]*p[:,0]/p[:,2]+K[0,2]).astype(int)
        v=np.rint(K[1,1]*p[:,1]/p[:,2]+K[1,2]).astype(int)
        inside=(u>=0)&(u<w)&(v>=0)&(v<h)
        ids=np.flatnonzero(inside);r=np.linalg.norm(p,axis=1)
        # Farthest first: last assignment is the first/nearest visible sample.
        ids=ids[np.argsort(r[ids],kind='stable')[::-1]]
        for i in ids:
            pixel=v[i]*w+u[i];z[pixel]=r[i];label[pixel]=a['confirmed'][i]
    valid=np.isfinite(z);rgb=np.zeros((w*h,3),np.uint8);rgb[:]=[9,17,29]
    t=np.clip((z[valid]-.2)/4.8,0,1)
    rgb[valid]=np.column_stack((55+185*(1-t),100+115*np.sin(np.pi*t),225-115*(1-t))).astype(np.uint8)
    # Tiny green marker encodes confirmed evidence, not invented RGB texture.
    rgb[valid & label]=(rgb[valid & label].astype(float)*.65+np.array([65,235,175])*.35).astype(np.uint8)
    return Image.fromarray(rgb.reshape(h,w,3)),int(valid.sum())


def render_dashboard(a=None,width=1140,height=730,age=None,error=None):
    im=Image.new('RGB',(width,height),BG);d=ImageDraw.Draw(im)
    d.text((26,18),'CAMERA  /  EXPLORATION OBSERVATORY',font=font(24),fill=TEXT)
    d.text((27,52),'Read-only live evidence  |  first-hit depth rays  |  NOT RGB',font=font(13),fill=MUTED)
    status='WAITING FOR /exploration/camera_view' if a is None else ('STALE' if age is not None and age>3 else 'LIVE')
    d.text((width-348,29),status,font=font(13),fill=GOLD if status!='LIVE' else GREEN)
    left=(20,88,width//2-8,height-158);right=(width//2+8,88,width-20,height-158)
    for box in (left,right):d.rounded_rectangle(box,radius=16,fill=CARD)
    d.text((left[0]+16,left[1]+13),'CAMERA DEPTH / calibrated optical projection',font=font(14),fill=TEXT)
    d.text((right[0]+16,right[1]+13),'OBSERVED SURFACES / trajectory & home',font=font(14),fill=TEXT)
    if a is not None:
        dep,n=depth_raster(a);w,h=a['resolution']
        rect=(left[0]+14,left[1]+45,left[2]-14,left[3]-46)
        scale=min((rect[2]-rect[0])/w,(rect[3]-rect[1])/h)
        size=(int(w*scale),int(h*scale));x=rect[0]+(rect[2]-rect[0]-size[0])//2;y=rect[1]+(rect[3]-rect[1]-size[1])//2
        # At low ray density enlarge each sample visually, without filling holes
        # in recorded evidence or claiming any missing pixels were observed.
        display=dep.filter(ImageFilter.MaxFilter(5)).resize(size,Image.NEAREST)
        im.paste(display,(x,y));d=ImageDraw.Draw(im)
        cx=x+float(a['K'][0,2])*scale;cy=y+float(a['K'][1,2])*scale
        d.line((cx-7,cy,cx+7,cy),fill=TEXT);d.line((cx,cy-7,cx,cy+7),fill=TEXT)
        d.text((left[0]+16,left[3]-34),'%.1f s  |  %d first-hit points  |  + = principal point'%(a['stamp'],len(a['points'])),font=font(12),fill=MUTED)
        plot=(right[0]+20,right[1]+49,right[2]-20,right[3]-48)
        sets=[a['trajectory'],a['surfaces'],a['world_points'][:,:2],a['pose'][None,:2],a['home'][None,:]]
        boundary=a.get('boundary') or {};bounds=boundary.get('bounds')
        walls=None
        if bounds is not None and np.shape(bounds)==(4,) and np.isfinite(bounds).all():
            l,r,b,t=bounds
            if l<r and b<t:
                walls=np.array([[l,b],[r,b],[r,t],[l,t],[l,b]])
                sets.append(walls)
        pts=np.concatenate([v for v in sets if len(v)])
        lo=pts.min(0)-.6;hi=pts.max(0)+.6;extent=max(float((hi-lo).max()),2.);centre=(lo+hi)/2
        span=min(plot[2]-plot[0],plot[3]-plot[1]);sc=span/extent
        def xy(p):return ((plot[0]+plot[2])/2+(p[0]-centre[0])*sc,(plot[1]+plot[3])/2-(p[1]-centre[1])*sc)
        for gx in np.arange(math.floor(centre[0]-extent/2),centre[0]+extent/2+1):
            xx=xy((gx,0))[0]
            if not plot[0]<=xx<=plot[2]:continue
            d.line((xx,plot[1],xx,plot[3]),fill='#223147')
        for gy in np.arange(math.floor(centre[1]-extent/2),centre[1]+extent/2+1):
            yy=xy((0,gy))[1]
            if not plot[1]<=yy<=plot[3]:continue
            d.line((plot[0],yy,plot[2],yy),fill='#223147')
        if walls is not None:
            trusted=boundary.get('trusted',False);color=GREEN if trusted else GOLD
            d.line([xy(p) for p in walls],fill=color,width=2)
            label=('CONFIRMED' if trusted else 'CANDIDATE')+'   %.2f x %.2f m'%(r-l,t-b)
        else:label='WALLS: insufficient evidence';color=MUTED
        d.text((right[0]+16,right[1]+32),label,font=font(11),fill=color)
        for p in a['surfaces'][::max(1,len(a['surfaces'])//7000)]:
            px,py=xy(p);d.ellipse((px-1,py-1,px+1,py+1),fill=GREEN)
        for p in a['missing_floor']:
            px,py=xy(p)
            if plot[0]<=px<=plot[2] and plot[1]<=py<=plot[3]:
                d.rectangle((px-1,py-1,px+1,py+1),fill='#fb7185')
        for p in a['world_points'][::max(1,len(a['world_points'])//2200)]:
            px,py=xy(p);d.point((px,py),fill='#438aa6')
        if len(a['trajectory'])>1:d.line([xy(p) for p in a['trajectory']],fill=GOLD,width=2)
        xw,yw,yaw=a['pose'];o=xy((xw,yw))
        # Top-view approximate angular envelope. It is NOT permission/coverage:
        # measured endpoints retain the actual occlusion in the depth panel.
        angles=[math.atan2(-a['K'][0,2],a['K'][0,0]),math.atan2(w-1-a['K'][0,2],a['K'][0,0])]
        ends=[xy((xw+1.3*math.cos(yaw-v),yw+1.3*math.sin(yaw-v))) for v in angles]
        d.line([ends[0],o,ends[1]],fill=CYAN,width=2)
        d.ellipse((o[0]-5,o[1]-5,o[0]+5,o[1]+5),fill=CYAN)
        end=xy((xw+.3*math.cos(yaw),yw+.3*math.sin(yaw)));d.line((o,end),fill=TEXT,width=3)
        hx,hy=xy(a['home']);d.rectangle((hx-5,hy-5,hx+5,hy+5),outline=GOLD,width=2);d.rounded_rectangle((hx+5,hy-30,hx+48,hy-13),radius=3,fill=CARD)
        d.text((hx+8,hy-29),'HOME',font=font(10),fill=GOLD)
        d.text((right[0]+16,right[3]-34),('Red: %d floor gaps   Green: surfaces   Gold: path   Cyan: frustum'%len(a['missing_floor'])
                if len(a['missing_floor']) else 'Green: confirmed  Gold: path  Cyan: approximate frustum'),font=font(11),fill=MUTED)
    else:
        for box in (left,right):d.text((box[0]+24,box[1]+95),'Awaiting timestamped camera observations...',font=font(14),fill=MUTED)
    bottom=height-137
    mission='--'
    if a is not None:
        phase=str(a.get('phase','unknown'));reason=(phase+' '+str(a.get('reason',''))).lower()
        if 'return' in phase.lower() or 'home' in phase.lower():
            detail='arrived' if any(k in reason for k in ('arrived','returned','complete')) else 'planning' if any(k in reason for k in ('planning','pending','search','replan')) else 'following' if abs(a['speed'])>.001 or 'follow' in reason else 'hold'
            if 'failed' in reason:detail='FAILED'
            elif 'succeeded' in reason:detail='arrived'
            elif 'settling' in reason:detail='settling'
            mission='Return Home / '+detail
        else:mission=phase[:24]
    cards=[('CMD SPEED','--' if a is None else '%.2f m/s'%a['speed']),('HOME DISTANCE','--' if a is None else '%.2f m'%a['distance_home']),('CONFIRMED CELLS','--' if a is None else '{:,}'.format(a['confirmed_cells'])),('MISSION',mission)]
    cw=(width-55)/4
    for i,(label,value) in enumerate(cards):
        x=20+i*(cw+5);d.rounded_rectangle((x,bottom,x+cw,bottom+83),radius=12,fill=CARD)
        d.text((x+13,bottom+11),label,font=font(11),fill=MUTED);d.text((x+13,bottom+34),value,font=font(22 if i<3 else 16),fill=TEXT)
    text=error or ('Waiting for read-only ROS subscriber' if a is None else str(a.get('reason','')))
    d.text((24,height-36),text[:145],font=font(12),fill=GOLD if error else MUTED)
    return im


class CameraPanel:
    def __init__(self,root,node=None):
        from PIL import ImageTk
        self.root=root;self.node=node;self.ImageTk=ImageTk;self.latest=None;self.received=None;self.error=None;self.closed=False
        self._render_key=None;self._message_serial=0
        root.title('Go2 Camera Evidence — read-only depth / coverage');root.configure(bg=BG)
        import tkinter as tk
        self.label=tk.Label(root,bg=BG,borderwidth=0);self.label.pack(fill='both',expand=True)
        root.geometry('1140x730');root.minsize(920,610);root.protocol('WM_DELETE_WINDOW',self.close)
        self.refresh()
    def receive(self,msg):
        try:
            self.latest=parse_message(msg.data);self.received=time.monotonic();self.error=None
            self._message_serial+=1
        except (ValueError,TypeError,KeyError,OverflowError) as exc:self.error='Rejected malformed observation: '+str(exc)
    def refresh(self):
        if self.closed:return
        if self.node is not None:
            import rclpy
            if not rclpy.ok():self.close();return
            try:rclpy.spin_once(self.node,timeout_sec=0.)
            except Exception as exc:self.error='ROS subscription: '+str(exc)
        age=None if self.received is None else time.monotonic()-self.received
        w=max(920,self.root.winfo_width());h=max(610,self.root.winfo_height())
        render_key=(self._message_serial,w,h,age is not None and age>3,self.error)
        # Poll ROS quickly but redraw only a new frame, resize, error or stale
        # transition. An idle panel must not steal CPU from physics/planning.
        if render_key!=self._render_key:
            self.photo=self.ImageTk.PhotoImage(render_dashboard(self.latest,w,h,age,self.error))
            self.label.configure(image=self.photo);self._render_key=render_key
        self.root.after(100,self.refresh)
    def close(self):
        self.closed=True;self.root.destroy()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.parse_args()
    import tkinter as tk
    import rclpy
    from rclpy.qos import QoSProfile,ReliabilityPolicy,HistoryPolicy
    from std_msgs.msg import String
    rclpy.init();node=rclpy.create_node('go2_camera_evidence_panel',enable_rosout=False,start_parameter_services=False)
    root=tk.Tk();panel=CameraPanel(root,node)
    qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT,history=HistoryPolicy.KEEP_LAST)
    subscription=node.create_subscription(String,'/exploration/camera_view',panel.receive,qos)
    try:root.mainloop()
    except KeyboardInterrupt:pass
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__=='__main__':main()
