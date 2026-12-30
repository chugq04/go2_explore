"""Pinhole camera first-return sensor; never exports world poses or geom labels.

K payload: 16 little-endian float32 values (row-major T_base_optical), followed
by Nx3 little-endian float32 optical endpoints (x right, y down, z forward).
No return, too near/far, or first return on the robot means no endpoint. Range
limits are Euclidean ray distances, not optical-axis depth. MuJoCo's camera
axes are x right, y up, -z forward; optical conversion is diag(1,-1,-1).
"""
import os
import time
import numpy as np
import mujoco as mj
from .packets import send

OPTICAL_FROM_CAMERA=np.diag([1.,-1.,-1.])
CAMERA_GROUPS=np.array([1,1,1,1,1,0],dtype=np.uint8)


def camera_intrinsics(model,camera='realsense'):
    """Read compiled MuJoCo pinhole parameters, including off-centre principal point.

    cam_intrinsic holds physical focal/principal offsets. MuJoCo uses pixel
    centres (W-1)/2 and principal Y up; image v is down. A fovy-only camera is
    supported when an explicit resolution is supplied in its XML.
    """
    cid=model.camera(camera).id
    width,height=map(int,model.cam_resolution[cid])
    if width<=0 or height<=0:raise ValueError('Camera must declare positive image resolution')
    sensor=np.asarray(model.cam_sensorsize[cid],float)
    intrinsic=np.asarray(model.cam_intrinsic[cid],float)
    if np.all(sensor>0) and np.all(intrinsic[:2]>0):
        fx,fy=intrinsic[:2]*[width,height]/sensor
        ox,oy=intrinsic[2:]*[width,height]/sensor
        cx,cy=(width-1)/2-ox,(height-1)/2+oy
    else:
        fy=height/(2*np.tan(np.deg2rad(float(model.cam_fovy[cid]))/2))
        fx=fy;cx,cy=(width-1)/2,(height-1)/2
    K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]],float)
    if not np.isfinite(K).all() or min(fx,fy)<=0:raise ValueError('Invalid compiled pinhole intrinsics')
    return K,(width,height)


def sampled_rays(model,camera='realsense',columns=80,rows=60):
    """Uniform pixel-cell-centre samples across the full calibrated image."""
    if not isinstance(columns,int) or not isinstance(rows,int) or min(columns,rows)<1:
        raise ValueError('Positive integer camera sampling dimensions required')
    if columns*rows>50000:raise ValueError('Camera sampling budget exceeds 50000 rays')
    K,(width,height)=camera_intrinsics(model,camera)
    u=(np.arange(columns)+.5)*width/columns-.5
    v=(np.arange(rows)+.5)*height/rows-.5
    uu,vv=np.meshgrid(u,v)
    rays=np.column_stack(((uu.ravel()-K[0,2])/K[0,0],(vv.ravel()-K[1,2])/K[1,1],np.ones(rows*columns)))
    rays/=np.linalg.norm(rays,axis=1)[:,None]
    return np.ascontiguousarray(rays),K,(width,height)


def base_optical_transform(model,data,camera='realsense',base='base_link'):
    """Rigid local calibration only: world transforms cancel, including roll/pitch.

    Never send cam_xpos or body_xpos to the planner. Use the returned local rig
    transform with a time-aligned independently estimated 6DoF base pose.
    """
    cid=model.camera(camera).id;bid=model.body(base).id
    rb=data.xmat[bid].reshape(3,3);rc=data.cam_xmat[cid].reshape(3,3)
    T=np.eye(4)
    T[:3,:3]=rb.T@rc@OPTICAL_FROM_CAMERA
    T[:3,3]=rb.T@(data.cam_xpos[cid]-data.xpos[bid])
    return T


def encode_frame(transform,endpoints):
    T=np.asarray(transform,dtype='<f4');p=np.asarray(endpoints,dtype='<f4')
    if T.shape!=(4,4) or p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(T).all() or not np.isfinite(p).all():
        raise ValueError('Expected finite 4x4 rig and Nx3 optical points')
    return T.tobytes(order='C')+p.tobytes(order='C')


def decode_frame(payload):
    """Shared wire parser; no metadata length, geom IDs or world coordinates."""
    if len(payload)<64 or (len(payload)-64)%12:raise ValueError('Malformed K camera payload')
    a=np.frombuffer(payload,dtype='<f4')
    T=a[:16].reshape(4,4).copy();p=a[16:].reshape(-1,3).copy()
    if not np.isfinite(a).all() or not np.allclose(T[3],[0,0,0,1]):raise ValueError('Invalid K camera payload')
    return T,p


class CameraSensor:
    def __init__(self,model,data,sock=None,camera='realsense',base='base_link',
                 columns=80,rows=60,hz=5.,min_range=.2,max_range=5.):
        if not np.isfinite([hz,min_range,max_range]).all() or not 0<hz<=50 or not 0<min_range<max_range:
            raise ValueError('Invalid camera rate or range')
        self.model,self.data,self.sock=model,data,sock
        self.camera,self.base=camera,base;self.cid=model.camera(camera).id
        self.rays,self.K,self.resolution=sampled_rays(model,camera,columns,rows)
        self.columns,self.rows=columns,rows
        self.hz=float(hz);self.min_range=float(min_range);self.max_range=float(max_range)
        root=model.body(base).id
        robot_bodies=np.zeros(model.nbody,bool);robot_bodies[root]=True
        for i in range(model.nbody):
            j=i
            while j and j!=root:j=int(model.body_parentid[j])
            if j==root:robot_bodies[i]=True
        self.robot_geoms=robot_bodies[model.geom_bodyid]
        self.next_time=None;self.frames=0;self.rays_cast=0;self.valid_endpoints=0
        self.last_wall_s=0.;self.max_wall_s=0.

    @classmethod
    def from_environment(cls,model,data,sock=None,**overrides):
        values=dict(columns=int(os.environ.get('GO2_CAMERA_COLUMNS','80')),
                    rows=int(os.environ.get('GO2_CAMERA_ROWS','60')),
                    hz=float(os.environ.get('GO2_CAMERA_HZ','5')),
                    min_range=float(os.environ.get('GO2_CAMERA_MIN_RANGE','.2')),
                    max_range=float(os.environ.get('GO2_CAMERA_MAX_RANGE','5')))
        values.update({k:v for k,v in overrides.items() if v is not None})
        return cls(model,data,sock,**values)

    def sample(self):
        """Single-state true mj_ray first hits; robot first hits are NOT retraced."""
        started=time.perf_counter();m,d=self.model,self.data
        rotation=d.cam_xmat[self.cid].reshape(3,3)@OPTICAL_FROM_CAMERA
        world=np.ascontiguousarray(self.rays@rotation.T)
        origin=np.ascontiguousarray(d.cam_xpos[self.cid]);hit=np.empty(1,np.int32)
        points=[]
        for local,direction in zip(self.rays,world):
            distance=mj.mj_ray(m,d,origin,direction,CAMERA_GROUPS,1,-1,hit)
            # The calibrated optical centre lies exactly on its lens front face.
            # MuJoCo can report a ~1e-17 intersection while the ray is leaving
            # that face. Resolve ONLY numerical zero at the camera's own body;
            # keep all groups/body occlusion in the second query. This is not a
            # blind-range origin shift or permission to skip a near robot hit.
            if (0<=distance<=1.e-12 and int(hit[0])>=0
                    and m.geom_bodyid[int(hit[0])]==m.cam_bodyid[self.cid]):
                epsilon=1.e-8
                distance=mj.mj_ray(m,d,origin+epsilon*direction,direction,CAMERA_GROUPS,1,-1,hit)
                if distance>=0:distance+=epsilon
            gid=int(hit[0])
            if distance<self.min_range or distance>self.max_range or gid<0:continue
            if self.robot_geoms[gid]:continue
            points.append(local*distance)
        p=np.asarray(points,dtype='<f4').reshape(-1,3)
        self.frames+=1;self.rays_cast+=len(self.rays);self.valid_endpoints+=len(p)
        self.last_wall_s=time.perf_counter()-started;self.max_wall_s=max(self.max_wall_s,self.last_wall_s)
        return base_optical_transform(m,d,self.camera,self.base),p

    def tick(self):
        """Call after mj_forward at the current simulation time. No catch-up burst."""
        now=float(self.data.time)
        if self.next_time is not None and now+1.e-9<self.next_time:return False
        self.next_time=now+1./self.hz
        T,p=self.sample()
        if self.sock is not None:send(self.sock,b'K',int(round(now*1.e9)),encode_frame(T,p))
        return True

    def report(self):
        return dict(frames=self.frames,rays_cast=self.rays_cast,valid_endpoints=self.valid_endpoints,
                    hz=self.hz,sampling=[self.columns,self.rows],
                    last_wall_ms=self.last_wall_s*1000,max_wall_ms=self.max_wall_s*1000,
                    image_resolution=self.resolution,K=self.K.tolist(),optical_axes='x right, y down, z forward',
                    range_m=[self.min_range,self.max_range])
