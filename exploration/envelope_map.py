"""Shape-aware VoxelMap checks using the measured, uncertainty-expanded Go2 envelope.

This optional checker never changes map evidence. It replaces only the old full
rectangular prism with a union of validated multilayer boxes. Occupied and unknown
checks remain strict; ground support remains independent. The lowest 6cm is
handled by the flat-ground/contact model, matching the original VoxelMap policy.
It is not a terrain/foothold guarantee or permission to relax any unknown voxel.
"""
import math
from collections import OrderedDict
import numpy as np
from .voxel import VoxelMap,CheckResult
from .body_envelope import BodyEnvelope
from .box_union import contains_box


class EnvelopeVoxelMap(VoxelMap):
    def __init__(self,*args,profile='general_slow',**kwargs):
        super().__init__(*args,**kwargs)
        if profile in ('general_cruise','general_fast'):
            from .cruise import CruiseEnvelope
            self.envelope=CruiseEnvelope(profile)
        else:self.envelope=BodyEnvelope(profile)
        b=np.array(self.envelope.summary()['bounds_m'])
        self.half_extents=np.max(abs(b[:,:2]),axis=0)
        self.robot_height=np.array([.06,b[1,2]])
        self.radius=float(np.linalg.norm(self.half_extents))
        self.profile=profile

    def envelope_cells(self,x,y,yaw,ground_z=0.):
        """Exact SAT cells, cached only at IDENTICAL poses/lattice/box geometry.

        No angle/position rounding, voxel-phase approximation, occupancy caching or
        margin changes. Returned arrays are copies so callers cannot corrupt the
        geometry cache. Full box bytes guard even in-place primitive mutations.
        """
        boxes=self.envelope.primitives
        signature=(boxes.shape,boxes.dtype.str,boxes.tobytes())
        if getattr(self,'_geometry_signature',None)!=signature:
            self._geometry_signature=signature
            lo=boxes[:,0];hi=boxes[:,1]
            self._geometry_mid=(lo+hi)/2;self._geometry_half=(hi-lo)/2
            self._cell_cache=OrderedDict()
            self._overlap_cache=OrderedDict()
        if not hasattr(self,'_cell_cache'):self._cell_cache=OrderedDict()
        key=(float(x),float(y),float(yaw),float(ground_z),float(self.resolution),
             tuple(self.origin),tuple(self.shape))
        cache=self._cell_cache
        previous=cache.get(key)
        if previous is not None:
            cache.move_to_end(key)
            return previous.copy()
        mid=self._geometry_mid;half=self._geometry_half
        c,s=math.cos(yaw),math.sin(yaw);r=self.resolution/2
        wm=np.column_stack((x+c*mid[:,0]-s*mid[:,1],y+s*mid[:,0]+c*mid[:,1],ground_z+mid[:,2]))
        ext=np.column_stack((abs(c)*half[:,0]+abs(s)*half[:,1],abs(s)*half[:,0]+abs(c)*half[:,1],half[:,2]))
        lower=np.floor((np.min(wm-ext,axis=0)-self.origin)/self.resolution-1e-9).astype(int)
        upper=np.floor((np.max(wm+ext,axis=0)-self.origin)/self.resolution+1e-9).astype(int)
        if (lower<0).any() or (upper>=self.shape).any():raise ValueError('envelope_outside_map')
        xy=np.stack(np.meshgrid(np.arange(lower[0],upper[0]+1),np.arange(lower[1],upper[1]+1),indexing='ij'),-1).reshape(-1,2)
        p=self.grid_to_world(xy)-[x,y]
        lx=c*p[:,0]+s*p[:,1];ly=-s*p[:,0]+c*p[:,1]
        projection=r*(abs(c)+abs(s));result=[]
        # XY SAT does not depend on height. Compute it once for all original
        # primitives, then combine the SAME boolean predicates with each Z slab.
        matches=((abs(lx[:,None]-mid[:,0])<=half[:,0]+projection+1e-9)
                &(abs(ly[:,None]-mid[:,1])<=half[:,1]+projection+1e-9)
                &(abs(p[:,None,0]-(wm[:,0]-x))<=ext[:,0]+r+1e-9)
                &(abs(p[:,None,1]-(wm[:,1]-y))<=ext[:,1]+r+1e-9))
        for k in range(lower[2],upper[2]+1):
            z=self.origin[2]+(k+.5)*self.resolution
            if z+r<=ground_z+.06+1e-9:continue
            ids=np.flatnonzero(abs(z-wm[:,2])<=half[:,2]+r+1e-9)
            if not len(ids):continue
            cells=xy[matches[:,ids].any(axis=1)]
            if len(cells):result.append(np.column_stack((cells,np.full(len(cells),k))))
        answer=np.concatenate(result) if result else np.empty((0,3),int)
        cache[key]=answer
        if len(cache)>256:cache.popitem(last=False)
        return answer.copy()

    def _support_check(self,x,y,yaw,z,current):
        fx,fy=self.foot_offsets;c,s=math.cos(yaw),math.sin(yaw)
        feet=np.array([[-fx,-fy],[-fx,fy],[fx,-fy],[fx,fy]])@np.array([[c,s],[-s,c]])+[x,y]
        cells=self.world_to_grid(feet);supported=np.zeros(4,bool);valid=self._valid(cells)
        supported[valid]=self._supported()[cells[valid,0],cells[valid,1]]
        if abs(z-self.ground_z)>self.floor_tolerance:supported[:]=False
        if current is not None:
            # This remains the explicitly assumed, actually occupied start pose;
            # no planned future support patches are exempted or written to map.
            dx=feet-[current[0],current[1]];cc,ss=math.cos(current[2]),math.sin(current[2])
            a,b=self.foot_offsets
            supported |= (abs(dx[:,0]*cc+dx[:,1]*ss)<=a+.025)&(abs(-dx[:,0]*ss+dx[:,1]*cc)<=b+.025)&(abs(z-current[3])<1e-8)
        return supported

    def _translation_self_overlap(self,unknown_cells,pose,current):
        """Prove only the FUTURE-shape part of a cell lies in the current union.

        A rotated voxel is conservatively bounded in current heading coordinates.
        This is stricter than exact polyhedral intersection but less conservative
        than requiring the whole voxel (including empty corners) to lie in one box.
        """
        x,y,yaw,z=pose;cx,cy,cyaw,cz=current
        if abs((yaw-cyaw+np.pi)%(2*np.pi)-np.pi)>1e-8 or abs(z-cz)>1e-8:
            return np.zeros(len(unknown_cells),bool)
        # This is a PURE geometric proof, unlike the surrounding occupancy test.
        # Cache only identical cell lists and both exact poses/lattice/box bytes.
        # Unknown/hit/support classification itself is always read live above.
        cache=getattr(self,'_overlap_cache',None)
        if cache is None:self._overlap_cache=cache=OrderedDict()
        key=(tuple(pose),tuple(current),float(self.resolution),tuple(self.origin),
             self.envelope.primitives.shape,self.envelope.primitives.tobytes(),
             unknown_cells.shape,unknown_cells.tobytes())
        previous=cache.get(key)
        if previous is not None:
            cache.move_to_end(key)
            return previous.copy()
        c,s=math.cos(cyaw),math.sin(cyaw);r=self.resolution/2
        delta=np.array([c*(x-cx)+s*(y-cy),-s*(x-cx)+c*(y-cy),z-cz])
        old=self.envelope.primitives;future=old+delta
        xyz=self.grid_to_world(unknown_cells)-[cx,cy,cz]
        centers=np.column_stack((c*xyz[:,0]+s*xyz[:,1],-s*xyz[:,0]+c*xyz[:,1],xyz[:,2]))
        extent=np.array([r*(abs(c)+abs(s)),r*(abs(c)+abs(s)),r])
        result=np.zeros(len(unknown_cells),bool)
        for i,center in enumerate(centers):
            lo=np.maximum(future[:,0],center-extent)
            hi=np.minimum(future[:,1],center+extent)
            relevant=(hi>=lo-1e-10).all(axis=1)
            pieces=list(zip(lo[relevant],hi[relevant]))
            result[i]=bool(pieces) and all(contains_box(old,a,b) for a,b in pieces)
            if not result[i]:break  # one unknown part already rejects this pose
        cache[key]=result.copy()
        if len(cache)>128:cache.popitem(last=False)
        return result

    def check_pose(self,x,y,yaw,ground_z=None,current_pose=None,check_support=True):
        z=self.ground_z if ground_z is None else float(ground_z)
        current=self.current_pose if current_pose is None else self._pose(current_pose)
        try:cells=self.envelope_cells(x,y,yaw,z)
        except ValueError:return CheckResult(False,'unknown',{'outside_map':True})
        occupied=self.hits[tuple(cells.T)]>0
        if occupied.any():return CheckResult(False,'occupied',{'voxel':tuple(cells[np.flatnonzero(occupied)[0]]),'profile':self.profile})
        if check_support:
            support=self._support_check(x,y,yaw,z,current)
            if not support.all():return CheckResult(False,'unsupported',{'feet':np.flatnonzero(~support).tolist(),'profile':self.profile})
        unknown=self.free[tuple(cells.T)]==0
        total=int(unknown.sum())
        if total:
            # Exact same pose uses the current-envelope bootstrap assumption.
            # Otherwise exempt a whole unknown cell only if a SINGLE previous
            # primitive contains its entire cube. Corner sampling of a nonconvex
            # union is not accepted as an enclosure proof.
            exempt=np.zeros(total,bool)
            q=cells[unknown]
            if current is not None:
                if np.allclose([x,y,yaw,z],current,atol=1e-10,rtol=0):exempt[:]=True
                else:
                    cc,ss=math.cos(current[2]),math.sin(current[2]);r=self.resolution/2
                    points=self.grid_to_world(q)-[current[0],current[1],current[3]]
                    local=np.column_stack((cc*points[:,0]+ss*points[:,1],-ss*points[:,0]+cc*points[:,1],points[:,2]))
                    e=np.array([r*(abs(cc)+abs(ss)),r*(abs(cc)+abs(ss)),r])
                    boxes=self.envelope.primitives
                    for first in range(0,len(q),1024):
                        a=local[first:first+1024,None,:]
                        exempt[first:first+len(a)]=((a-e>=boxes[None,:,0]-1e-9)&(a+e<=boxes[None,:,1]+1e-9)).all(axis=2).any(axis=1)
                    if not exempt.all():
                        todo=np.flatnonzero(~exempt)
                        exempt[todo]=self._translation_self_overlap(q[todo],(x,y,yaw,z),current)
            if not exempt.all():
                return CheckResult(False,'unknown',{'voxel':tuple(q[np.flatnonzero(~exempt)[0]]),
                    'unknown_fraction':total/len(cells),'profile':self.profile})
        return CheckResult(True,'clear',{'cells':len(cells),'unknown_fraction':total/len(cells),'profile':self.profile})

    def check_segment(self,start,end,**kwargs):
        a=np.asarray(start);b=np.asarray(end);angle=(b[2]-a[2]+np.pi)%(2*np.pi)-np.pi
        delta=b[:2]-a[:2];side=-math.sin(a[2])*delta[0]+math.cos(a[2])*delta[1]
        if self.profile=='low_speed_straight':
            if abs(angle)>1e-8 or abs(side)>1e-6:
                return CheckResult(False,'profile_constraint',{'profile':self.profile,'allowed':'straight translation only'})
        elif abs(angle)>1e-8 and np.linalg.norm(delta)>1e-7:
            return CheckResult(False,'profile_constraint',{'profile':self.profile,'allowed':'translation and rotation separately'})
        if (self.profile=='general_fast' and len(a)==len(b)==3 and angle==0.
                and np.linalg.norm(delta)>.02 and np.isfinite([*a,*b]).all()):
            # A free bounding prism encloses the complete continuous translated
            # union. A single unknown, hit or unsupported cell falls back to
            # the original exact shape checker, never an interpolation.
            c,s=abs(math.cos(a[2])),abs(math.sin(a[2]))
            hx,hy=self.half_extents
            pad=np.array([c*hx+s*hy,s*hx+c*hy])+1e-8
            lo=self.world_to_grid(np.r_[np.minimum(a[:2],b[:2])-pad,self.ground_z+.06-1e-8])
            hi=self.world_to_grid(np.r_[np.maximum(a[:2],b[:2])+pad,self.ground_z+self.robot_height[1]+1e-8])
            if (lo>=0).all() and (hi<self.shape).all():
                slab=tuple(slice(i,j+1) for i,j in zip(lo,hi))
                if not self.hits[slab].any() and self.free[slab].all() and self._supported()[slab[:2]].all():
                    return CheckResult(True,'clear',{'continuous_free_prism':True})
        return super().check_segment(start,end,**kwargs)
