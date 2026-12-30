"""Closed axis-aligned box enclosure proofs, for unknown self-overlap only.

Checking the corners of a nonconvex union is insufficient. Split X and Z at all
cover-box boundaries, then require continuous Y-interval coverage in every tile.
No occupancy/free evidence is changed by this geometric proof.
"""
import numpy as np


def contains_box(boxes,lo,hi,tolerance=1e-10):
    b=np.asarray(boxes,float);lo=np.asarray(lo,float);hi=np.asarray(hi,float)
    if b.ndim!=3 or b.shape[1:]!=(2,3) or lo.shape!=(3,) or hi.shape!=(3,):
        raise ValueError('Expected Nx2x3 boxes and one lower/upper XYZ pair')
    if np.any(hi<lo-tolerance):return True  # empty intersection
    hi=np.maximum(hi,lo)
    if ((b[:,0]<=lo+tolerance)&(b[:,1]>=hi-tolerance)).all(axis=1).any():return True
    active=((b[:,1]>=lo-tolerance)&(b[:,0]<=hi+tolerance)).all(axis=1)
    b=b[active]
    if not len(b):return False
    def cuts(axis):
        a=np.r_[lo[axis],hi[axis],b[:,:,axis].ravel()]
        a=a[(a>=lo[axis])&(a<=hi[axis])]
        a=np.unique(a)
        return [(a[0],a[0])] if len(a)==1 else list(zip(a[:-1],a[1:]))
    for xa,xb in cuts(0):
        for za,zb in cuts(2):
            covers=(b[:,0,0]<=xa+tolerance)&(b[:,1,0]>=xb-tolerance)&(b[:,0,2]<=za+tolerance)&(b[:,1,2]>=zb-tolerance)
            intervals=b[covers,:,1]
            if not len(intervals):return False
            intervals=intervals[np.argsort(intervals[:,0])]
            end=lo[1];joined=False
            for left,right in intervals:
                if right<lo[1]-tolerance:continue
                if left>end+tolerance:break
                joined=True;end=max(end,right)
                if end>=hi[1]-tolerance:break
            if not joined or end<hi[1]-tolerance:return False
    return True
