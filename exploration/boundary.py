"""Evidence-based rectangular room extent for an explicitly Manhattan indoor model.

This is NOT a general semantic room recognizer. It is enabled only by an explicit
configuration assumption: horizontal single floor, axis-aligned enclosing walls,
no full-height interior partitions, and walls visible above furniture. Evidence
must span all four sides, persist and include spatially distinct observer poses.
Missing sides never become a guessed room boundary or authorize completion.
"""
from dataclasses import dataclass,asdict
import numpy as np


@dataclass
class BoundaryResult:
    trusted: bool
    bounds: object
    reason: str
    stable_seconds: float
    observer_baseline: float
    side_votes: tuple

    def report(self):return asdict(self)


class UpperWallBoundary:
    def __init__(self, height_band=(2.20,2.48), min_side_m=3., min_span_fraction=.65,
                 min_vote_fraction=.20, stable_seconds=5., observer_baseline=.40):
        self.band=height_band;self.min_side=min_side_m
        self.span=min_span_fraction;self.vote_fraction=min_vote_fraction
        self.wait=stable_seconds;self.baseline=observer_baseline
        self.bounds=None;self.since=None;self.observers=[];self.result=None

    def update(self,grid,observer,now):
        self.observers.append(np.asarray(observer[:2],float))
        if len(self.observers)>200:self.observers=self.observers[::2]
        z=grid.origin[2]+(np.arange(grid.shape[2])+.5)*grid.resolution
        band=(z>=self.band[0])&(z<=self.band[1])
        occupied=grid.hits[:,:,band].any(axis=2)
        # At least 12 separately observed lateral cells per candidate plane.
        lines=[]
        for axis in (0,1):
            hist=occupied.sum(axis=1-axis)
            if not len(hist) or hist.max()<12:return self._failure('insufficient_upper_wall_evidence')
            ids=np.flatnonzero(hist>=max(12,float(hist.max())*.20))
            if len(ids)<2:return self._failure('missing_opposite_wall')
            lines.append((int(ids[0]),int(ids[-1])))
        (x0,x1),(y0,y1)=lines
        nx,ny=x1-x0+1,y1-y0+1
        if min(nx,ny)*grid.resolution<self.min_side:return self._failure('room_extent_too_small')
        # A few isolated points cannot define an enclosing side. Require both
        # spread along the side and substantial independent lateral votes.
        votes=[]
        pad=max(1,int(round(.10/grid.resolution)))
        for axis,index,lo,hi,size in [(0,x0,y0,y1,ny),(0,x1,y0,y1,ny),
                                     (1,y0,x0,x1,nx),(1,y1,x0,x1,nx)]:
            if axis==0:line=occupied[max(0,index-pad):index+pad+1,lo:hi+1].any(axis=0)
            else:line=occupied[lo:hi+1,max(0,index-pad):index+pad+1].any(axis=1)
            present=np.flatnonzero(line);votes.append(int(len(present)))
            if len(present)<max(12,size*self.vote_fraction):return self._failure('wall_side_too_sparse')
            if present[-1]-present[0]+1<size*self.span:return self._failure('wall_side_not_spanned')
        r=grid.resolution
        bounds=np.array([grid.origin[0]+x0*r,grid.origin[0]+(x1+1)*r,
                         grid.origin[1]+y0*r,grid.origin[1]+(y1+1)*r])
        if self.bounds is None:
            self.bounds=bounds;self.since=now
        else:
            # A previously supported outer plane is not forgotten merely because
            # another view makes an inset window plane the stronger histogram
            # peak. Keep the outer enclosure; expansions restart confirmation.
            outer=np.array([min(bounds[0],self.bounds[0]),max(bounds[1],self.bounds[1]),
                            min(bounds[2],self.bounds[2]),max(bounds[3],self.bounds[3])])
            if np.max(abs(outer-self.bounds))>r*1.01:self.since=now
            self.bounds=outer
        observers=np.asarray(self.observers)
        baseline=float(np.linalg.norm(observers.max(axis=0)-observers.min(axis=0)))
        stable=max(0.,now-self.since)
        ready=stable>=self.wait and baseline>=self.baseline
        reason='upper_walls_stable' if ready else ('observer_baseline_missing' if baseline<self.baseline else 'boundary_stabilizing')
        self.result=BoundaryResult(ready,self.bounds.tolist(),reason,stable,baseline,tuple(votes))
        return self.result

    def _failure(self,reason):
        self.since=None
        self.bounds=None
        self.result=BoundaryResult(False,None,reason,0.,0.,())
        return self.result
