"""Map-only cost-to-home heuristic. Never grants motion permission."""
import math
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


class HomeField:
    def __init__(self,e,clear,supported):
        self.map=e.map;self.home=e.start[:2].copy();self.step=2
        ok=(supported & ~e.grid['obstacle'] & (clear>min(e.map.half_extents)+.04))[::2,::2].copy()
        self.distance=np.full(ok.shape,np.inf)
        start=tuple(np.rint(e.map.world_to_grid(self.home)/self.step).astype(int))
        if not ok[start]:return
        ids=np.arange(ok.size).reshape(ok.shape);rows=[];cols=[];cost=[]
        for dx,dy in ((1,0),(0,1),(1,1),(1,-1)):
            x,y=np.nonzero(ok);u=x+dx;v=y+dy
            inside=(u<ok.shape[0])&(v>=0)&(v<ok.shape[1]);x,y,u,v=[a[inside] for a in (x,y,u,v)]
            keep=ok[u,v]&ok[x,v]&ok[u,y]
            rows.extend(ids[x[keep],y[keep]]);cols.extend(ids[u[keep],v[keep]])
            cost.extend([math.hypot(dx,dy)*self.step*e.map.resolution]*int(keep.sum()))
        graph=coo_matrix((cost,(rows,cols)),shape=(ok.size,ok.size)).tocsr()
        self.distance=dijkstra(graph,directed=False,indices=int(ids[start])).reshape(ok.shape)

    def estimate(self,xy):
        i,j=np.rint(self.map.world_to_grid(xy)/self.step).astype(int)
        local=self.distance[max(0,i-1):i+2,max(0,j-1):j+2]
        direct=math.dist(xy,self.home)
        if local.size and np.isfinite(local.min()):return max(direct,float(local.min()))
        return direct+2. # No coarse link: penalty, not proof of disconnection.


def pivot_safe(e,target):
    """A forward-only probe needs a verified turnaround, not just an endpoint."""
    x,y,yaw=target
    for direction in (-1,1):
        mid=(x,y,yaw+direction*math.pi/2)
        if e.valid(target,mid) and e.valid(mid,(x,y,yaw+direction*math.pi)):return True
    return False
