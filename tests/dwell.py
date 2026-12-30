"""Offline FAST-LIO dwell test. Positions and elapsed time, independent of yaw.

Centres are all sampled poses, not fixed bins. Treat each 100 ms interval
as occupied at its midpoint. Search every possible 45 s window at 10 Hz.
Retain all waits, including legitimate safety stops, with a separate diagnosis.
"""
import numpy as np

RADIUS = .50
CONTINUOUS = 25.
WINDOW = 45.
CUMULATIVE = 32.
HZ = 10


def measure(track, end, events=(), home=None):
    a=np.asarray(track,dtype=float)
    if (a.ndim!=2 or a.shape[1]<3 or len(a)<2 or not np.isfinite(a).all()
            or not np.isfinite(end) or not a[0,0]<end<=a[-1,0]+.15):
        raise ValueError('Missing or invalid dwell trajectory')
    a=a[:np.searchsorted(a[:,0],end)+1]
    if np.any(np.diff(a[:,0])<=0.) or np.any(np.diff(a[:,0])>.35):
        raise ValueError('Non-monotone or incomplete FAST-LIO trace')
    start=a[0,0]
    n=int(np.floor((end-start)*HZ+1.e-7))
    if n<1:
        raise ValueError('Incomplete observation interval')
    t=start+(np.arange(n)+.5)/HZ
    xy=np.column_stack([np.interp(t,a[:,0],a[:,j]) for j in (1,2)])
    width=min(int(WINDOW*HZ),n)
    longest=most=None
    # State changes of the actual post-planner guard, not predicted tracks.
    holds=np.zeros(n,bool)
    for event in events:
        if event['event']!='moving':
            holds[t>=event['t']]=event['event'] in ('yield','hold','recheck','stale_stop','turnaround_stop')
    def record(count,lo,hi):
        return dict(seconds=count/HZ,center_xy=centre.tolist(),
                    start_s=float(start+lo/HZ),end_s=float(start+hi/HZ),
                    guard_stop_s=float(holds[lo:hi][inside[lo:hi]].sum()/HZ))
    for centre in xy:
        delta=xy-centre
        inside=np.einsum('ij,ij->i',delta,delta)<=RADIUS**2
        edges=np.flatnonzero(np.diff(np.r_[False,inside,False])).reshape(-1,2)
        lo,hi=edges[np.argmax(edges[:,1]-edges[:,0])]
        if longest is None or (hi-lo)/HZ>longest['seconds']:
            longest=record(hi-lo,lo,hi)
        c=np.r_[0,np.cumsum(inside)]
        span=c[width:]-c[:-width]
        i=int(span.argmax())
        if most is None or span[i]/HZ>most['seconds']:
            most=record(span[i],i,i+width)
    result=dict(radius_m=RADIUS, window_s=WINDOW, continuous_limit_s=CONTINUOUS,
                cumulative_limit_s=CUMULATIVE, longest=longest, most=most,
                passed=bool(longest['seconds']<=CONTINUOUS and most['seconds']<=CUMULATIVE))
    if home is not None:
        # Separate diagnostic: an early departure can hide later visits near home.
        centre=np.asarray(home,dtype=float)[:2]
        if centre.shape!=(2,) or not np.isfinite(centre).all():
            raise ValueError('Invalid home position')
        near=np.linalg.norm(xy-centre,axis=1)<=1.
        visits=np.flatnonzero(np.diff(np.r_[False,near,False])).reshape(-1,2)
        result['near_home']=dict(radius_m=1.,total_s=float(near.sum()/HZ),
            visits=[dict(start_s=float(start+lo/HZ),end_s=float(start+hi/HZ),
                         seconds=float((hi-lo)/HZ)) for lo,hi in visits])
    return result
