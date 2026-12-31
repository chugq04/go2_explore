"""Compare a survey excursion with a local observation on the measured map."""
import math
import numpy as np
from scipy import ndimage as ndi

from . import aisle
from .residual_views import offer, route_gains
from .search import wrap


def rejoin_delay(e, path, view, home_m):
    """Extra alignment time if a stationary observation precedes this leg.

    Only charge the extra yaw relative to taking the leg directly. A scan
    toward the travel heading can be part of the turn. Close to timeout the
    observation may be the last action, so do not assume a further excursion.
    This is a comparison on the snapshot, never an instruction to turn back.
    """
    if not e.cfg.get('local_navigation'):
        return 0.
    a,b=path[0],path[-1]
    direct=abs(wrap(b[2]-a[2]))
    after=abs(wrap(b[2]-view[2]))
    if after<=direct or direct>math.pi/2:
        return 0.
    speed=min(.24,e.cfg['speed_mps'])
    rate=e.cfg['yaw_speed_rps']
    travel=(math.dist(a[:2],b[:2])+home_m)/speed
    if travel+(direct+math.pi)/rate+2.>aisle.budget_left(e):
        return 0.
    if not e.valid(view,(*a[:2],b[2])):
        return 0.
    return (after-direct)/rate


def passage_cut(e, a, b):
    """Does the measured centre-space connection depend on this passage?

    Remove one footprint-width neighbourhood of the middle of a straight
    edge. Recompute connectivity between its ends. This is a ranking hint
    only: lack of another observed connection is not proof of a dead end.
    """
    m=e.map
    r=m.radius
    if math.dist(a[:2],b[:2]) <= 2*(r+m.resolution):
        return 'short'
    g=e.grid
    free=g['known_free'] & g['supported'] & ~g['overhead'] & ~g['obstacle']
    available=ndi.distance_transform_edt(free)*m.resolution>min(m.half_extents)
    ends=m.world_to_grid(np.array([a[:2],b[:2]]))
    if not m._valid(ends).all() or not available[tuple(ends.T)].all():
        return 'insufficient'
    i,j=map(tuple,ends)
    labels,_=ndi.label(available)
    if labels[i]!=labels[j]:
        return 'insufficient'
    center=np.mean([a[:2],b[:2]],axis=0)
    lo=np.maximum(0,m.world_to_grid(center-r))
    hi=np.minimum(available.shape,m.world_to_grid(center+r)+1)
    section=tuple(slice(x,y) for x,y in zip(lo,hi))
    ids=np.argwhere(available[section])+lo
    cut=ids[np.linalg.norm(m.grid_to_world(ids)-center,axis=1)<=r]
    available[tuple(cut.T)]=False
    labels,_=ndi.label(available)
    return 'single' if labels[i]!=labels[j] else 'alternative'


def compare(e, proposal):
    """Consider looking before committing to an outward, single-access leg.

    The turn-back and reverse-direction *forward* travel are hypotheses for
    scoring. They are never sent to the controller. Do not discard branches
    or mark any of the predicted surfaces as observed.
    """
    if proposal is None or not e.boundary_trusted or not hasattr(e,'_home_cost'):
        return proposal
    path,_,info=proposal
    if (not info.get('adaptive') or 'closing_view' in info
            or info.get('estimated_home_m',0.)<=e._home_cost):
        return proposal
    a,b=path[0],path[-1]
    length=math.dist(a[:2],b[:2])
    kind=passage_cut(e,a,b)
    info['passage_connectivity']=kind
    # Even when there is another way around, compare a local observation
    # if returning via this edge is within one grid stride of the shortest
    # projected route. With ample time or a productive exit, keep exploring.
    extra=info['estimated_home_m']-e._home_cost
    speed=min(.24,e.cfg['speed_mps'])
    survey_time=(length+info['estimated_home_m']+2*e.camera_coverage.max_range)/speed
    survey_time+=math.pi/e.cfg['yaw_speed_rps']
    # Early in a mission even a wide opening may look single-access:
    # only a thin slice has been measured. Never let this topology hint
    # interrupt progress while a return and a full-range survey fit.
    if kind=='short' or aisle.budget_left(e)>survey_time:
        return proposal
    if kind!='single' and (info.get('exit_prediction') or extra+2*e.map.resolution<length):
        return proposal
    # The initial leg already passed reserve(). Check the exact signed
    # turnaround again, since each half has a different camera view.
    alternatives=[]
    for sign in (-1,1):
        mid=(*b[:2],wrap(b[2]+sign*math.pi/2))
        other=(*b[:2],wrap(b[2]+math.pi))
        back=(*a[:2],other[2])
        if e.valid(b,mid) and e.valid(mid,other) and e.valid(other,back):
            alternatives.append([*path,mid,other,back])
    if not alternatives:
        return proposal
    previous=e.selection_stats.get('status','SELECTED_ADAPTIVE_ROUTE')
    local=offer(e,'costly_branch')
    if local is None:
        return proposal
    routes=[local[0],*alternatives]
    rates=[]
    memory=aisle.trail(e)
    delay=rejoin_delay(e,path,local[0][-1],info['estimated_home_m'])
    for candidate,counts in zip(routes,route_gains(e,a,routes)):
        n,floor,low,weak=counts
        d,_,turn,_=aisle.path_stats(candidate,memory)
        seconds=2.+d/min(.30,e.cfg['speed_mps'])+turn/e.cfg['yaw_speed_rps']
        if candidate is local[0]:
            raw=(n+2*floor+2*low+weak)/seconds
            seconds+=delay
        rates.append((n+2*floor+2*low+weak)/seconds)
    decision=dict(local_rate=rates[0],excursion_rate=max(rates[1:]),
                  unadjusted_local_rate=raw,rejoin_delay_s=delay,
                  connectivity=kind,projected_extra_home_m=extra,proposed_length_m=length)
    if rates[0]>decision['excursion_rate']:
        local[2]['branch_comparison']=decision
        return local
    info['branch_comparison']=decision
    # offer() provisionally marked the local view as selected.
    e.selection_stats['status']=previous
    return proposal
