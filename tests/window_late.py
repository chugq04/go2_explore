"""Reassess arrival and junction choices offline with the saved sensor evidence."""
import argparse
import json
from pathlib import Path

import numpy as np
from preview_visual_route import load, OUT
from exploration import aisle, residual_views
from exploration.async_select import snapshot
from tests.audit_view_run import plain


def state(folder,t):
    r=json.loads((folder/'exploration.json').read_text())
    e=load(folder)
    with np.load(folder/'camera_at_return.npz') as z:
        cells=list(map(tuple,z['cells'].tolist()))
        for name in ('floor','nonfloor'):
            setattr(e.camera_coverage,name+'_records',dict(zip(cells,z[name+'_counts'].tolist())))
    with np.load(folder/'targets_at_return.npz') as z:
        e.camera_objective.targets[:]=z['targets']
    e.now=t
    e.history=[x for x in e.history if x[0]<=t]
    e.pose=np.array(e.history[-1][1:4])
    e.map.current_pose=(*e.pose,0.)
    e.last_plan_info=next(g['search'] for g in reversed(r['goals']) if g['time']<t)
    commands=np.array(r['applied_command_samples'])
    e.last_active_motion=commands[(commands[:,0]<=t)&np.any(commands[:,1:]!=0,axis=1),0][-1]
    return e,r


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('time',type=float)
    args=parser.parse_args()
    e,r=state(args.run,args.time)
    s=snapshot(e)
    v=aisle.finishing_view(s)
    item=dict(run=args.run.name,history_until=e.now,pose=e.pose,base_height_m=e.base_height,executed=False,
              final_map_and_departure_ledger=True,finish=v,waiting=residual_views.waiting(s))
    if hasattr(residual_views,'face_home'):
        p=residual_views.face_home(s)
        item['face_home']=p
        if p:
            assert residual_views.fresh(e,p[0]) and e.valid(*p[0])
    (OUT/'window'/(args.run.name+'_approach.json')).write_text(json.dumps(item,default=plain,indent=2)+'\n')
    print(item)
