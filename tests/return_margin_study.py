"""Re-evaluate return edges on the final sensor map. Never an acceptance test."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from departure_study import read
from audit_view_run import restore
from exploration.glide import bypass_reserve
from exploration.return_route import tight_pivots,return_valid
from local_trial import git


def inspect(folder):
    if git('status','--porcelain','--','exploration'):
        raise ValueError('Commit the controller before comparing return margins')
    row,_,report=read(folder)
    e,_=restore(folder)
    home=report['return_home']
    routes=[]
    for event in home['events']:
        if event['event']!='return_route_accepted':
            continue
        path=event['path']
        e.pose=np.array(path[0])
        e.map.current_pose=(*e.pose,0.)
        legs=[]
        for a,b in zip(path,path[1:]):
            if math.dist(a[:2],b[:2])<=1.e-8:
                continue
            legs.append(dict(start=a,end=b,sweep=bool(e.valid(a,b)),
                             margin=bool(bypass_reserve(e,a,b)),both=bool(return_valid(e,a,b))))
        routes.append(dict(time=event['time'],method=event['method'],translations=legs,
                           tight_pivots_live=event.get('tight_pivots'),
                           tight_pivots_final=tight_pivots(e,path)))
    return dict(run=folder.name,commit=row['commit'],final_sensor_map_only=True,
                controller_tree=git('rev-parse','HEAD:exploration').decode().strip(),
                outcome=home['phase'],failure=home['failure_reason'],
                accepted_plans=routes,source_events=[
                    dict(time=q['time'],reason=q['reason'],rejection=q.get('rejection'))
                    for q in home['events'] if q['event']=='route_replan_required'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',type=Path,nargs='+')
    args=parser.parse_args()
    print(json.dumps([inspect(folder) for folder in args.folders],indent=2,allow_nan=False))
