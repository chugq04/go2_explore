"""Recheck two historical post-scan departures. No new camera votes or motion."""
import json
import math
from pathlib import Path
import numpy as np
from preview_visual_route import load, OUT
from exploration.async_select import snapshot
from exploration.mission_progress import doubles_back,corridor_retrace
from tests.audit_view_run import plain

DEST=OUT/'window'


def replay(folder):
    data=json.loads((folder/'exploration.json').read_text())
    events=[s for s in data['selection_events'] if s['accepted']]
    index=next(i for i,s in enumerate(events) if s['proposed']=='residual_camera_sweep')
    scan,leg=events[index:index+2]
    e=load(folder)
    trace=e.history
    yaw=leg['goal'][2]
    results=[]
    for event in (scan,leg):
        e.now=event['time']
        e.history=[s for s in trace if s[0]<=e.now+1e-6]
        e.pose=np.array(event['pose'])
        e.map.current_pose=(*e.pose,0.)
        # Evaluate the same outgoing line at both measured headings.
        path=[tuple(e.pose),(*e.pose[:2],yaw),leg['goal']]
        before=doubles_back(e.history,e.pose,path)
        after=corridor_retrace(e,path)
        if not after or before!=(event is scan):
            raise AssertionError((before,after))
        results.append(dict(time_s=e.now,pose=e.pose,old_rejected=before,new_rejected=after))
    e.last_plan_info=next(g['search'] for g in data['goals'] if g['time']==scan['time'])
    e.last_active_motion=e.now
    e.last_residual=scan['time']
    e.side_looks=sum(bool(g['search'].get('side_observation')) for g in data['goals'] if g['time']<e.now)
    s=snapshot(e)
    s._select()
    return dict(run=folder.name,history_checks=results,old_exit=leg['goal'],
                hypothetical_search=dict(final_sensor_map_and_camera=True,executed=False,base_height_m=e.base_height,
                status=s.selection_stats['status'],path=s.follower.path,search=s.last_plan_info.get('search_space')))


if __name__=='__main__':
    result=[replay(p) for p in sorted((DEST/'baseline').glob('2026*'))]
    (DEST/'replay.json').write_text(json.dumps(result,default=plain,indent=2)+'\n')
    print(json.dumps(result,default=plain))
