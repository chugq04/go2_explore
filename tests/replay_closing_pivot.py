"""Compare closing offsets against saved *final* sensor evidence, offline only."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from local_trial import git, summarize
from audit_view_run import restore, plain
from exploration.adaptive_route import reserve
from exploration.closing_views import closing_lengths, pivot_margin
from exploration.residual_views import pivot_room


def replay(folder):
    if git('status','--porcelain','--','exploration'):
        raise ValueError('Commit controller changes before replaying a recorded trial')
    row = json.loads((folder/'local_trial.json').read_text())
    if summarize(folder,row['commit'],row['stride']) != row:
        raise ValueError('Invalid source or trial receipt')
    e,report = restore(folder)
    goals = report['goals']
    pairs = [(a,b) for a,b in zip(goals,goals[1:])
             if a['search'].get('closing_view',{}).get('method')=='direct_forward'
             and b['search'].get('residual_view')]
    if not pairs:
        raise ValueError('No direct closing leg followed by a residual turn')
    approach,turn = pairs[-1]
    search = approach['search']
    yaw = search['travel_yaw']
    u = np.array([math.cos(yaw),math.sin(yaw)])
    origin = np.asarray(approach['goal'][:2])-search['length_m']*u
    length = search['closing_view']['estimated_path_m']
    if math.dist(origin+length*u,e.start[:2])>.15:
        raise ValueError('Cannot recover a straight leg to the launch position')
    pose = next(g['pose'] for g in report['selection_events']
                if g['accepted'] and g['time']==turn['time'])
    # Do not use the final resting pose for current-volume exemptions.
    e.pose = np.asarray(pose)
    e.map.current_pose = (*pose,0.)
    room = pivot_room(e,pose,turn['goal'])
    e.pose = np.r_[origin,yaw]
    e.map.current_pose = (*e.pose,0.)
    rows = []
    for d in closing_lengths(e,length,length,True):
        b = (*(origin+d*u),yaw)
        leg = [tuple(e.pose),b]
        rows.append(dict(length_m=d, home_distance_m=math.dist(b[:2],e.start[:2]),
                         swept=e.valid(*leg), braking_and_return=reserve(e,leg),
                         pivot_margin=pivot_margin(e,*leg)))
    return dict(run=row['run'],source=row['commit'],
                exploration_tree=git('rev-parse','HEAD:exploration').decode().strip(),
                final_sensor_map_only=True, executed_candidates=False,
                original_length_m=search['length_m'], nominal_end=approach['goal'],
                actual_turn_start=pose, original_sweep=turn['goal'],
                original_outward_pivot_has_room=room, geometry_checks=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    print(json.dumps(replay(parser.parse_args().folder),indent=2,default=plain,allow_nan=False))
