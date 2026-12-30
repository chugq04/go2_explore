"""Offline route diagnostics. Never loaded by the online controller.

Use all archived receipts for one revision. Inspect the earliest travel,
last camera pivots and closest encounter separately. The neighbourhood of
a track is from the FINAL evidence grid, not what existed at detection.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from adaptive_study import audit, reference
from check_stage1 import incomplete_runs, revision_folders
from flow_study import motion
from local_trial import ROOT, git
from verify_local_trials import verify


def yield_context(folder, events):
    """Describe local shape around a confirmed track, without classifying it."""
    ids = {v['track'] for v in events if v['event']=='yield'}
    if not ids:
        return []
    with np.load(folder/'view_evidence.npz') as z:
        grid = np.argwhere(z['raw_hit_history'] >= 3)
        xyz = z['origin']+(grid+.5)*z['fine_resolution']
    xy = xyz[(xyz[:,2]>.085) & (xyz[:,2]<1.95),:2]
    tracks = []
    for v in events:
        if v['event']!='moving' or v['track'] not in ids:
            continue
        x,y,vx,vy = v['state']
        points = xy[np.linalg.norm(xy-[x,y],axis=1)<.42]
        row = dict(track=v['track'], confirmed_s=v['t'], state=v['state'],
                   yields_s=[u['t'] for u in events
                             if u['event']=='yield' and u['track']==v['track']],
                   repeated_voxels=len(points))
        if len(points)>=3 and math.hypot(vx,vy)>0.:
            values,axes = np.linalg.eigh(np.cov(points.T))
            if values[1]>values[0]:
                row.update(std_m=np.sqrt(np.maximum(0.,values)).tolist(),
                           normal_speed_fraction=float(abs(axes[:,0]@[vx,vy])/math.hypot(vx,vy)))
        tracks.append(row)
    if {r['track'] for r in tracks} != ids:
        raise ValueError(f'{folder}: yield without confirmed track')
    return tracks


def examine(folder):
    row = json.loads((folder/'local_trial.json').read_text())
    evidence = verify(folder,row)
    report = json.loads((folder/'exploration.json').read_text())
    with np.load(folder/'exploration_map.npz') as z:
        path = z['trajectory']
    end = evidence['return_started_s']
    before = motion(path,np.asarray(report['applied_command_samples']),end)
    home = np.asarray(report['return_home']['home'][:2])
    indices = np.flatnonzero((path[:,0]<end) & (np.linalg.norm(path[:,1:3]-home,axis=1)>=1.))
    closing = []
    for goal in report['goals']:
        search = goal['search']
        if 'closing_view' in search:
            closing.append(dict(time_s=goal['time'], goal=goal['goal'],
                                home_distance_m=math.dist(goal['goal'][:2],home),
                                leg_m=search['length_m'], **search['closing_view']))
    item = dict(run=row['run'], scenario=row['traffic'] or row['layout'],
                first_1m_s=float(path[indices[0],0]) if len(indices) else None,
                opposite_before_return_m=before['opposite_m'], opposite_total_m=row['opposite_m'],
                return_started_s=end, closing_views=closing,
                live_pivot_vetoes_s=[v['time'] for v in report['selection_events']
                                     if v['status']=='CLOSING_PIVOT_LOST'],
                final_map_yield_context=yield_context(folder,report['local_motion']['events']))
    if row['traffic']:
        actor = row['actor']
        if actor and actor['trigger_s'] is not None:
            item.update(closest_s=actor['sim_s'], clearance_m=actor['clearance_m'],
                        closest_after_return_start=actor['sim_s']>=end)
    elif row['layout']=='office':
        layout,ref = reference(folder,path[0,1:4])
        if layout!='office':
            raise ValueError(f'{folder}: inconsistent reference')
        result = audit.evaluate(folder,ref,'camera_at_return.npz',out=ROOT/'mapping_output')
        item['offline_camera_reference'] = {k:result[k] for k in
            ('reference_sha256','height_separated','finite_static_reference','reachable_path_proven')}
    return item


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Evidence checks require Python assertions.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots',type=Path,nargs='+')
    parser.add_argument('--revision',required=True)
    args = parser.parse_args()
    revision = git('rev-parse','--verify',args.revision+'^{commit}').decode().strip()
    folders = revision_folders(args.roots,revision)
    missing = incomplete_runs(args.roots,folders)
    result = dict(commit=revision, evaluation_only=True, incomplete=[p.name for p in missing],
                  trials=[examine(folder) for folder in folders])
    print(json.dumps(result,indent=2,allow_nan=False))
