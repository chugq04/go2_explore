"""Compare equal-budget camera trials. Run camera_reference.py first.

Safety, exploration and return outcomes remain separate. Selected trials are
individual observations, not a pooled inference about estimator quality.
"""
from pathlib import Path
from collections import Counter
import argparse,json
import numpy as np
from camera_study import OUT,analyze,read
from preview_visual_route import load,escape_checks
from exploration.visual_route import bypass
from exploration.roof_views import propose,still_useful
from scipy import ndimage as ndi
from tests.audit_view_run import plain

DEST=OUT/'route'


def surface_summary(path,fingerprint):
    """Inspect missing surface bins without introducing spatial tolerance."""
    with np.load(OUT/(fingerprint+'.npz')) as data:
        ref=set(map(tuple,data['surface'].tolist()))
    with np.load(path/'targets_at_return.npz') as data:
        ids=np.argwhere((data['targets'] & ~data['confirmed'])[:,:,1:])
        ids[:,:2]+=data['origin_xy_cells']
    with np.load(path/'camera_at_return.npz') as data:
        counts=dict(zip(map(tuple,data['cells'].tolist()),data['nonfloor_counts'].tolist()))
    result=[]
    for lo,hi in ((0,4),(4,8),(8,12),(12,16),(16,20),(20,24),(24,25)):
        keys=set(map(tuple,ids[(ids[:,2]>=lo)&(ids[:,2]<hi)].tolist()))
        missing_ref=keys-ref
        adjacent=sum(any((x+i,y+j,z+k) in ref for i,j,k in
                         ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)))
                     for x,y,z in missing_ref)
        result.append(dict(z_bin_start=lo,z_bin_stop_exclusive=hi,missing=len(keys),
                           also_in_reference=len(keys & ref),absent_from_reference=len(missing_ref),
                           absent_with_face_adjacent_reference=adjacent,
                           weak_camera=sum(counts.get(k,0)>0 for k in keys)))
    return result


def record(path):
    r=read(path/'exploration.json')
    m=analyze(path)
    m.update(camera_route=r['config'].get('camera_route','baseline'),
             source=r['source_hashes_at_launch'].get('exploration/visual_route.py'),
             return_failure=r['return_home']['failure_reason'],
             mission_progress=r['exploration_progress'],
             planner_error=r['candidate_worker']['error'],
             safety=dict(body_envelope=r['body_envelope']['expanded_sha256'],
                         interpolation=r['config']['planning_interpolation_m'],
                         unknown_policy=r['config'].get('max_unknown_fraction',0),
                         speed=r['config']['speed_mps'],frames=r['config']['camera_required_frames'],
                         resolution=r['config']['camera_surface_resolution_m']),
             goal_types=dict(Counter(g.get('search',{}).get('search_space','other') for g in r['goals'])),
             visual_sweeps=sum('visual_route' in g.get('search',{}) for g in r['goals']),
             roof_turns=[g for g in r['goals'] if g.get('search',{}).get('roof_turn')],
             completion_certified=r['camera_completion_certified'],
             heights_at_departure=surface_summary(path,m['reference']),
             online_at_departure=r['camera_at_return']['coverage'],
             online_final=r['latest_camera_targets'])
    if r['truth_used_for_planning'] or sum(q['missing'] for q in m['heights_at_departure'])!=m['online_at_departure']['nonfloor']['missing']:
        raise ValueError('Check planning source and target height band')
    return m


def replay(folder,t):
    e=load(folder)
    e.history=[q for q in e.history if q[0]<=t]
    diagnostics=escape_checks(e,t)
    e.now=e.history[-1][0]
    clear=ndi.distance_transform_edt(~e.grid['obstacle'])*e.map.resolution
    result=bypass(e,clear)
    if result and not all(e.valid(a,b) for a,b in zip(result[0],result[0][1:])):
        raise AssertionError('Unverified bypass')
    return dict(run=folder.name,replay_only=True,final_map_and_ledger=True,
                history_cutoff=t,base_height_m=e.base_height,diagnostics=diagnostics,proposal=result)


def replay_turns(folder):
    """Rank hypothetical turns on a fixed sensor map. No future vote credit."""
    e=load(folder)
    stop=read(folder/'exploration.json')['return_home']['started']
    sites=[]
    turns=[]
    for t,x,y,yaw in e.history:
        if t>stop:
            break
        if any((x-u)**2+(y-v)**2<.7**2 for u,v in sites):
            continue
        sites.append((x,y))
        e.pose=np.array([x,y,yaw])
        e.map.current_pose=(*e.pose,0.)
        if not e.valid(e.pose,e.pose):
            continue
        proposal=propose(e)
        if proposal:
            path,_,info=proposal
            if not still_useful(e,path):
                raise AssertionError('unverified turn')
            turns.append(dict(stamp=t,path=path,**info))
    return dict(run=folder.name,replay_only=True,final_map_and_ledger=True,
                points_sampled=len(sites),base_height_m=e.base_height,
                valid_turns=sorted(turns,key=lambda p:-p['score']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folders',nargs='+',type=Path)
    p.add_argument('--replay',type=Path)
    p.add_argument('--turns',type=Path)
    args=p.parse_args()
    results=[record(folder) for folder in args.folders]
    for name in ('budget_s','reference','safety'):
        if any(m[name]!=results[0][name] for m in results):
            raise ValueError('Incompatible '+name)
    DEST.mkdir(exist_ok=True)
    if args.replay:
        (DEST/'bypass_replay.json').write_text(json.dumps(replay(args.replay,92.),default=plain,indent=2)+'\n')
    if args.turns:
        data=replay_turns(args.turns)
        (DEST/'turn_replay.json').write_text(json.dumps(data,default=plain,indent=2)+'\n')
    (DEST/'trials.json').write_text(json.dumps(results,allow_nan=False,indent=2)+'\n')
    for row in results:
        def scores(phase):
            return [round(100*row[phase][group]['fraction'],2) for group in ('floor','under_desks','nonfloor')]
        print(row['run'],scores('departure'),scores('final'),row['home_success'],
              round(row['home_error_m'],3),round(row['explore']['length_m'],2),
              round(row['full']['length_m'],2),round(row['explore']['zero_s'],2),row['visual_sweeps'])
