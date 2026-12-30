"""Recheck early straight merges on final sensed maps. Never launches ROS."""
import json
import sys
from pathlib import Path
from scipy import ndimage as ndi

from window_late import state, snapshot, np, OUT, plain
from exploration import row_route


def early_conflict(folder,report):
    if not report['goals']:return None
    first=report['goals'][0]
    fail=first['search'].get('abandoned',{})
    if fail.get('reason')!='unsafe_swept_horizon':return None
    event=next((v for v in report['selection_events'] if v['mode']=='prefetch'
                and v['time']<fail['time'] and v['worker_status']=='CURRENT_MAP_CONFLICT'),None)
    if event is None:return None
    e,_=state(folder,event['time'])
    e.pose=np.array(event['pose'])
    e.map.current_pose=(*e.pose,0.)
    e.goal=np.array(first['goal'])
    e.last_plan_info=first['search'].copy()
    e.goal_log=[dict(search=e.last_plan_info)]
    e.follower.set_path([tuple(e.start),tuple(e.goal)])
    proposed=dict(selection=dict(status=event['worker_status']),prefetch_anchor=e.goal.tolist())
    voxel=tuple(fail['rejection']['details']['voxel'])
    before=int(e.map.hits[voxel])
    stopped=e._cancel_blocked_start(proposed)
    assert stopped and e.goal is None and before and int(e.map.hits[voxel])==before
    assert tuple(e.last_plan_info['abandoned']['rejection']['details']['voxel'])==voxel
    return dict(future_conflict_s=event['time'],observed_abandon_s=fail['time'],
                would_cancel=stopped,voxel=voxel,hit_count=before,free_scans=int(e.map.free_scan_counts[voxel]))


def replay(folder):
    report=json.loads((folder/'exploration.json').read_text())
    cases=[]
    for i,g in enumerate(report['goals']):
        if not i or not g['search'].get('merged_straight') or g['time']<40.:continue
        prev=report['goals'][i-1]
        if prev['search'].get('search_space')!='forward_corridor':continue
        e,_=state(folder,g['time'])
        e.goal=np.asarray(prev['goal'])
        e.last_plan_info=prev['search']
        a=next(event['pose'] for event in report['selection_events']
               if event['accepted'] and event['time']==prev['time'])
        e.follower.set_path([tuple(a),tuple(e.goal)])
        if not row_route.refresh_probe(e,g['search']):continue
        trial=snapshot(e,e.goal)
        clear=ndi.distance_transform_edt(~e.grid['obstacle'])*e.map.resolution
        alternative=row_route.propose(trial,clear)
        if alternative:
            path,_,info=alternative
            assert info.get('row_pass') and all(trial.valid(a,b) for a,b in zip(path,path[1:]))
        cases.append(dict(at_s=g['time'],pose=e.pose,original_station=e.goal,
                          merged_to=g['goal'],refresh=True,alternative=alternative))
    return dict(run=folder.name,executed=False,final_sensor_map_and_departure_ledger=True,
                base_height_m=.30,cases=cases,early_conflict=early_conflict(folder,report))


if __name__=='__main__':
    for folder in map(Path,sys.argv[1:]):
        data=replay(folder)
        print(folder.name,'merges with refresh',len(data['cases']))
        (OUT/'window'/(folder.name+'_row_replay.json')).write_text(json.dumps(data,indent=2,default=plain)+'\n')
