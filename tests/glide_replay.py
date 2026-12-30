"""Re-evaluate a missed junction on archived evidence. No execution credit."""
import json
import math
import numpy as np
from scipy import ndimage as ndi

from preview_visual_route import load,ROOT
from tests.audit_view_run import plain
from exploration import aisle,glide
from exploration.return_route import plan_return


def replay(folder):
    e=load(folder)
    log=json.loads((folder/'exploration.json').read_text())
    path,info=plan_return(e,max_wall_s=8.)
    assert not path and info['reason']=='unsafe_home'
    hits=np.argwhere(e.map.hits)
    points=e.map.grid_to_world(hits)
    near=(np.linalg.norm(points[:,:2]-e.start[:2],axis=1)<.45)&(points[:,2]<.15)
    rejected={}
    legal=[]
    for yaw in np.arange(24)*math.pi/12:
        for lateral in (.085,-.085,.105,-.105,.115,-.115):
            q=e.start[:2]+lateral*np.array([-math.sin(yaw),math.cos(yaw)])
            goal=(*q,yaw)
            stop=(*(q+.15*e.follower.horizon*np.array([math.cos(yaw),math.sin(yaw)])),yaw)
            if e.valid(goal,stop):
                legal.append(goal)
            else:
                key=str(e.last_rejection['details'].get('voxel',e.last_rejection['reason']))
                rejected[key]=rejected.get(key,0)+1
    pivot=next(g for g in reversed(log['goals']) if g['search'].get('side_observation'))
    e.now=184.
    e.history=[p for p in e.history if p[0]<=e.now]
    e.pose=np.asarray(pivot['goal'])
    e.map.current_pose=(*e.pose,0.)
    e.last_plan_info=pivot['search']
    clear=ndi.distance_transform_edt(~e.grid['obstacle'])*e.map.resolution
    e.cfg['camera_route']='flow'
    baseline=aisle.paired_view(e,clear)
    e.cfg['camera_route']='glide'
    first=aisle.paired_view(e,clear)
    assert first and aisle.pair_clear(e,first[0],first[2]['survey_exit'])
    e.pose=np.array(first[0][-1])
    e.map.current_pose=(*e.pose,0.)
    e.last_plan_info=first[2]
    e.now+=13.
    second=aisle.paired_view(e,clear)
    assert second and all(e.valid(a,b) for leg in (first,second) for a,b in zip(leg[0],leg[0][1:]))
    return dict(run=folder.name,executed=False,uses_final_map_and_camera=True,
                history_until=184.,hypothetical_pivot=pivot,level_height_m=e.base_height,
                baseline=baseline,first=first,second=second,return_check=info,
                near_home_voxels=hits[near],tangent_rejections=rejected,
                tangent_braking_passes=legal)


def lane_replay(name,goal_time):
    folder=ROOT/'mapping_output'/name
    log=json.loads((folder/'exploration.json').read_text())
    goal=next(g for g in log['goals'] if abs(g['time']-goal_time)<.001)
    e=load(folder)
    e.now=goal_time+10.
    e.history=[p for p in e.history if p[0]<=e.now]
    e.last_plan_info=goal['search']
    e.pose=np.array(goal['goal'])
    e.map.current_pose=(*e.pose,0.)
    clear=ndi.distance_transform_edt(~e.grid['obstacle'])*e.map.resolution
    path,gain,info=glide.home_lane(e,clear)
    assert aisle.pair_clear(e,path,info['survey_exit']) and all(e.valid(a,b) for a,b in zip(path,path[1:]))
    return dict(run=name,executed=False,final_map_and_ledger=True,history_until=e.now,
                anchor=goal['goal'],first_leg=path,estimated_gain=gain,details=info)


def idle_check():
    """Test an earlier camera-only rotation on the last run's final map."""
    from exploration.visual_route import inspect_turn
    folder=ROOT/'mapping_output/20261230_001009_505647'
    e=load(folder)
    lines=[json.loads(s) for s in (folder/'mission.jsonl').read_text().splitlines()]
    sample=[]
    for r in lines:
        if 169.9<r['t']<242.4:
            c=r['coverage_decision']
            sample.append(dict(t=r['t'],pose=r['pose'],action=r['planner']['active_search'],
                               status=r['planner']['status'],cmd=r['cmd'],
                               confirmed={k:c[k]['confirmed'] for k in ('floor','low_roof_floor','nonfloor')}))
    e.now=206.
    e.history=[row for row in e.history if row[0]<=e.now]
    e.pose=np.asarray(e.history[-1][1:4])
    e.map.current_pose=(*e.pose,0.)
    turn=inspect_turn(e)
    assert turn and e.valid(*turn[0]) and math.dist(turn[0][0][:2],turn[0][1][:2])==0.
    return dict(run=folder.name,executed=False,final_map_and_ledger=True,history_until=e.now,
                assumed_level_height_m=e.base_height,isolated_turn=turn,online_trace=sample)


def finish_check():
    """Re-evaluate the last nominal approach. No earlier map or execution credit."""
    from exploration.home_field import pivot_safe
    folder=ROOT/'mapping_output/20261230_000252_438274'
    log=json.loads((folder/'exploration.json').read_text())
    e=load(folder)
    prev,goal=log['goals'][-2:]
    assert goal['search']['search_space']=='homeward_camera_view'
    q=tuple(goal['goal'])
    a=(*prev['goal'][:2],q[2])
    b=(*(q[:2]+.15*e.follower.horizon*np.array([math.cos(q[2]),math.sin(q[2])])),q[2])
    straight=e.valid(a,q)
    brake=e.valid(q,b)
    pivot=pivot_safe(e,q)
    room=glide.bypass_reserve(e,a,b)
    accepted=glide.finish_exit(e,[a,q])
    assert straight and not brake and not pivot and not accepted
    return dict(run=folder.name,executed=False,final_map_only=True,nominal_start=a,target=q,
                braking_end=b,straight=straight,braking=brake,turnaround=pivot,
                reserve=room,accepted=accepted,recorded_abort=goal['search']['abandoned'])


def bypass_check():
    """Test the last straight of the logged bypass against the conflict map."""
    folder=ROOT/'mapping_output/20261229_235302_493002'
    e=load(folder)
    r=json.loads((folder/'conflict_001.json').read_text())
    g=r['goals'][-1]
    assert g['search']['search_space']=='verified_camera_bypass'
    q=np.asarray(g['goal'])
    u=np.array([math.cos(q[2]),math.sin(q[2])])
    # The old log stored the goal and heading only. Every candidate has a
    # final straight of at least .75 m. Check every possible length separately.
    with np.load(folder/'conflict_001_map.npz') as z:
        e.map.hits[:]=z['hits']
        e.map.free[:]=z['free']
        e.map.support_hits[:]=z['support_hits']
        e.map._support_cache=None
        e.grid=e.map.query_2d()
    evidence=r['current_conflict']['evidence'][0]
    cell=tuple(evidence['voxel'])
    assert e.map.hits[cell] and evidence['last_seen']<g['time']
    delta=e.map.grid_to_world(cell)[:2]-q[:2]
    gap=abs(delta@np.array([-u[1],u[0]]))-e.map.half_extents[1]-.5*e.map.resolution*abs(u).sum()
    assert 0.<gap<glide.BYPASS_RESERVE_M
    checks=[]
    for length in (.75,1.,1.4,1.8,2.3,2.8):
        p=(*(q[:2]-length*u),q[2])
        checks.append(dict(length_m=length,origin=p,reserve=glide.bypass_reserve(e,p,q),
                           origin_to_pose_at_selection_m=math.dist(p[:2],
                              min(e.history,key=lambda row:abs(row[0]-g['time']))[1:3])))
    plausible=[c for c in checks if c['origin_to_pose_at_selection_m']<=1.4+.25]
    assert plausible and all(not c['reserve'] for c in plausible)
    return dict(run=folder.name,executed=False,uses_conflict_map=True,goal=q,
                occupied=cell,lateral_gap_m=gap,requested_m=glide.BYPASS_RESERVE_M,
                possible_straights=checks,plausible_lengths_m=[c['length_m'] for c in plausible])


def early_junction():
    """Compare the timing gate at the logged third bend on one fixed map."""
    folder=ROOT/'mapping_output/20261229_234718_945364'
    e=load(folder)
    log=json.loads((folder/'exploration.json').read_text())
    bend=[c for c in log['corner_events'] if c['event']=='enter'][2]
    prior=next(g for g in reversed(log['goals']) if g['time']<bend['t'])
    e.now=bend['t']
    e.history=[p for p in e.history if p[0]<=e.now]
    e.pose=np.array(prior['goal'])
    e.map.current_pose=(*e.pose,0.)
    e.last_plan_info=prior['search']
    clear=ndi.distance_transform_edt(~e.grid['obstacle'])*e.map.resolution
    goal=tuple(bend['target'])
    a=tuple(e.pose)
    path=[a,(*a[:2],goal[2]),goal]
    assert all(e.valid(u,v) for u,v in zip(path,path[1:]))
    # The actual prefetch started before entry with at most 1.5 m left
    # on the last straight. This is a lower bound, not a worker timestamp.
    lower=aisle.budget_left(e)-e.cfg['prefetch_distance_m']/.30
    assert lower>125.
    proposal=glide.gap_branch(e,(path,0.,dict(search_space='forward_corridor')),clear)
    assert proposal and aisle.pair_clear(e,proposal[0],proposal[2]['survey_exit'])
    return dict(run=folder.name,executed=False,final_map_and_ledger=True,history_until=e.now,
                assumed_level_height_m=e.base_height,nominal_path=path,prior_limit_s=125.,
                remaining_lower_bound_s=lower,nominal_branch=proposal)


if __name__=='__main__':
    result=replay(ROOT/'mapping_output/20261229_231825_985578')
    result['early_junction']=early_junction()
    result['bypass']=bypass_check()
    result['finishing_view']=finish_check()
    result['idle']=idle_check()
    result['lane_replay']=[lane_replay('20261229_232756_816155',102.798),
                           lane_replay('20261229_233139_555770',85.498)]
    dest=ROOT/'tests/camera_audit_results/glide/junction.json'
    dest.write_text(json.dumps(result,indent=2,default=plain)+'\n')
