"""Summarize a MuJoCo trial against a specific committed source tree."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from camera_study import fast_windows
from flow_study import motion
from route_metrics import anchored_path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT)


def summarize(folder, version, stride):
    read = lambda name: json.loads((folder/name).read_text())
    report = read('exploration.json')
    launch = read('launch.json')
    cfg = launch['config']
    revision = git('rev-parse',version+'^{commit}').decode().strip()
    if (launch['hardware_connection'] or report['truth_used_for_planning']
            or set(cfg) & {'sim_layout','layout','sim_traffic','traffic'}
            or cfg != report['config'] or cfg['body_envelope']!='general_fast'
            or cfg['planning_interpolation_m'] or cfg['camera_required_frames']!=3
            or cfg['camera_surface_resolution_m']!=.1 or cfg['allow_reverse']
            or report['source_hashes_at_launch'] != launch['source_hashes']):
        raise ValueError('inconsistent run or safety contract')
    for key,h in launch['source_hashes'].items():
        if digest(git('show',revision+':'+key)) != h:
            raise ValueError('inconsistent version: '+key)
    physics=report.get('physics_evaluation')
    if not physics:
        raise ValueError('missing simulator receipt')
    options=launch.get('run_options')
    if options and (options['stride']!=stride or
                    options['headless']!=(physics['performance']['render_p95_ms'] is None)):
        raise ValueError('launch stride or renderer disagrees with receipt')
    spec=read('sim_layout.json')
    if spec.get('traffic') and spec['script_sha256']!=launch['source_hashes']['mapping/traffic.py']:
        raise ValueError('traffic script does not match')
    cmds=np.asarray(report['applied_command_samples'])
    with np.load(folder/'exploration_map.npz') as z:
        track=z['trajectory']
    end=report.get('camera_at_return') or {}
    before=motion(track,cmds,end.get('time_s',cmds[-1,0]))
    total=motion(track,cmds,cmds[-1,0])
    path=anchored_path(track)
    speed=fast_windows(folder,cmds)
    local=report.get('local_motion',{})
    events=local.get('events',[])
    transient=local.get('transient',{})
    cert=report['camera_completion_certified']
    coverage=end.get('coverage') or report['coverage']
    if cert and (end.get('trigger')!='camera_coverage_complete' or
                 any(coverage[k]['missing'] for k in ('floor','nonfloor')) or
                 coverage['unknown_geometry_units']!=0):
        raise ValueError('unsupported coverage certification')
    return dict(run=folder.name,commit=revision,layout=spec['layout'],traffic=spec.get('traffic'),
        stride=stride,local_navigation=cfg.get('local_navigation',False),
        config_sha256=digest(json.dumps(cfg,sort_keys=True).encode()),scene_sha256=spec['xml_sha256'],
        body_sha256=report['body_envelope']['expanded_sha256'],mujoco=spec['mujoco'],
        budget_s=min(cfg['max_duration_s'],cfg['exploration_time_limit_s']),sim_s=physics['steps']*.002,
        trigger=end.get('trigger'),state=report['run_state'],certified=cert,
        home=report['home_reached'],home_error_m=report['home_distance_m'],
        home_failure=report['return_home'].get('failure_reason'),
        contacts=physics['contacts'],fell=physics['fell'],
        actor=physics['performance'].get('traffic_closest'),
        LIO_length_m=float(np.linalg.norm(np.diff(path[:,1:3],axis=0),axis=1).sum()),
        opposite_m=total['opposite_m'],pivot_s=before['pivot_s'],zero_s=before['zero_s'],
        mixed_s=before['mixed_s'],reverse=total['reverse'],cruise_mps=speed['median_mps'],
        cruise_windows=speed['windows'],turn_reversals=len(before['counterturns']),
        missing={k:coverage[k]['missing'] for k in ('floor','low_roof_floor','nonfloor')},
        unknown_geometry=coverage['unknown_geometry_units'],boundary=coverage['boundary_trusted'],
        camera_frames=report['camera_frame_transport'],camera_masked=local.get('masked_camera_hits',0),
        decisions=local.get('decisions',{}),moving_s=[v['t'] for v in events if v['event']=='moving'],
        yield_s=[v['t'] for v in events if v['event']=='yield'],
        transient={k:v for k,v in transient.items() if k!='proofs'},
        repairs=report.get('local_repairs',[]),repair_results=dict(collections.Counter(
            v['status'] for v in report.get('selection_events',[]) if v['mode']=='repair')),
        worker_error=report['candidate_worker']['error'],
        receipt_sha256={f:digest((folder/f).read_bytes()) for f in (
            'launch.json','sim_layout.json','exploration.json','camera_coverage.npz',
            'camera_targets.npz','view_evidence.npz','mission.jsonl','exploration_map.npz')})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('revision')
    parser.add_argument('--stride',type=int,choices=[1,3,5],required=True)
    args=parser.parse_args()
    print(json.dumps(summarize(args.folder,args.revision,args.stride),indent=2,allow_nan=False))
