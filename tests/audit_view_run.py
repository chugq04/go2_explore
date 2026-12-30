"""Read-only discrete view audit from a saved ONLINE evidence ledger, no truth map.

This is not the oracle reference evaluation. Unknown candidate poses and budget
limits remain explicitly unresolved and cannot produce an observable certificate.
"""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from dataclasses import asdict
import numpy as np
from exploration.planner import Explorer
from exploration.observable_coverage import ObservableContract
from exploration.view_audit import audit_reachable_views


def plain(v):
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,np.ndarray):return v.tolist()
    raise TypeError(type(v).__name__)


def restore(folder):
    folder=Path(folder);a=json.loads((folder/'exploration.json').read_text())
    d=np.load(folder/'view_evidence.npz');trace=np.load(folder/'exploration_map.npz')['trajectory']
    c=dict(a['config'])
    if not c.get('lateral_observation'):c['async_selection']=False
    e=Explorer(c,trace[0,1:4]);e.map.origin[:]=d['origin']
    e.map.hits[:]=np.where(d['active_occupied'],np.minimum(d['raw_hit_history'],255),0)
    e.map.free[:]=(d['free_scan_counts']>0).astype(np.uint8)
    e.map.raw_hit_history[:]=d['raw_hit_history'];e.map.free_scan_counts[:]=d['free_scan_counts']
    e.map.support_hits[:]=d['ground_hits'];e.map.height_sum.fill(0.)
    e.map._support_cache=None;e.pose=trace[-1,1:4];e.map.current_pose=(*e.pose,0.)
    e.history=trace.tolist();e.now=float(trace[-1,0]);e.began=float(trace[0,0])
    e.grid=e.map.query_2d();e.boundary_trusted=a['boundary_trusted']
    e.inferred_bounds=a.get('boundary_inference',{}).get('bounds')
    e._task_union=d['task'].any(axis=2)
    e.view_masks={'task':d['observed']|d['inferred']|d['unknown'],
                  'observed':d['observed'],'inferred':d['inferred'],'unknown':d['unknown']}
    return e,a


def main(args):
    folder=Path(args.run);e,a=restore(folder)
    identity=a.get('body_envelope',{}).get('expanded_sha256','declared_rectangle')
    contract=ObservableContract(sensor_model='recorded tilted MID-360 direction sublibrary, optimistic unknown information',
        range_m=4.,pose_spacing_m=args.spacing,yaw_bins=8,
        height_band_m=tuple(e.cfg['view_height_band_m']),body_model_id=identity,
        collision_resolution_m=e.map.resolution,observation_resolution_m=e.view_coverage.observation_resolution,
        gain_threshold_m3=e.cfg.get('candidate_min_view_gain_m3',.003),
        gain_definition='potential unobserved view bins until known occupied; no navigation authorization')
    audit,detail=audit_reachable_views(e,contract,args.wall_budget)
    states=detail.pop('states')
    np.savez_compressed(folder/'view_audit_states.npz',states=states,origin_xy=detail['origin_xy'],spacing=detail['spacing_m'])
    result=dict(contract=asdict(contract),audit=asdict(audit),details=detail,
        evidence_source='saved online map counters; not geometry truth or oracle observations',
        live_result=False,whole_volume_complete=False)
    (folder/'view_audit.json').write_text(json.dumps(result,indent=2,default=plain)+'\n')
    print(json.dumps(result,indent=2,default=plain))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run');p.add_argument('--spacing',type=float,default=.25)
    p.add_argument('--wall-budget',type=float,default=30.);main(p.parse_args())
