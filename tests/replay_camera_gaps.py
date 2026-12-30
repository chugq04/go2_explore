"""Read-only replay on saved sensor evidence. No truth or camera reference data."""
from pathlib import Path
import argparse, json, sys, time
import numpy as np
from scipy import ndimage as ndi
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tests.audit_view_run import restore, plain
from exploration.gap_views import inspection
from exploration.return_route import plan_return


def replay(folder):
    e,report=restore(folder)
    with np.load(folder/'camera_coverage.npz',allow_pickle=False) as z:
        ids=list(map(tuple,z['cells']))
        ledger=e.camera_coverage
        ledger.records=dict(zip(ids,z['counts']))
        legacy='floor_counts' not in z
        if legacy:
            ledger.floor_records={k:v for k,v in ledger.records.items() if k[2] in (-1,0)}
        else:
            ledger.floor_records=dict(zip(ids,z['floor_counts']))
            ledger.nonfloor_records=dict(zip(ids,z['nonfloor_counts']))
    clear=ndi.distance_transform_edt(~e.grid['obstacle'])*e.map.resolution
    e.base_height=.30
    start=time.perf_counter()
    result=inspection(e,clear)
    stats=e.selection_stats
    return dict(run=folder.name, legacy_floor_proxy=legacy, assumed_base_height_m=e.base_height,
                elapsed_s=time.perf_counter()-start, gaps=stats['floor_components'],
                visible_candidates=stats['visible_floor_views'],
                verified_proposal=result[2] if result else None,
                path=result[0] if result else None)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',nargs='+',type=Path)
    p.add_argument('--return-at',type=float,help='Also check the earlier pose against the final sensor map')
    args=p.parse_args()
    for folder in args.runs:
        result=replay(folder)
        out=ROOT/'tests/camera_audit_results'
        out.mkdir(exist_ok=True)
        (out/(folder.name+'_gaps.json')).write_text(json.dumps(result,default=plain,indent=2)+'\n')
        if args.return_at is not None:
            e,_=restore(folder)
            point=min(e.history,key=lambda q:abs(q[0]-args.return_at))
            e.pose=np.asarray(point[1:4])
            e.map.current_pose=(*e.pose,0.)
            path,info=plan_return(e,6.)
            audit=dict(run=str(folder),snapshot='earlier pose against final map, no physical execution',
                       time_s=point[0],path=path,info=info)
            (out/(folder.name+'_return.json')).write_text(json.dumps(audit,default=plain,indent=2)+'\n')
        print(folder.name,result['elapsed_s'],result['gaps'][:2],result['visible_candidates'],result['verified_proposal'])
