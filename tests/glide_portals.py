"""Audit final sensor maps only. No simulator, motion or edits to saved runs."""
import argparse
from collections import Counter
from functools import partial
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import narrow_map_check as narrow
from exploration.portals import find_portals
from tests.audit_view_run import restore,plain

DEST=Path(__file__).resolve().parent/'camera_audit_results/glide'


def audit(folder, dest=DEST):
    e,report=restore(folder)
    assert not report['truth_used_for_planning'] and e.map.profile=='general_fast'
    initial=narrow.fingerprint(e.map)
    accepted,stats=find_portals(e.map,e.grid,e.valid,audit=True)
    assert initial==narrow.fingerprint(e.map)
    # Enumeration counts off-map envelopes before rejecting them. They have
    # no two map endpoints for the three validators and can never pass.
    outside=sum(d['off_map'] for d in stats['directions'].values())
    assert outside==stats['rejected'].get('off_map',0)
    assert stats['checked']+outside==stats['candidates'] and not stats['truncated']
    assert stats['validator_calls']==3*stats['checked']
    assert sum(stats['rejected'].values())+len(accepted)==stats['candidates']
    passes=Counter()
    for item in stats['directions'].values():
        passes.update(item['segment_after_open_ends'])
    result=dict(run=folder.name,final_map_only=True,executed=False,
                unchanged_sha256=initial,accepted=accepted,statistics=stats,open_ends=passes)
    path=dest/(folder.name+'_general.json')
    path.write_text(json.dumps(result,indent=2,default=plain)+'\n')
    print(folder.name,'general',stats['checked'],len(accepted),passes,flush=True)
    # The pre-existing narrow-mode audit also blocks retired hits, removes
    # start/pose exemptions and checks both transition workspaces separately.
    narrow.OUT=dest
    narrow.audit(folder.name)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=int,default=1,help='Number of independent offline map audits')
    p.add_argument('--output',type=Path,default=DEST,help='Folder for offline audits')
    p.add_argument('folders',nargs='+',type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.jobs<1 or len({f.name for f in args.folders})!=len(args.folders):
        p.error('Use a positive job count and a unique name for each archived run')
    if args.jobs==1:
        for folder in args.folders:
            audit(folder,args.output)
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs,len(args.folders))) as pool:
            list(pool.map(partial(audit,dest=args.output),args.folders))
