"""Offline replay of observed overhead-supported corridors, never truth-guided.

Loads a saved online evidence ledger, extracts supported/free cells with overhead
returns, and routes to component centroids using the same full envelope checker.
This does not label a desk semantically; "underhead corridor" means only real
measured overhead return plus ground support in the saved map.
"""
from pathlib import Path
import argparse,json,sys
import numpy as np
from scipy import ndimage as ndi
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tests.audit_view_run import restore
from exploration.guidance import route_with_start_connectors


def main(run):
    e,report=restore(run);grid=e.grid;mask=grid['supported']&grid['overhead']&~grid['obstacle']
    labels,n=ndi.label(mask,structure=np.ones((3,3),bool));sizes=np.bincount(labels.ravel())[1:]
    clear=ndi.distance_transform_edt(~grid['obstacle'])*e.map.resolution
    components=[]
    for i,size in sorted(enumerate(sizes,1),key=lambda x:x[1],reverse=True)[:20]:
        cells=np.argwhere(labels==i);xy=e.map.grid_to_world(cells);center=xy.mean(0)
        route,info=route_with_start_connectors(e.map,grid,e.pose,(*center,None),clear,e.valid,
          None if e.start_region is None else e.start_region.support,max_wall_s=3.)
        components.append(dict(size=int(size),center=center.tolist(),bounds=[xy.min(0).tolist(),xy.max(0).tolist()],
            route_edges=max(0,len(route)-1),route=route,route_info=info,
            all_edges_verified=bool(route) and all(e.valid(a,b) for a,b in zip(route,route[1:]))))
    result=dict(run=str(run),source='saved online free/occupied/support/overhead evidence only',
      no_scene_truth_planning=True,underhead_definition='measured overhead return + measured support + no 2D obstacle',
      components=components)
    out=Path(run)/'underdesk_online_diagnostic.json';out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('run');main(p.parse_args().run)
