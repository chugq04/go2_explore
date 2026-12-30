"""Check a previous crossing on a later sensor map. No deployment input."""
import argparse
import json
from pathlib import Path
from scipy import ndimage as ndi
from window_late import state, snapshot, OUT, np, plain
from exploration import glide


def replay(folder):
    e,r=state(folder,66.)
    g=next(g for g in reversed(r['goals']) if g['time']<=66.)
    j=r['goals'].index(g)
    e.goal=np.array(g['goal'])
    e.follower.set_path([tuple(r['goals'][j-1]['goal']),tuple(e.goal)])
    s=snapshot(e,e.goal)
    clear=ndi.distance_transform_edt(~e.grid['obstacle'])*e.map.resolution
    end=r['goals'][j+1]
    # An arc exit move was reconnected from a measured pose. Reconstruct
    # nominal travel direction at its untrimmed pivot instead.
    a=tuple(e.goal)
    b=end['goal']
    h=np.arctan2(b[1]-a[1],b[0]-a[0])
    old=[a,(*a[:2],h),(*b[:2],h)]
    p=(old,0.,dict(search_space='forward_corridor',travel_yaw=h))
    route=glide.extend_frontier(s,p,clear)
    straight=(*(e.goal[:2]+2.4*np.array([np.cos(a[2]),np.sin(a[2])])),a[2])
    probe=s.valid(a,straight)
    return dict(straight_probe=straight,straight_clear=probe,rejection=None if probe else s.last_rejection,
                executed=False,run=folder.name,history_until=s.now,final_map_and_departure_ledger=True,
                nominal=old,approach=g['search'],alternative=route,base_height_m=s.base_height)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    result=replay(args.run)
    (OUT/'window'/(args.run.name+'_junction.json')).write_text(json.dumps(result,default=plain,indent=2)+'\n')
    print(result)
