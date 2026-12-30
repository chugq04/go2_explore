"""Compare full runs including homecoming; surface cells are not a coverage fraction."""
from pathlib import Path
import json,sys
import numpy as np
from route_metrics import anchored_path

def measure(path):
    p=Path(path);a=json.loads((p/'exploration.json').read_text())
    track=np.load(p/'exploration_map.npz')['trajectory'];c=np.array(a['applied_command_samples'])
    home=a['return_home'];start=home['started'];t=c[:,0];dt=np.diff(t);moving=c[:-1,1]>.01;turn=np.abs(c[:-1,3])>.03
    def metrics(end):
        weights=np.maximum(0.,np.minimum(t[1:],end)-np.maximum(t[:-1],4.))
        trajectory=anchored_path(track[(track[:,0]>=4.)&(track[:,0]<=end)])
        return dict(length_m=float(np.linalg.norm(np.diff(trajectory[:,1:3],axis=0),axis=1).sum()),
            turn_s=float(weights[turn].sum()),zero_s=float(weights[~moving&~turn].sum()),forward_s=float(weights[moving].sum()))
    return dict(run=p.name,lookahead=a['config'].get('camera_lookahead',False),explore=metrics(start),full=metrics(t[-1]),
        return_s=home['finished']-start,home_success=home['success'],home_error_m=a['home_distance_m'],
        camera_cells_including_return=a['camera_coverage']['confirmed_surface_voxels'],
        contacts=(a.get('physics_evaluation') or {}).get('contacts'),fell=(a.get('physics_evaluation') or {}).get('fell'),
        boundary_events=a.get('boundary_events',[]),boundary=a['boundary_inference'])

if __name__=='__main__':print(json.dumps([measure(p) for p in sys.argv[1:]],indent=2))
