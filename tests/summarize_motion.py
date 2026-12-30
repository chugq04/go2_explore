"""Compact, reproducible direction/speed/continuity summary of recorded commands.

No room truth is used. Commands are not ground-truth actuator motion. Startup,
translation, turn-only and zero intervals are reported separately; a high moving
fraction must not hide long in-place turns. The final interval is not invented.
"""
import argparse,json
from pathlib import Path
import numpy as np


def summarize(folder):
    folder=Path(folder);a=json.loads((folder/'exploration.json').read_text())
    samples=np.asarray(a['applied_command_samples'],float)
    if samples.ndim!=2 or samples.shape[1]!=4 or len(samples)<2:raise ValueError('Missing applied-command samples')
    samples=samples[np.argsort(samples[:,0],kind='stable')]
    t=samples[:,0];dt=np.diff(t)
    begin=max(4.,float(t[0]));weights=np.maximum(0.,t[1:]-np.maximum(begin,t[:-1]))
    c=samples[:-1,1:];moving=np.linalg.norm(c[:,:2],axis=1)>.01
    turning=(abs(c[:,2])>.03)&~moving
    reverse=c[:,0]<-.01;fast=c[:,0]>.20;zero=~moving&~turning
    def stats(mask):
        edges=np.flatnonzero(np.r_[True,np.diff(mask)!=0,True]);spans=[]
        for l,h in zip(edges[:-1],edges[1:]):
            if mask[l] and weights[l:h].sum()>0:spans.append(float(weights[l:h].sum()))
        return dict(duration_s=float(weights[mask].sum()),fraction=float(weights[mask].sum()/max(weights.sum(),1.e-9)),
                    bouts=len(spans),longest_s=max(spans,default=0.))
    first=samples[np.max(abs(samples[:,1:]),axis=1)>.01]
    first=first[0].tolist() if len(first) else None
    motion=samples[(abs(samples[:,1])>.01),1]
    result=dict(run=str(folder),analysis_start_sim_s=begin,analysis_end_sim_s=float(t[-1]),
        first_motion=first,translation=stats(moving),turn_only=stats(turning),zero=stats(zero),
        reverse=stats(reverse),fast_forward=stats(fast),
        translation_sign_changes=int((np.diff(np.sign(motion))!=0).sum()),
        goals=len(a['goals']),handoffs=a.get('handoffs'),source_hashes=a.get('source_hashes_at_launch'),
        profile=a['config'].get('body_envelope'),automatic_reverse_enabled=a['config'].get('allow_reverse',False),
        initial_panorama=a.get('initial_panorama'),physics=a.get('physics_evaluation'),
        scope='applied 0.1s representative commands; not an exact actuator history or global route optimality proof')
    (folder/'motion_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run');summarize(p.parse_args().run)
