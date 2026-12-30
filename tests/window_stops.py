"""Inspect failed turn and return samples against their saved final maps."""
import argparse
from pathlib import Path
import json
import math
import numpy as np
from preview_visual_route import load,OUT,plain
from exploration.search import wrap


def diagnose(p):
    r=json.loads((p/'exploration.json').read_text())
    e=load(p)
    report=dict(run=p.name,executed=False,final_map_only=True,abandoned=[],failed_return=None)
    for g in r['goals']:
        fail=g['search'].get('abandoned')
        if not fail:continue
        row=min(e.history,key=lambda x:abs(x[0]-fail['time']))
        e.pose=np.array(row[1:4])
        e.map.current_pose=(*e.pose,0.)
        data=dict(time=row[0],pose=e.pose,search=g['search']['search_space'],goal=g['goal'],failure=fail)
        data['directions']=[]
        for d in (-.7854,-.224,-.112,0.,.08,.112,.16,.224,.7854):
            b=(*e.pose[:2],wrap(e.pose[2]+d))
            ok=e.valid(e.pose,b)
            data['directions'].append(dict(delta=d,clear=ok,reject=None if ok else e.last_rejection))
        report['abandoned'].append(data)
    if r['return_home']['failure_reason']=='current_pose_unsafe':
        rejection=r['last_rejection']
        v=tuple(rejection['details']['voxel'])
        report['failed_return']=dict(rejection=rejection,active=e.map.hits[v],positive_scans=e.map.raw_hit_history[v],
            free_scans=e.map.free_scan_counts[v],sample=r['applied_command_samples'][-1],controller=r['return_home']['last_command'])
    for d in report['abandoned']:
        print(d['time'],d['search'],np.round(d['pose'],2),d['failure'],[x['delta'] for x in d['directions'] if x['clear']])
    (OUT/'window'/(p.name+'_stops.json')).write_text(json.dumps(report,default=plain,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',nargs='+',type=Path)
    for folder in parser.parse_args().runs:
        diagnose(folder)
