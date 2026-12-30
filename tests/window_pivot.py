"""Single-step controller checks using final sensor data and historical poses."""
import json
from pathlib import Path
from copy import copy
import sys
from preview_visual_route import load,OUT,plain
import numpy as np


def compare(p):
    e=load(p)
    report=json.loads((p/'exploration.json').read_text())
    result=[]
    for g in report['goals']:
        fail=g['search'].get('abandoned')
        if not fail or fail.get('rejection',{}).get('details',{}).get('voxel')!=[325,219,5]:
            continue
        t=fail['time']
        e.pose=np.asarray(min(e.history,key=lambda q:abs(q[0]-t))[1:4])
        e.map.current_pose=(*e.pose,0.)
        a=tuple(e.pose)
        tests=[]
        for delta in np.arange(.08,.23,.02):
            b=(*a[:2],a[2]+delta)
            c=(a[0]+1.5*np.cos(b[2]),a[1]+1.5*np.sin(b[2]),b[2])
            item=dict(delta=delta,turn_valid=e.valid(a,b),leg_valid=e.valid(b,c))
            for enabled in (False,True):
                f=copy(e.follower)
                f.set_path([a,b,c])
                f.guard_pivot_rate=enabled
                cmd=f.command(e.pose,e.valid,cruise_ok=lambda p:False)
                if cmd[2]:
                    end=(*a[:2],a[2]+cmd[2]*f.horizon)
                    assert e.valid(e.pose,end)
                item['guarded' if enabled else 'fixed']=dict(cmd=cmd,reason=f.reason)
            tests.append(item)
        result.append(dict(t=t,pose=e.pose,tests=tests))
    n=sum(q['leg_valid'] and q['fixed']['reason']=='unsafe_swept_horizon' and q['guarded']['reason']=='tracking'
          for r in result for q in r['tests'])
    print(len(result),'samples,',n,'additional hypothetical pivots with a nominal 1.5 m exit')
    info=dict(run=p.name,final_sensor_map=True,executed=False,actual_turn_goals_unknown=True,
              trials=result,hypothetical_exits=n,horizon_s=e.follower.horizon)
    (OUT/'window'/(p.name+'_pivot.json')).write_text(json.dumps(info,default=plain,indent=2)+'\n')


if __name__=='__main__':
    compare(Path(sys.argv[1]))
