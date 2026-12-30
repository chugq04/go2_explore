"""Check for space for two quarter circles on final sensor maps only."""
import argparse
from pathlib import Path
import json
import math
import numpy as np
from preview_visual_route import load, OUT
from exploration import aisle
from exploration.curve import guard, RATE, RADIUS
from tests.audit_view_run import plain


def check(folder):
    data=json.loads((folder/'exploration.json').read_text())
    e=load(folder)
    results=[]
    for g in data['goals']:
        preview=g['search'].get('survey_exit') or {}
        link=preview.get('continuation') or {}
        if not link.get('cross_link'):
            continue
        a,b=map(np.asarray,(preview['via'],preview['end']))
        axis=(b-a)/np.linalg.norm(b-a)
        normal=np.array([-axis[1],axis[0]])
        tried=[]
        # A tangential arc at each end consumes two radii of centreline.
        # Include clearance for an independent straight connection.
        for sign in (-1,1):
            side=sign*normal
            h=math.atan2(axis[1],axis[0])
            along=math.atan2(side[1],side[0])
            entry=(*(b-RADIUS*axis),h)
            duration=math.pi/(2*RATE)
            for width in (1.4,1.55,1.70,1.85,2.,2.15):
                c=b+width*side
                d=a+width*side
                second=(*(c-RADIUS*side),along)
                pivot=(*b,h)
                turn=(*c,along)
                pair=aisle.pair_clear(e,[pivot],dict(end=c)) and aisle.pair_clear(e,[turn],dict(end=d))
                arcs=guard(e,entry,sign*RATE,duration) and guard(e,second,sign*RATE,duration)
                tried.append(dict(sign=sign,width_m=width,stop_pivots_and_straights=pair,both_arc_guards=arcs))
        results.append(dict(goal_time_s=g['time'],preview=preview,
                            proposed_lateral_m=abs(np.dot(np.asarray(link['end'])-b,normal)),
                            minimum_tangent_spacing_m=2*RADIUS,alternatives=tried,
                            passed_both_screens=sum(x['both_arc_guards'] and x['stop_pivots_and_straights'] for x in tried)))
    return dict(run=folder.name,final_sensor_map_only=True,executed=False,branches=results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',nargs='+',type=Path)
    for p in parser.parse_args().runs:
        result=check(p)
        print(p.name,[(a['proposed_lateral_m'],a['passed_both_screens']) for a in result['branches']])
        (OUT/'window'/(p.name+'_links.json')).write_text(json.dumps(result,default=plain,indent=2)+'\n')
