"""CPU profile using actual simulated rays; offline diagnostic, no robot connection."""
from pathlib import Path
import sys,json,cProfile,pstats,os
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from run_office import load,lidar,mid360_pattern,transform
from exploration.planner import Explorer

m,d=load();cfg=json.loads((ROOT/'exploration/office_start_prior.json').read_text())
cfg['async_selection']=False;cfg['coverage_period_s']=0.
e=Explorer(cfg,(*d.qpos[:2],0.))
p=cProfile.Profile();p.enable()
for i in range(15):
 r,x=lidar(m,d,mid360_pattern(i*.1)[0][::3])
 world=x@d.site('lidar').xmat.reshape(3,3).T+d.site('lidar').xpos
 e.observe(world,d.site('lidar').xpos,(*d.qpos[:2],0.),4.+i*.1)
 e.tick(4.+i*.1)
p.disable();out=ROOT/'tests/performance_results';out.mkdir(exist_ok=True)
label=os.environ.get('PROFILE_LABEL','after')
p.dump_stats(str(out/(label+'.prof')))
with (out/(label+'.txt')).open('w') as f:pstats.Stats(p,stream=f).sort_stats('cumtime').print_stats(35)
print(out/(label+'.txt'))
