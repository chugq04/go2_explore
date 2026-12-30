"""Controlled GUI scheduling comparison, on a NEW private Xvfb display only.

Both runs use the same optimized geometry, ray count and map semantics. The
baseline serializes candidate selection in the ROS callback; the new run uses a
spawned worker. Coverage reporting rate differs (10Hz vs 2Hz), live collision
checks remain per-scan. Timing is not a real-hardware FPS guarantee.
"""
from pathlib import Path
import json,os,sys,subprocess,time
from Xlib import display
from PIL import ImageGrab
ROOT=Path(__file__).resolve().parents[1]
assert os.environ.get('OFFICE_TEST_X11')==os.environ.get('DISPLAY') and os.environ['DISPLAY']!=':0'
x=display.Display();assert not x.screen().root.query_tree().children
out=ROOT/'tests/performance_results';out.mkdir(exist_ok=True)
base=json.loads((ROOT/'exploration/office_start_prior.json').read_text())
results={}
for i,(name,asynchronous) in enumerate([('serial',False),('async',True)]):
 cfg=dict(base,async_selection=asynchronous,coverage_period_s=.5 if asynchronous else 0.)
 path=out/(name+'_config.json');path.write_text(json.dumps(cfg,indent=2)+'\n')
 env=os.environ.copy();env['OFFICE_DOMAIN_ID']=str(119+i)
 command=['bash','start_exploration.sh','--duration','18','--exit-on-finish',
          '--exploration-config',str(path)]
 t0=time.perf_counter();p=subprocess.Popen(command,cwd=str(ROOT),env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 log=None;lines=[]
 try:
  for line in p.stdout:
   print(name,line.strip(),flush=True);lines.append(line)
   if 'logs: ' in line:log=Path(line.strip().split('logs: ',1)[1])
   if line.startswith('Explore ') and float(line.split()[1][:-1])>10:
    ImageGrab.grab(xdisplay=os.environ['DISPLAY']).save(out/(name+'_desktop.png'))
  rc=p.wait();assert rc==0,(name,rc)
  report=json.loads((log/'exploration.json').read_text());ev=report['physics_evaluation']
  assert ev is not None and not ev['contacts'] and not ev['fell'],ev
  assert report['max_displacement_estimated_m']>.2
  assert report['coverage']['state']=='PARTIAL_UNRESOLVED'
  results[name]=dict(log=str(log),total_wall_s=time.perf_counter()-t0,
     bridge=report['performance'],simulator=ev['performance'],
     coverage_state=report['coverage']['state'],displacement=report['max_displacement_estimated_m'],
     selection=report['selection'],physics_contacts=ev['contacts'],fell=ev['fell'])
  (out/'desktop_comparison.json').write_text(json.dumps(results,indent=2)+'\n')
 finally:
  if p.poll() is None:p.terminate();p.wait(timeout=10)
print('Desktop performance comparison complete:',out/'desktop_comparison.json')
