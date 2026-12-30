"""Actually open coverage-first MuJoCo/RViz in a NEW isolated display.

No keyboard/pose commands are injected; the robot must observe and move using
its own planner. This is a finite GUI regression, NOT a full-coverage proof.
"""
from pathlib import Path
import json,os,subprocess,signal,argparse
from Xlib import display
from PIL import ImageGrab
ROOT=Path(__file__).resolve().parents[1]
assert os.environ.get('OFFICE_TEST_X11')==os.environ.get('DISPLAY') and os.environ['DISPLAY']!=':0'
x=display.Display();assert not x.screen().root.query_tree().children
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--duration',type=int,default=65)
parser.add_argument('--domain',type=int,default=128)
parser.add_argument('--label',default='')
args=parser.parse_args()
if args.label and (Path(args.label).name!=args.label or args.label in ('.','..')):parser.error('label must be a single safe directory name')
out=ROOT/'tests/view_coverage_desktop_results'
if args.duration!=65:out=out/('duration_%d'%args.duration)
if args.label:out=out/args.label
out.mkdir(exist_ok=True,parents=True)
capture_times=sorted(set([12,36,60,max(60,args.duration-5)]))
env=os.environ.copy();env['OFFICE_DOMAIN_ID']=str(args.domain)
p=subprocess.Popen(['bash','start_exploration.sh','--duration',str(args.duration),'--exit-on-finish',
    '--exploration-config','exploration/office_view_coverage.json'],cwd=str(ROOT),env=env,
    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
log=None;screens=set()
def alarm(*_):raise TimeoutError('coverage GUI inspection exceeded 240s')
signal.signal(signal.SIGALRM,alarm);signal.alarm(max(240,args.duration*2))
try:
 for line in p.stdout:
  print(line.strip(),flush=True)
  if 'logs: ' in line:log=Path(line.strip().split('logs: ',1)[1])
  if line.startswith('Explore '):
   t=float(line.split()[1][:-1])
   for at in capture_times:
    if t>=at and at not in screens:
     ImageGrab.grab(xdisplay=os.environ['DISPLAY']).save(out/('view_%02ds.png'%at));screens.add(at)
 assert p.wait()==0
 a=json.loads((log/'exploration.json').read_text());ev=a['physics_evaluation']
 assert a['coverage_objective']=='view_3d'
 assert a['view_coverage']['metric']=='sensor_view_coverage_v1'
 assert ev and not ev['contacts'] and not ev['fell']
 assert a['initial_panorama']['target_radians']==0. and a['initial_panorama']['actual_radians']==0.
 commands=[c for c in a['applied_command_samples'] if max(map(abs,c[1:]))>.01]
 assert commands and commands[0][1]>0, 'expected forward first, no startup turn'
 assert min(c[1] for c in commands)>=0, 'unexpected automatic reverse'
 assert not a['mode_events'] and a['truth_used_for_planning'] is False
 assert len(screens)==len(capture_times)
 result=dict(log=str(log),physics=ev,coverage_objective=a['coverage_objective'],
     view_coverage=a['view_coverage'],panorama=a['initial_panorama'],
     displacement=a['max_displacement_estimated_m'],source_hashes=a.get('source_hashes_at_launch'),
     first_motion=commands[0],max_command_mps=max(c[1] for c in commands),reverse_samples=sum(c[1]<0 for c in commands),
     handoffs=a.get('handoffs'),actual_gui_opened=True,manual_motion_or_truth_waypoints_injected=False,
     full_coverage_claimed=False)
 (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
 print('Coverage-first GUI inspection PASS:',log)
finally:
 if p.poll() is None:p.terminate();p.wait(timeout=10)
