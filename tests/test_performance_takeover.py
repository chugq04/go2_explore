"""Private-Xvfb input latency check during spawned candidate planning."""
from pathlib import Path
import os,json,time,signal,subprocess
from Xlib import display,X,XK
from Xlib.ext import xtest
ROOT=Path(__file__).resolve().parents[1]
assert os.environ.get('OFFICE_TEST_X11')==os.environ.get('DISPLAY') and os.environ['DISPLAY']!=':0'
x=display.Display();assert not x.screen().root.query_tree().children
out=ROOT/'tests/performance_results';out.mkdir(exist_ok=True)
env=os.environ.copy();env['OFFICE_DOMAIN_ID']='121'
p=subprocess.Popen(['bash','start_exploration.sh','--duration','10','--exit-on-finish',
                    '--exploration-config','exploration/office_start_prior.json'],cwd=str(ROOT),
                    env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
sent=None;latency=None;log=None;manual=False

def key(name,down=True):
 code=x.keysym_to_keycode(XK.string_to_keysym(name));xtest.fake_input(x,X.KeyPress if down else X.KeyRelease,code);x.sync()
def alarm(*_):raise TimeoutError('takeover timeout')
signal.signal(signal.SIGALRM,alarm);signal.alarm(120)
try:
 for line in p.stdout:
  print(line.strip(),flush=True)
  if 'logs: ' in line:log=Path(line.strip().split('logs: ',1)[1])
  if line.startswith('Explore ') and sent is None:
   w=next(w for w in x.screen().root.query_tree().children if 'Go2 |' in str(w.get_wm_name()))
   w.set_input_focus(X.RevertToParent,X.CurrentTime);x.sync();sent=time.perf_counter();key('w');manual=True
  elif 'Go2 manual takeover accepted' in line and latency is None:
   latency=time.perf_counter()-sent
  elif line.startswith('Explore ') and manual and float(line.split()[1][:-1])>6.:
   key('w',False);manual=False
 assert p.wait()==0 and latency is not None
 a=json.loads((log/'exploration.json').read_text())
 assert not a['physics_evaluation']['contacts'] and not a['physics_evaluation']['fell']
 assert latency<.35,latency
 (out/'takeover_latency.json').write_text(json.dumps(dict(log=str(log),input_ack_wall_ms=1000*latency,
   first_status_was_during_startup_search=True,source='XTest key to MuJoCo GLFW acceptance stdout',
   does_not_measure_joint_actuation_or_hardware=True,physics=a['physics_evaluation']),indent=2)+'\n')
finally:
 if p.poll() is None:p.terminate();p.wait(timeout=10)
