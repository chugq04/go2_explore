"""Private-display autonomous MuJoCo/RViz visual inspection, no user desktop keys."""
from pathlib import Path
import os,sys,json,signal,subprocess
from Xlib import display,X,XK
from Xlib.ext import xtest
from PIL import ImageGrab
ROOT=Path(__file__).resolve().parents[1]
assert os.environ.get('OFFICE_TEST_X11')==os.environ.get('DISPLAY') and os.environ['DISPLAY']!=':0'
x=display.Display();assert not x.screen().root.query_tree().children
out=ROOT/'tests/planner_visual_results';out.mkdir(exist_ok=True)
env=os.environ.copy();env['OFFICE_DOMAIN_ID']='116'
p=subprocess.Popen(['bash','start_exploration.sh','--duration','16','--exploration-config',
                    'exploration/office_start_prior.json'],cwd=str(ROOT),env=env,
                   stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
log=None;shot=0;escaped=False;held=False

def tap(name):
    code=x.keysym_to_keycode(XK.string_to_keysym(name))
    for kind in (X.KeyPress,X.KeyRelease):xtest.fake_input(x,kind,code)
    x.sync()
def alarm(*_):raise TimeoutError('Visual inspection exceeded 240s')
signal.signal(signal.SIGALRM,alarm);signal.alarm(240)
try:
    for line in p.stdout:
        print(line.strip(),flush=True)
        if 'logs: ' in line:log=Path(line.strip().split('logs: ',1)[1])
        if line.startswith('Explore '):
            t=float(line.split()[1][:-1])
            if t>8:
                ImageGrab.grab(xdisplay=os.environ['DISPLAY']).save(out/'autonomous.png');shot+=1
        if line.startswith('Exploration finished:'):
            assert p.poll() is None
            held=True
        elif held and line.startswith('FAST-LIO2:'):
            ImageGrab.grab(xdisplay=os.environ['DISPLAY']).save(out/'finished_hold.png')
            win=next(w for w in x.screen().root.query_tree().children if 'Go2 |' in str(w.get_wm_name()))
            win.set_input_focus(X.RevertToParent,X.CurrentTime);x.sync();tap('Escape');escaped=True
    assert p.wait()==0 and shot and escaped
    a=json.loads((log/'exploration.json').read_text());assert not a['physics_evaluation']['contacts']
    (out/'result.json').write_text(json.dumps(dict(log=str(log),status=a['run_state'],
        displacement=a['max_displacement_estimated_m'],selection=a['selection'],
        physics=a['physics_evaluation'],manual_keys_used=False),indent=2)+'\n')
finally:
    if p.poll() is None:p.terminate();p.wait(timeout=10)
