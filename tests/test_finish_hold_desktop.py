"""Private Xvfb regression: finishing exploration must not close interactive windows.

Requires OFFICE_TEST_X11 == DISPLAY, a fresh display, and never :0. The test
holds W after the first partial result, retries with T, then exits with Esc.
"""
import os,sys,json,signal,subprocess
from pathlib import Path
from Xlib import display,X,XK
from Xlib.ext import xtest
from PIL import ImageGrab

ROOT=Path(__file__).resolve().parents[1]
assert os.environ.get('OFFICE_TEST_X11')==os.environ.get('DISPLAY') and os.environ['DISPLAY']!=':0'
x=display.Display();assert not x.screen().root.query_tree().children
out=ROOT/'tests/finish_hold_results';out.mkdir(exist_ok=True)
env=os.environ.copy();env['OFFICE_DOMAIN_ID']='111'
p=subprocess.Popen(['bash','start_exploration.sh','--duration','4'],cwd=str(ROOT),env=env,
                   stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
log=None;finished=0;map_logs=0;retried=False;events=[]

def key(name,down=True):
    code=x.keysym_to_keycode(XK.string_to_keysym(name));assert code
    xtest.fake_input(x,X.KeyPress if down else X.KeyRelease,code);x.sync()
def tap(name):key(name);key(name,False)
def focus():
    w=next(w for w in x.screen().root.query_tree().children if 'Go2 |' in str(w.get_wm_name()))
    w.set_input_focus(X.RevertToParent,X.CurrentTime);x.sync();return w

def alarm(*_):raise TimeoutError('Finish hold desktop regression exceeded 180 s')
signal.signal(signal.SIGALRM,alarm);signal.alarm(180)
try:
    for line in p.stdout:
        print(line.strip(),flush=True);events.append(line.strip())
        if 'logs: ' in line:log=Path(line.strip().split('logs: ',1)[1])
        if line.startswith('Exploration finished:'):
            finished+=1;assert p.poll() is None
            focus();ImageGrab.grab(xdisplay=os.environ['DISPLAY']).save(out/('hold%d.png'%finished))
            if finished==1:key('w')
            else:tap('Escape')
        elif finished==1 and line.startswith('FAST-LIO2:'):
            map_logs+=1
            if map_logs>=2 and not retried:
                key('w',False);tap('t');retried=True
    assert p.wait()==0 and finished==2 and retried
    a=json.loads((log/'exploration.json').read_text())
    assert a['exit_on_finish'] is False and a['held_after_finish'] is True
    assert a['attempt_number']==2 and len(a['finished_attempts'])==2
    assert all(attempt['coverage']['state']=='PARTIAL_UNRESOLVED' for attempt in a['finished_attempts'])
    assert not a['physics_evaluation']['fell'] and not a['physics_evaluation']['contacts']
    assert any(c[1]>.2 for c in a['applied_command_samples']), 'manual W was not applied after hold'
    (out/'result.json').write_text(json.dumps(dict(log=str(log),
        attempts=a['finished_attempts'],physics=a['physics_evaluation'],window_closed_only_after_esc=True),indent=2)+'\n')
    print('Interactive finish stayed open; manual control, T retry and explicit Esc all PASS')
finally:
    if p.poll() is None:p.terminate();p.wait(timeout=10)
