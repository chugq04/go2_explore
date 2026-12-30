"""Private-display GUI regression for manual takeover/resume; never run on :0.

Run with a fresh Xvfb: OFFICE_TEST_X11 must exactly match DISPLAY. Requires the
system's existing python-xlib and Pillow. Does not send keys to the real desktop.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
from Xlib import display, X, XK
from Xlib.ext import xtest
from PIL import ImageGrab

ROOT=Path(__file__).resolve().parents[1]
assert os.environ.get('OFFICE_TEST_X11')==os.environ.get('DISPLAY') and os.environ['DISPLAY']!=':0'
x=display.Display();assert not x.screen().root.query_tree().children
out=ROOT/'tests/desktop_results';out.mkdir(exist_ok=True)
env=os.environ.copy();env['OFFICE_DOMAIN_ID']='104'
p=subprocess.Popen(['bash','start_exploration.sh','--exit-on-finish','--duration','16','--exploration-config',
                    'exploration/office_assumptions.json'],cwd=str(ROOT),env=env,
                   stdout=subprocess.PIPE,text=True)
log=None;manual=False;resumed=False

def key(name,down=True):
    code=x.keysym_to_keycode(XK.string_to_keysym(name));assert code
    xtest.fake_input(x,X.KeyPress if down else X.KeyRelease,code);x.sync()

def tap(name):key(name);key(name,False)
def shot(name):ImageGrab.grab(xdisplay=os.environ['DISPLAY']).save(out/name)
def alarm(*_):raise TimeoutError('GUI integration exceeded 180 s')
signal.signal(signal.SIGALRM,alarm);signal.alarm(180)
try:
    for line in p.stdout:
        print(line.strip(),flush=True)
        if 'logs: ' in line:log=Path(line.strip().split('logs: ',1)[1])
        if 'Go2: READY' in line:
            win=next(w for w in x.screen().root.query_tree().children if 'Go2 |' in str(w.get_wm_name()))
            win.set_input_focus(X.RevertToParent,X.CurrentTime);x.sync()
            tap('t');key('w');manual=True
        if line.startswith('Explore '):
            t=float(line.split()[1][:-1])
            if manual and not resumed and t>8:
                key('w',False);tap('t');resumed=True
            if resumed and t>12:shot('exploration_rviz.png')
    assert p.wait()==0
    report=json.loads((log/'exploration.json').read_text())
    assert [e['mode'] for e in report['mode_events']]==['manual','automatic'],report['mode_events']
    assert not report['physics_evaluation']['contacts'] and not report['physics_evaluation']['fell']
    (out/'result.json').write_text(json.dumps({'log':str(log),'mode_events':report['mode_events'],
        'state':report['run_state'],'physics':report['physics_evaluation']},indent=2)+'\n')
finally:
    if p.poll() is None:p.terminate();p.wait(timeout=10)
