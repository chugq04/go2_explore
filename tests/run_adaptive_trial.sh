#!/usr/bin/env bash
# Real-time, isolated, simulated experiment. All windows close at terminal state.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
unset LD_LIBRARY_PATH PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export ROS_LOG_DIR="$PWD/mapping_output/ros_logs" ROS_HOME="$PWD/mapping_output/ros_logs"
export TMPDIR="$PWD/mapping_output"
dest=tests/camera_audit_results/adaptive
mkdir -p "$ROS_LOG_DIR" "$dest"
layout=${1:-office}
route=${2:-adaptive}
case "$layout" in office|islands|oblique) ;; *) exit 2 ;; esac
case "$route" in adaptive|glide|rows) ;; *) exit 2 ;; esac
log=$(mktemp "$TMPDIR/adaptive_XXXXXXXX.log")
echo "Window log $log"
bash start_camera_coverage.sh --fast --camera-route "$route" --sim-layout "$layout" --exit-on-finish |& tee "$log"
/usr/bin/python3 -B - "$log" "$layout" "$route" "$dest" <<'PY'
import hashlib,json,sys,zipfile
from pathlib import Path
log,layout,route,dest=sys.argv[1:]
p=Path(next(s.split('logs: ',1)[1] for s in Path(log).read_text().splitlines() if ' | logs: ' in s))
launch=json.loads((p/'launch.json').read_text())
cfg=launch['config']
assert 'sim_layout' not in cfg and 'layout' not in cfg
assert not launch['hardware_connection'] and cfg['camera_route']==('glide' if route=='rows' else route)
assert bool(cfg.get('row_sweeps'))==(route=='rows')
assert json.loads((p/'sim_layout.json').read_text())['layout']==layout
files={k:Path(k).read_bytes() for k in launch['source_hashes']}
if any(hashlib.sha256(data).hexdigest()!=launch['source_hashes'][name] for name,data in files.items()):
    raise RuntimeError('Source changed during experiment')
with zipfile.ZipFile(Path(dest)/(p.name+'_sources.zip'),'x',zipfile.ZIP_DEFLATED) as z:
    for name,data in files.items():
        z.writestr(name,data)
    for name in ('scene.xml','office.xml','run_office.py','mapping/sim_layout.py','exploration/office_camera_fast.json','tests/run_adaptive_trial.sh'):
        if name not in files:z.write(name)
    for name in ('launch.json','sim_layout.json'):
        z.write(p/name,name)
report=json.loads((p/'exploration.json').read_text())
print('Trial',p.name,report['run_state'],report.get('home_reached'))
receipt=report.get('physics_evaluation')
if not receipt or not receipt['performance']['render_p95_ms'] or 'OpenGl version' not in (p/'rviz.log').read_text():
    raise RuntimeError('Incomplete window or physics receipt')
print('Physical evaluation',receipt)
PY
