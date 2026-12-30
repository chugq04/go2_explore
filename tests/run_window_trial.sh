#!/usr/bin/env bash
# Run one paced GUI experiment in its own local DDS domain.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
unset LD_LIBRARY_PATH PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export ROS_LOG_DIR="$PWD/mapping_output/ros_logs" ROS_HOME="$PWD/mapping_output/ros_logs"
export TMPDIR="$PWD/mapping_output"
mkdir -p "$ROS_LOG_DIR" tests/camera_audit_results/glide
log=$(mktemp "$TMPDIR/window_XXXXXXXX.log")
echo "Window log $log"
route=${1:-rows}
case "$route" in
    rows|glide) ;;
    *) echo "Usage: bash tests/run_window_trial.sh [rows|glide]" >&2; exit 2 ;;
esac
bash start_camera_coverage.sh --fast --camera-route "$route" --exit-on-finish |& tee "$log"
/usr/bin/python3 -B - "$log" "$route" <<'PY'
import hashlib,json,sys,zipfile
from pathlib import Path

log=Path(sys.argv[1])
p=Path(next(s.split('logs: ',1)[1] for s in log.read_text().splitlines() if ' | logs: ' in s))
launch=json.loads((p/'launch.json').read_text())
assert bool(launch['config'].get('row_sweeps'))==(sys.argv[2]=='rows')
files={k:Path(k).read_bytes() for k in launch['source_hashes']}
if launch['hardware_connection'] or launch['config']['camera_route']!='glide':
    raise RuntimeError('Expected simulated glide')
if any(hashlib.sha256(data).hexdigest()!=launch['source_hashes'][name] for name,data in files.items()):
    raise RuntimeError('Source changed during the experiment')
target=Path('tests/camera_audit_results/glide')/(p.name+'_sources.zip')
with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
    for name,data in files.items():
        z.writestr(name,data)
report=json.loads((p/'exploration.json').read_text())
print('Trial',p.name,report['run_state'],report['return_home']['trigger'])
receipt=report.get('physics_evaluation')
if not receipt or not receipt['performance']['render_p95_ms'] or 'OpenGl version' not in (p/'rviz.log').read_text():
    raise RuntimeError('Incomplete window or physics receipt')
print('Physical evaluation',receipt)
PY
