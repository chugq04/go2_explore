#!/usr/bin/env bash
# Offline evaluation of the archived runs. No ROS graph, no motion.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sim="${SIM_PY:-$HOME/miniconda3/envs/unitree-rl/bin/python}"
runs=(mapping_output/20261229_{211931_145517,212605_260706,213556_507876,214104_009451,214518_836088,215021_547442,215435_642267,215848_374295})
mkdir -p tests/camera_audit_results/{route,narrow}
/usr/bin/python3 -B - "${runs[@]:2}" <<'PY'
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json, sys

archives = ('pilot', 'bypass', 'progress', 'paired', 'paired', 'roof')
for run, name in zip(map(Path, sys.argv[1:]), archives, strict=True):
    manifest = json.loads((run / 'launch.json').read_text())['source_hashes']
    with ZipFile(Path('tests/camera_audit_results/route') / (name + '_sources.zip')) as z:
        actual = {key: sha256(z.read(key)).hexdigest() for key in z.namelist()}
        if len(z.namelist()) != len(manifest) or actual != manifest:
            raise ValueError(f'Archived sources differ from {run} launch manifest')
    print(run.name, name, len(manifest), 'source hashes verified')
PY
"$sim" -B tests/camera_reference.py "${runs[@]}"
/usr/bin/python3 -B tests/visual_route_study.py "${runs[@]}" --replay "${runs[2]}" --turns "${runs[5]}"
/usr/bin/python3 -B tests/compare_visual_sweeps.py "${runs[0]}" "${runs[6]}" "${runs[5]}" "${runs[7]}"
/usr/bin/python3 -B tests/preview_visual_route.py "${runs[@]}"
/usr/bin/python3 -B tests/preview_visual_route.py "${runs[2]}" --escape-at 92
/usr/bin/python3 -B tests/plot_camera_corridors.py "${runs[@]}"
/usr/bin/python3 -B - "${runs[5]}" "${runs[7]}" <<'PY'
from pathlib import Path
import sys
from tests import narrow_map_check as gate

gate.OUT = gate.ROOT / 'tests/camera_audit_results/narrow'
for folder in sys.argv[1:]:
    gate.audit(Path(folder).name)
PY
