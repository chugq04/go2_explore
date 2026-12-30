#!/usr/bin/env bash
# Rebuild offline reports without launching ROS or a controller.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$PWD/mapping_output" PYTHONDONTWRITEBYTECODE=1
sim="${SIM_PY:-$HOME/miniconda3/envs/unitree-rl/bin/python}"
dest=tests/camera_audit_results/window
runs=(
  mapping_output/20261230_142711_474429
  mapping_output/20261230_143755_480082
  mapping_output/20261230_144536_394811
  mapping_output/20261230_145121_430910
  mapping_output/20261230_145803_145357
  mapping_output/20261230_150811_431820
  mapping_output/20261230_151418_373596
  mapping_output/20261230_151916_655300
  mapping_output/20261230_152419_702403
  mapping_output/20261230_152801_350090
  mapping_output/20261230_153336_272292
  mapping_output/20261230_153442_253127
  mapping_output/20261230_153959_906566
)
"$sim" -B tests/camera_reference.py "$dest/baseline/20261230_141611_989142" "${runs[@]}" > "$dest/reference.log"
/usr/bin/python3 -B tests/window_replay.py > "$dest/replay.log"
/usr/bin/python3 -B tests/window_late.py "${runs[0]}" 226.5
/usr/bin/python3 -B tests/window_junction.py "${runs[1]}"
/usr/bin/python3 -B tests/window_pivot.py "${runs[2]}"
/usr/bin/python3 -B tests/window_geometry.py "${runs[@]}"
/usr/bin/python3 -B tests/window_stops.py "${runs[@]}" > "$dest/stops.log"
/usr/bin/python3 -B tests/window_row_replay.py "${runs[6]}" "${runs[7]}" "${runs[8]}" "${runs[10]}"
/usr/bin/python3 -B tests/window_study.py "${runs[@]}" | tee "$dest/summary.log"
/usr/bin/python3 -B tests/window_manual.py "${runs[3]}" > "$dest/manual.log"
/usr/bin/python3 -B tests/window_compare.py "${runs[3]}" "${runs[@]:4}"
# The frozen narrow transition audit requires a confirmed sensor boundary.
mapfile -t eligible < <(/usr/bin/python3 -B - "$dest/trials.json" <<'PY'
import json,sys
for row in json.load(open(sys.argv[1]))[1:]:
    if row['boundary']['trusted']:
        print('mapping_output/'+row['run'])
PY
)
/usr/bin/python3 -B tests/glide_portals.py --jobs 2 --output "$dest" "${eligible[@]}" > "$dest/portals.log"
/usr/bin/python3 -B tests/window_portals.py
