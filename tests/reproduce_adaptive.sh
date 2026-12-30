#!/usr/bin/env bash
# Replay the recorded runs offline. No ROS nodes or command publisher.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
unset LD_LIBRARY_PATH PYTHONPATH PYTHONHOME AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/mapping_output" ROS_LOG_DIR="$PWD/mapping_output/ros_logs"
export ROS_HOME="$ROS_LOG_DIR"
sim="${SIM_PY:-$HOME/miniconda3/envs/unitree-rl/bin/python}"
out=tests/camera_audit_results/adaptive
mkdir -p "$out" "$ROS_HOME"
historical=(
    mapping_output/20261230_153959_906566
    mapping_output/20261230_154800_919678
    mapping_output/20261230_161016_891156
    mapping_output/20261230_161301_780219
    mapping_output/20261230_161459_727788
    mapping_output/20261230_162103_648448
    mapping_output/20261230_162607_420689
    mapping_output/20261230_163103_079098
    mapping_output/20261230_163557_135345
    mapping_output/20261230_164042_213200
)
current=(
    mapping_output/20261230_164521_630747
    mapping_output/20261230_165000_266051
    mapping_output/20261230_165431_688800
)
# Extra archived runs can be audited alongside the original series.
"$sim" -B tests/adaptive_study.py "${historical[@]}" "${current[@]}" "$@"
/usr/bin/python3 -B tests/adaptive_ablation.py "${current[@]}"
bash tests/run_camera_regressions.sh 2>&1 | tee "$out/regressions.log"
