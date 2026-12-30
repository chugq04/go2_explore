#!/usr/bin/env bash
# Re-evaluate the archived runs without launching ROS or commanding motion.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sim="${SIM_PY:-$HOME/miniconda3/envs/unitree-rl/bin/python}"
runs=(mapping_output/20261229_{215848_374295,220841_608266,221718_879112,222055_416565,222523_183061,223114_417855,223510_942360,223610_751424,224535_565732,225310_762830})
"$sim" -B tests/camera_reference.py "${runs[@]}"
/usr/bin/python3 -B tests/flow_study.py "${runs[@]}"
