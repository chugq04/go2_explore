#!/usr/bin/env bash
# Isolated fixed-entry physical trial, not a mode of autonomous exploration.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=glfw
printf '%s\n' 'Fixed-entry IMU under-desk physical experiment. Not online autonomous exploration.'
exec "${SIM_PY:-/home/chudy/miniconda3/envs/unitree-rl/bin/python}" -B "$root/tests/narrow_visual_servo.py" --viewer
