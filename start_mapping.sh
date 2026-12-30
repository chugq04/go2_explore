#!/bin/bash
# Only the simulation processes inherit this environment. Never start hardware drivers.
set -e
root="$(dirname "$(realpath -- "${BASH_SOURCE[0]}")")"
cd "$root"
export SIM_PY="${SIM_PY:-$HOME/miniconda3/envs/unitree-rl/bin/python}"
if [[ ! -x "$SIM_PY" ]]; then
  echo 'Set SIM_PY to the Python executable with MuJoCo 3.2.3 and NumPy.' >&2
  exit 1
fi
# Do not let a currently active Conda, robot ROS overlay or DDS profile leak into this job.
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH
unset ROS_DISTRO ROS_VERSION ROS_PYTHON_VERSION ROS_NAMESPACE ROS_MASTER_URI ROS_IP ROS_HOSTNAME
unset CYCLONEDDS_URI FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE ROS_DISCOVERY_SERVER
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID="${OFFICE_DOMAIN_ID:-91}" RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export MUJOCO_GL=glfw PYTHONUNBUFFERED=1
if [[ "${1:-}" == '--drive-only' ]]; then
  shift
  exec "$SIM_PY" -m mapping.drive "$@"
fi
if [[ ! "$ROS_DOMAIN_ID" =~ ^[0-9]{1,3}$ ]]; then echo 'Invalid OFFICE_DOMAIN_ID' >&2; exit 1; fi
mkdir -p "$root/mapping_output"
if [[ ! -r /opt/ros/humble/setup.bash ]]; then
  echo 'ROS 2 Humble not found; --drive-only runs just MuJoCo.' >&2
  exit 1
fi
if [[ ! -x lio_ws/install/fast_lio/lib/fast_lio/fastlio_mapping || ! -f lio_ws/install/local_setup.bash ]]; then
  bash lio_ws/build.sh
fi
source /opt/ros/humble/setup.bash
source "$root/lio_ws/install/local_setup.bash"
exec /usr/bin/python3 -m mapping.domain_guard "$@"
