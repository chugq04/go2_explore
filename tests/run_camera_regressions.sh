#!/usr/bin/env bash
# No ROS nodes, simulator processes, or network required.
set -eo pipefail
cd "$(dirname "$(realpath "$0")")/.."
sim="${SIM_PY:-$HOME/miniconda3/envs/unitree-rl/bin/python}"
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin
"$sim" -B -m unittest tests.test_camera_sensor tests.test_traffic tests.test_sim_layout tests.test_fast_control tests.test_cruise_control tests.test_profile_commands
source /opt/ros/humble/setup.bash
source lio_ws/install/local_setup.bash
/usr/bin/python3 -B -m unittest tests.test_stage1 tests.test_lateral tests.test_local_motion tests.test_local_route tests.test_spline tests.test_camera_coverage tests.test_camera_gain tests.test_visual_route tests.test_curve tests.test_glide tests.test_residual_views tests.test_camera_mission \
    tests.test_camera_panel tests.test_camera_objective tests.test_camera_ros_mission tests.test_gap_views \
    tests.test_home_control tests.test_view_queue tests.test_home_field tests.test_return_route tests.test_mission_progress tests.test_window_route tests.test_row_route tests.test_adaptive_route \
    tests.test_closing_views tests.test_branch_views tests.test_forward_handoffs tests.test_corridor_sweeps tests.test_portals tests.test_async_selection \
    tests.test_domain_guard tests.test_view_coverage tests.test_envelope_map tests.test_voxel_outliers \
    exploration.test_boundary exploration.test_search exploration.test_planner exploration.test_coverage \
    exploration.test_prefetch exploration.test_guidance exploration.test_voxel
