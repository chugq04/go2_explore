#!/usr/bin/env bash
# Launch one trial from a clean, independent checkout. Keep all files here.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
layout=${1:-office}
traffic=${2:-none}
budget=${3:-240}
mode=${4:-local}
stride=${5:-1}
display=${6:-gui}
observation=${7:-standard}
case "$layout" in office|islands|oblique) ;; *) exit 2 ;; esac
case "$traffic" in none|cross|block) ;; *) exit 2 ;; esac
case "$mode" in local|baseline) ;; *) exit 2 ;; esac
case "$stride" in 1|3|5) ;; *) exit 2 ;; esac
case "$display" in gui|headless) ;; *) exit 2 ;; esac
case "$observation" in standard|lateral) ;; *) exit 2 ;; esac
[[ "$budget" =~ ^[1-9][0-9]*$ && "$budget" -le 240 ]] || exit 2
git diff --quiet HEAD -- || { echo 'Commit or save tracked edits before recording a versioned trial.' >&2; exit 1; }
ref=$(git rev-parse HEAD)
export TMPDIR="$PWD/mapping_output" ROS_LOG_DIR="$PWD/mapping_output/ros_logs" ROS_HOME="$PWD/mapping_output/ros_logs"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset LD_LIBRARY_PATH PYTHONPATH PYTHONHOME
mkdir -p "$ROS_LOG_DIR"
args=(--fast --camera-route adaptive --sim-layout "$layout" --stride "$stride")
receipt_name=local_trial.json
if [[ "$display" == gui ]]; then
    args+=(--exit-on-finish)
    receipt_name=gui_trial.json
else
    args+=(--headless --no-rviz --unpaced)
fi
if [[ "$observation" == lateral ]]; then
    [[ "$mode" == local ]] || exit 2
    args+=(--lateral-observation)
fi
if [[ "$budget" != 240 ]]; then args+=(--duration "$budget"); fi
if [[ "$mode" == local ]]; then args+=(--local-navigation); fi
if [[ "$traffic" != none ]]; then args+=(--sim-traffic "$traffic"); fi
log=$(mktemp "$TMPDIR/local_XXXXXXXX.log")
export OFFICE_DOMAIN_ID=${OFFICE_DOMAIN_ID:-209}
printf 'revision=%s  domain=%s  log=%s\n' "$ref" "$OFFICE_DOMAIN_ID" "$log"
status=0
bash start_camera_coverage.sh "${args[@]}" 2>&1 | tee "$log" || status=$?
folder=$(sed -n 's/.* | logs: //p' "$log" | head -1)
[[ -n "$folder" && -f "$folder/exploration.json" ]] || exit 1
printf '%q ' bash start_camera_coverage.sh "${args[@]}" > "$folder/command.txt"
# Publish a complete receipt atomically. A reviewer scanning the worktrees
# while hashing is in progress must see a pending launch, never empty JSON.
receipt=$(mktemp "$folder/.local_trial_XXXXXXXX")
/usr/bin/python3 -B tests/local_trial.py "$folder" "$ref" --stride "$stride" > "$receipt"
mv -- "$receipt" "$folder/$receipt_name"
cat "$folder/$receipt_name"
exit "$status"
