#!/usr/bin/env bash
set -euo pipefail
unset LD_LIBRARY_PATH
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
profile=office_camera_coverage.json
if [[ ${1:-} == --fast ]]; then
    profile=office_camera_fast.json
    shift
fi
exec bash "$root/start_mapping.sh" --explore --exploration-config "$root/exploration/$profile" "$@"
