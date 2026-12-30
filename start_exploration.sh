#!/bin/bash
# No hardware interfaces; all implementation and output remain in this project.
set -e
root="$(dirname "$(realpath -- "${BASH_SOURCE[0]}")")"
exec bash "$root/start_mapping.sh" --explore "$@"
