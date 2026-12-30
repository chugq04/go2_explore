#!/usr/bin/env bash
# Sensor-view exploration: no truth map, no hardware connection.
# Literal volume UNKNOWN is retained; opaque object interiors are not called seen.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$root/start_mapping.sh" --explore \
  --exploration-config "$root/exploration/office_view_coverage.json" "$@"
