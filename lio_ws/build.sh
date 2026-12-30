#!/bin/bash
# Only affects this process tree. Avoid Conda's Python, libexpat and CMake paths.
set -e
ws="$(dirname "$(realpath -- "${BASH_SOURCE[0]}")")"
mkdir -p "$ws/.home" "$ws/.tmp"
exec /usr/bin/env -i PATH=/usr/bin:/bin LANG=C.UTF-8 HOME="$ws/.home" TMPDIR="$ws/.tmp" \
    PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MAKEFLAGS=-j2 CMAKE_BUILD_PARALLEL_LEVEL=2 \
    /bin/bash --noprofile --norc -ec '
  cd "$1"
  source /opt/ros/humble/setup.bash
  exec /usr/bin/colcon build --base-paths src --packages-up-to fast_lio --executor sequential \
    --event-handlers console_direct+ --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3 \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
' lio-build "$ws"
