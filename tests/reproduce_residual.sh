#!/usr/bin/env bash
# Offline only. Rebuild the independent stratum masks and verify each archive.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$PWD/mapping_output" PYTHONDONTWRITEBYTECODE=1
sim="${SIM_PY:-$HOME/miniconda3/envs/unitree-rl/bin/python}"
dest=tests/camera_audit_results/residual
runs=(
  mapping_output/20261230_000704_406788
  mapping_output/20261230_001009_505647
  "$dest/window/20261230_002715_112236"
  mapping_output/20261230_003655_914120
  mapping_output/20261230_004034_498910
  mapping_output/20261230_004450_214661
  mapping_output/20261230_004804_145055
  mapping_output/20261230_005201_438827
  mapping_output/20261230_005557_088905
  mapping_output/20261230_010059_392361
  mapping_output/20261230_010412_670009
)
"$sim" -B tests/camera_reference.py "${runs[@]}" > "$dest/reference.log"
/usr/bin/python3 -B tests/residual_study.py "${runs[@]}" | tee "$dest/summary.log"
/usr/bin/python3 -B tests/glide_portals.py --jobs 2 --output "$dest" "${runs[@]: -2}" > "$dest/portals.log"
