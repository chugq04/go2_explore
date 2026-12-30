#!/usr/bin/env bash
# Offline only. Evaluate all finished trials including failed returns.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$PWD/mapping_output" PYTHONDONTWRITEBYTECODE=1
sim="${SIM_PY:-$HOME/miniconda3/envs/unitree-rl/bin/python}"
runs=(
  mapping_output/20261229_215848_374295
  mapping_output/20261229_220841_608266
  mapping_output/20261229_225310_762830
  mapping_output/20261229_230517_090442
  mapping_output/20261229_230916_583928
  mapping_output/20261229_231309_886642
  mapping_output/20261229_231825_985578
  mapping_output/20261229_232248_660446
  mapping_output/20261229_232756_816155
  mapping_output/20261229_233139_555770
  mapping_output/20261229_233532_167180
  mapping_output/20261229_233911_940637
  mapping_output/20261229_234413_973498
  mapping_output/20261229_234718_945364
  mapping_output/20261229_235222_676285
  mapping_output/20261229_235302_493002
  mapping_output/20261229_235652_931621
  mapping_output/20261230_000046_742253
  mapping_output/20261230_000142_931049
  mapping_output/20261230_000252_438274
  mapping_output/20261230_000704_406788
  mapping_output/20261230_001009_505647
)
"$sim" -B tests/camera_reference.py "${runs[@]}"
/usr/bin/python3 -B tests/glide_study.py "${runs[@]}"
/usr/bin/python3 -B tests/glide_replay.py
/usr/bin/python3 -B tests/glide_portals.py --jobs 3 mapping_output/20261229_231309_886642 mapping_output/20261229_232756_816155 mapping_output/20261229_234413_973498 mapping_output/20261229_234718_945364 mapping_output/20261230_000704_406788 mapping_output/20261230_001009_505647
