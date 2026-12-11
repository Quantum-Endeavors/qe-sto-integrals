#!/usr/bin/env bash
# GPU acceptance check for a source build: the GPU-labelled ctest tests, then the installed
# program's own selftest (examples run and validated against gto-eri-gpu, determinism).
#
#   tools/gpu_check.sh <build-dir>          (after cmake --build, cmake --install and pip install ./python)
set -uo pipefail
BUILD=${1:?build directory}
status=0
ctest --test-dir "$BUILD" -L gpu --output-on-failure || status=1
qe-sto-integrals selftest --full || status=1
[ $status -eq 0 ] && echo "GPU_CHECK ok" || echo "GPU_CHECK failed"
exit $status
