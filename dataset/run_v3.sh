#!/bin/bash
# Dataset v3, end to end, on one machine with an NVIDIA GPU (README.md "Dataset v3").
#
#   bash run_v3.sh [work_dir]         # default /root/v3; resumable: rerun after an interruption
#
# Builds this repository's engine and gto-eri-gpu (needs the build tools of docs/building.md, e.g.
# the image quantumendeavors/eri-build-env), generates the clusters, computes the reference values
# with gto-eri-gpu and the engine's values with ft_eri, and packs them into one HDF5 file.
# Cluster counts can be changed with the N_* variables below; GPU_ARCH defaults to 70 (V100).
set -uo pipefail
WORK=${1:-/root/v3}
REPO=$(cd "$(dirname "$0")/.." && pwd)
GPU_ARCH=${GPU_ARCH:-70}
N_SYNTH=${N_SYNTH:-2000}       # synthetic shells over the envelope, 2 per centre, 3- and 4-centre
N_ABCD=${N_ABCD:-1000}         # synthetic, 3 shells per centre, four-centre entries only
N_REAL=${N_REAL:-600}          # QE-DZP-V2 shells on the small molecules (Li-Ca, F, noble gases)
N_HEAVY=${N_HEAVY:-600}        # QE-DZP-V2 shells of Na-Ca on QM7 tuples (element-substituted)
N_TIGHT=${N_TIGHT:-300}        # one centre with zeta 0.45 and 50
N_DIFFF=${N_DIFFF:-300}        # an f shell with zeta < 1 on every centre
mkdir -p "$WORK" && cd "$WORK"
exec >>"$WORK/run.log" 2>&1
step() { echo "=== $(date -u +%FT%TZ) $*"; }
export PATH=$PATH:/usr/local/cuda/bin
# the engine binaries link the HDF5/OpenBLAS they were built against (Homebrew on the dataset box)
[ -d /home/linuxbrew/.linuxbrew/lib ] && export LD_LIBRARY_PATH=/home/linuxbrew/.linuxbrew/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

step "machine"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
git -C "$REPO" rev-parse HEAD

if [ ! -x "$WORK/venv/bin/python" ]; then
  step "python"
  python3 -m venv "$WORK/venv" && "$WORK/venv/bin/pip" -q install numpy scipy h5py mpmath "$REPO/python" || exit 1
fi
PY="$WORK/venv/bin/python"

if [ ! -x "$WORK/engine/bin/ft_eri" ]; then
  step "build engine"
  cmake -S "$REPO" -B "$WORK/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/hdf5 \
        -DCMAKE_CUDA_ARCHITECTURES="$GPU_ARCH" >/dev/null && cmake --build "$WORK/build" >/dev/null \
    && cmake --install "$WORK/build" --prefix "$WORK/engine" >/dev/null || { echo "engine build failed"; exit 1; }
fi
export FT_ERI_BINARY="$WORK/engine/bin/ft_eri" QE_STO_DATA_DIR="$REPO/data"

# gto-eri-gpu is built and installed with the engine (reference/gto-eri-gpu is a subproject).
GTO="$WORK/engine/bin/gto-eri-gpu"
[ -f gpu_test.ok ] || { step "gto_eri_gpu_test"
  "$WORK/build/reference/gto-eri-gpu/gto_eri_gpu_test" | tail -5 && touch gpu_test.ok || { echo "gto_eri_gpu_test failed"; exit 1; }; }
[ -f high_n.ok ] || { step "check n - l = 3, 4 against exact one-centre values"
  "$PY" "$REPO/dataset/check_high_n.py" "$GTO" --gpu && touch high_n.ok || { echo "high-n check failed"; exit 1; }; }

if [ ! -f qm7.mat ]; then
  step "qm7"
  curl -fsSL -o qm7.mat http://quantum-machine.org/data/qm7.mat || exit 1
fi
echo "qm7.mat sha256 $(sha256sum qm7.mat | cut -c1-64)"

M="$REPO/dataset/make_clusters.py"
B="$REPO/basis-sets/qe-dzp-v2.json"
[ -f small_molecules.json ] || "$PY" "$REPO/dataset/small_molecules.py" -o small_molecules.json
gen() { local out=$1; shift; [ -f "$out" ] || { step "clusters $out"; "$PY" "$M" qm7.mat "$@" -o "$out.tmp" && mv "$out.tmp" "$out"; }; }
gen v3_synth.jsonl --extra small_molecules.json --envelope v3 --clusters "$N_SYNTH" --seed 301 --id-prefix s
gen v3_abcd.jsonl  --extra small_molecules.json --envelope v3 --clusters "$N_ABCD" --four-centre-fraction 1 \
                   --shells-per-centre 3 --min-centres 4 --seed 302 --id-prefix q
gen v3_real.jsonl  --extra small_molecules.json --no-qm7 --no-buckets --basis "$B" --shells-per-centre 3 \
                   --clusters "$N_REAL" --seed 303 --id-prefix r
gen v3_heavy.jsonl --no-buckets --basis "$B" --elements uniform --element-min 11 --shells-per-centre 3 \
                   --clusters "$N_HEAVY" --seed 304 --id-prefix h
gen v3_tight.jsonl --extra small_molecules.json --envelope v3 --edge tight-diffuse --clusters "$N_TIGHT" \
                   --seed 305 --id-prefix t
gen v3_difff.jsonl --extra small_molecules.json --envelope v3 --edge diffuse-f --clusters "$N_DIFFF" \
                   --seed 306 --id-prefix f

# Reference values (resumable: clusters with a .bin are skipped). Small sets first.
for s in real heavy tight difff synth abcd; do
  step "gto-eri-gpu $s"
  mc=3; [ $s = abcd ] && mc=4
  "$GTO" clusters "v3_$s.jsonl" -o "ref_$s" --streams 4 --min-centres $mc | tail -2
done

step "engine"
cat v3_real.jsonl v3_heavy.jsonl v3_tight.jsonl v3_difff.jsonl v3_synth.jsonl v3_abcd.jsonl > v3_all.jsonl
# exit 1 = some clusters failed (listed in engine_values/done.jsonl); 2 = the engine cannot run
"$PY" "$REPO/dataset/engine_compare.py" v3_all.jsonl ref_* -o engine_values --jobs 4
[ $? -le 1 ] || { step "engine comparison could not run; stopping"; exit 1; }

step "assemble"
"$PY" "$REPO/dataset/assemble.py" v3_all.jsonl ref_* --engine engine_values -o gto_eri_reference_v3.h5 \
  --attr dataset=v3 --attr engine_commit="$(git -C "$REPO" rev-parse HEAD)" \
  --attr qm7_sha256="$(sha256sum qm7.mat | cut -c1-64)"
"$PY" "$REPO/dataset/summary.py" gto_eri_reference_v3.h5 > summary_v3.txt
step "done"
