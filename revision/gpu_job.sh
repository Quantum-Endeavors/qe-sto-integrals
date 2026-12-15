#!/bin/bash
# IJQC revision runs on a rented GPU. Started by revision/onstart.sh on a Vast.ai instance; every step's
# output is committed to the ijqc-revision branch (revision/results/<RUN>/), with status.log as progress.
set -uo pipefail
RUN=${RUN:-run2}
JOB=${JOB:-validation}   # validation (run1/run2), figure (Figure 1), memory, core (core-matrix panels), rhf
REPO=$(cd "$(dirname "$0")/.." && pwd)
OUT=$REPO/revision/results/$RUN
W=/workspace/ijqc
mkdir -p "$OUT" "$W"
export PATH=$W/venv/bin:/opt/qe-sto-integrals/bin:/usr/local/cuda/bin:$PATH

push() {
    (cd "$REPO" && git add -A revision/results && git commit -qm "revision results ($RUN): $1" \
        && for i in 1 2 3 4; do git pull -q --rebase origin ijqc-revision && git push -q origin HEAD:ijqc-revision && break; sleep $((i * 5)); done) \
        >> "$OUT/git.log" 2>&1 || true
}
status() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/status.log"; push "$*"; }
step() {  # step NAME CMD...: run, log to $OUT/NAME.log, record ok/failed
    local name=$1; shift
    local t0=$SECONDS
    if "$@" > "$OUT/$name.log" 2>&1; then status "ok $name ($((SECONDS - t0)) s)"; return 0
    else status "FAILED $name ($((SECONDS - t0)) s), see $name.log"; return 1; fi
}

status "started on $(hostname)"
{ nvidia-smi; nvcc --version; gcc --version | head -1; cmake --version | head -1; cat /etc/os-release | head -2; nproc; free -g; df -h /workspace; } > "$OUT/machine.txt" 2>&1
push "machine info"

deps() {
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -q && apt-get install -y -q --no-install-recommends git ninja-build zlib1g-dev nlohmann-json3-dev \
        libopenblas-dev python3-venv python3-dev curl ca-certificates g++-13 || apt-get install -y -q --no-install-recommends \
        git ninja-build zlib1g-dev nlohmann-json3-dev libopenblas-dev python3-venv python3-dev curl ca-certificates
    python3 -m venv "$W/venv" && "$W/venv/bin/pip" install -q --upgrade pip "cmake>=3.28" ninja numpy h5py pyscf==2.15.1 scipy
    if [ ! -f /opt/hdf5/lib/libhdf5_cpp.so ]; then
        curl -fsSL -o /tmp/hdf5.tar.gz https://github.com/HDFGroup/hdf5/releases/download/2.0.0/hdf5-2.0.0.tar.gz \
        && echo "f4c2edc5668fb846627182708dbe1e16c60c467e63177a75b0b9f12c19d7efed  /tmp/hdf5.tar.gz" | sha256sum -c - \
        && mkdir -p /tmp/hdf5 && tar xzf /tmp/hdf5.tar.gz -C /tmp/hdf5 --strip-components=2 \
        && cmake -S /tmp/hdf5 -B /tmp/hdf5/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/hdf5 \
            -DHDF5_BUILD_CPP_LIB=ON -DBUILD_TESTING=OFF -DHDF5_BUILD_EXAMPLES=OFF -DHDF5_BUILD_TOOLS=OFF \
            -DHDF5_BUILD_FORTRAN=OFF -DHDF5_BUILD_JAVA=OFF -DHDF5_ENABLE_ZLIB_SUPPORT=ON \
        && cmake --build /tmp/hdf5/build && cmake --install /tmp/hdf5/build
    fi
}
build() {
    local cxx=g++; command -v g++-13 > /dev/null && cxx=g++-13
    cmake -S "$REPO" -B "$W/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/hdf5 \
        -DCMAKE_CXX_COMPILER=$cxx -DCMAKE_CUDA_HOST_COMPILER=$cxx -DCMAKE_CUDA_ARCHITECTURES=70 \
        -DCMAKE_INSTALL_PREFIX=/opt/qe-sto-integrals \
    && cmake --build "$W/build" && cmake --install "$W/build" \
    && "$W/venv/bin/pip" install -q "$REPO/python"
}
data() {  # the shipped tables plus L22/L26/L30 for the lmax sweep
    mkdir -p "$W/data/legendre" "$W/data/taylor-tail" \
    && cp "$REPO"/data/legendre/*.h5 "$W/data/legendre/" \
    && gunzip -c "$REPO/data/taylor-tail/tail_tables_v1.bin.gz" > "$W/data/taylor-tail/tail_tables_v1.bin" \
    || return 1
    [ "$JOB" != validation ] && return 0
    for L in 22 26 30; do python "$REPO/tools/tables/generate_legendre_coefficients.py" $L \
           -o "$W/data/legendre/legendre_coefficients_L$L.h5" --overwrite || return 1; done
}
export LD_LIBRARY_PATH=/opt/hdf5/lib:${LD_LIBRARY_PATH:-}
export QE_STO_DATA_DIR=$W/data
cd "$REPO/revision"

step deps deps || exit 1
step build build || exit 1
step data data || exit 1
if [ "$JOB" = rhf ]; then
    # Ethylene oxide with the default options (64 core-matrix panels since e517706): integrals and RHF, timed
    for g in eo_dzp_eq eo_dzp_stretched; do
        step "run_$g" bash -c "qe-sto-integrals run inputs/$g.json -o '$W/$g.h5' > '$OUT/$g.run.json'"
        step "rhf_$g" python -c "import json,common; print(json.dumps(common.rhf('$W/$g.h5'), indent=1))"
    done
    status "done"
    exit 0
fi
if [ "$JOB" = core ]; then
    # RHF energies of ethylene oxide against the core-matrix radial panels (16 was the default before e517706)
    step core_panels bash -c "python core_panels.py '$W/core/core_panels.json' inputs/eo_dzp_eq.json inputs/eo_dzp_stretched.json; rc=\$?; cp '$W/core/core_panels.json' '$OUT/'; exit \$rc"
    status "done"
    exit 0
fi
if [ "$JOB" = memory ]; then
    # Device memory: ft_eri's own breakdown (kept in run.json as timing.eri_report) and the peak of
    # nvidia-smi's memory.used, sampled every 100 ms over each whole run (includes the CUDA context).
    python make_figure_inputs.py "$W/figure_inputs" > "$OUT/figure_inputs.txt" 2>&1
    mkdir -p "$W/mem"
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits > "$OUT/idle_memory.txt"
    for m in ethylene_oxide_dzp alkane_C8H18_dzp caffeine_dzp; do
        # sample outside the repository: a file growing in $OUT would make every push's rebase refuse
        nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 100 > "$W/mem/$m.memory.csv" &
        SMI=$!
        timeout 40m qe-sto-integrals run "$W/figure_inputs/$m.json" -o "$W/mem/$m.h5" > "$W/mem/$m.run.json" 2> "$W/mem/$m.log"
        rc=$?
        kill $SMI 2>/dev/null; wait $SMI 2>/dev/null
        cp "$W/mem/$m.memory.csv" "$W/mem/$m.run.json" "$W/mem/$m.log" "$OUT/"
        rm -f "$W/mem/$m.h5"
        echo "$m rc=$rc peak_used_MiB $(cut -d, -f2 "$OUT/$m.memory.csv" | sort -n | tail -1)" >> "$OUT/peaks.txt"
        status "$m rc=$rc"
    done
    status "done"
    exit 0
fi
if [ "$JOB" = figure ]; then
    # Runtime series: each molecule once, integrals written to local disk (not committed), timings committed.
    python make_figure_inputs.py "$W/figure_inputs" > "$OUT/figure_inputs.txt" 2>&1
    mkdir -p "$W/fig"
    for m in water_dzp alkane_C1H4_dzp alkane_C2H6_dzp ethylene_oxide_dzp alkane_C4H10_dzp benzene_dzp \
             alkane_C6H14_dzp alkane_C8H18_dzp caffeine_dzp; do
        step "fig_$m" bash -c "timeout 40m qe-sto-integrals run '$W/figure_inputs/$m.json' -o '$W/fig/$m.h5' > '$OUT/$m.run.json'"
        rm -f "$W/fig/$m.h5"
    done
    status "done"
    exit 0
fi
mkdir -p "$W/selftest"
step selftest qe-sto-integrals selftest --work-dir "$W/selftest"
# Table 1 functions (zeta = 1 on x = 0..3 bohr): real-harmonic ERIs, converted to complex m afterwards
step table1 bash -c "qe-sto-integrals run inputs/table1_zeta1.json -o '$OUT/table1_zeta1.h5' > '$OUT/table1_zeta1.json'"
for g in eo_dzp_eq eo_dzp_stretched; do
    step "run_$g" bash -c "qe-sto-integrals run inputs/$g.json -o '$OUT/$g.h5' > '$OUT/$g.run.json'"
    step "rhf_$g" python -c "import json,common; print(json.dumps(common.rhf('$OUT/$g.h5'), indent=1))"
    step "validate_$g" bash -c "qe-sto-integrals validate '$OUT/$g.h5' --blocks 200 --min-centres 4 > '$OUT/$g.validate.json'"
    step "sample_$g" python sample4c.py "$OUT/$g.h5" "$OUT/$g.sample.json"
done
step sweep bash -c "python sweep.py inputs/eo_dzp_eq.json '$W/sweep'; rc=\$?; cp '$W/sweep/sweep.json' '$OUT/sweep.json'; exit \$rc"
status "done"
