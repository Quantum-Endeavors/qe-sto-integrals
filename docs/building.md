# Building and running

## Docker (recommended)

```sh
docker build -t qe-sto-integrals .
docker run --rm --gpus all -v "$PWD:/work" -w /work qe-sto-integrals check input.json
docker run --rm --gpus all -v "$PWD:/work" -w /work qe-sto-integrals run input.json -o result.h5
```

Build the image yourself as above; we do not publish it to a public registry.

## From source

Needs: CUDA 12.x (nvcc, cuBLAS), a C++23 compiler (GCC 13), CMake ≥ 3.28, HDF5 ≥ 1.14 **with its
C++ library** (`HDF5_BUILD_CPP_LIB=ON`; HDF5 2.0 is what CI uses), nlohmann_json, a BLAS
(OpenBLAS), and network access at configure time for Kokkos mdspan (or `-DQE_STO_MDSPAN_DIR=`).

```sh
cmake -S . -B build -G Ninja -DCMAKE_PREFIX_PATH=/opt/hdf5 -DCMAKE_CUDA_ARCHITECTURES="70;80;90"
cmake --build build
ctest --test-dir build                 # -LE gpu on a machine without a GPU
cmake --install build --prefix /opt/qe-sto-integrals
pip install ./python
export QE_STO_DATA_DIR=$PWD/data       # Legendre tables and Taylor-tail tables
qe-sto-integrals selftest              # on the GPU machine: unit tests, examples, determinism
qe-sto-integrals run input.json -o result.h5
```

`-DQE_STO_CUDA=OFF` builds only the host libraries and their tests (no CUDA toolkit needed).

## Hardware

Any NVIDIA GPU with compute capability 7.0+ and good FP64 throughput (V100, A100, H100). The image
carries code for compute capabilities 7.0, 8.0 and 9.0. `selftest --full` has passed on a V100-SXM2
32 GB, an A100-SXM4 40 GB and an H100 PCIe 80 GB; the 260-function caffeine example takes 220 s,
81 s and 53 s on them respectively (the A100/H100 runs had the faster result writer).

Memory:

- the packed ERI tensor is `8 · M(M+1)/2` bytes (`M = N(N+1)/2`): N = 300 → 16 GB, N = 493 → 59 GB.
  If it does not fit on the GPU it accumulates in host RAM, which then needs ~1.25× the tensor;
  the result writer also holds it once in host RAM.
- the contraction's task matrices always stay on the GPU and scale with the functions on the
  largest atom times N.
- disk: about 2× the tensor during a run (the engine's intermediate ERI file in the work
  directory, `--work-dir`, and the result file); 1× after.
