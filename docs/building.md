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
(OpenBLAS), Libxc 7 (below), and network access at configure time for Kokkos mdspan (or `-DQE_STO_MDSPAN_DIR=`).

```sh
cmake -S . -B build -G Ninja "-DCMAKE_PREFIX_PATH=/opt/hdf5;/opt/libxc" -DCMAKE_CUDA_ARCHITECTURES="70;80;90"
cmake --build build
ctest --test-dir build                 # -LE gpu on a machine without a GPU
cmake --install build --prefix /opt/qe-sto-integrals
pip install ./python
export QE_STO_DATA_DIR=$PWD/data       # Legendre tables and Taylor-tail tables
qe-sto-integrals selftest              # on the GPU machine: unit tests, examples, determinism
qe-sto-integrals run input.json -o result.h5
```

`-DQE_STO_CUDA=OFF` builds only the host libraries and their tests (no CUDA toolkit needed).

The Kohn-Sham matrices (`kohn-sham-matrices.md`) need [Libxc](https://gitlab.com/libxc/libxc) 7 with its CMake package
files, and for the GPU build with its CUDA evaluator. `-DQE_STO_DFT=OFF` leaves them out, and Libxc with them.

```sh
cmake -S libxc -B libxc/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/libxc -DBUILD_SHARED_LIBS=ON \
      -DBUILD_TESTING=OFF -DMAXORDER=1 -DENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="70;80;90"
cmake --build libxc/build && cmake --install libxc/build
export LD_LIBRARY_PATH=/opt/hdf5/lib:/opt/libxc/lib
```

(Leave out the two CUDA options for a host-only build.)

## Hardware

Any NVIDIA GPU with compute capability 7.0+ and good FP64 throughput (V100, A100, H100). The image
carries code for compute capabilities 7.0, 8.0 and 9.0. `selftest --full` has passed on a V100-SXM2
32 GB, an A100-SXM4 40 GB and an H100 PCIe 80 GB; the 260-function caffeine example takes 220 s,
81 s and 53 s on them respectively (the A100/H100 runs had the faster result writer).

Memory:

- the packed ERI tensor is `8 · M(M+1)/2` bytes (`M = N(N+1)/2`): N = 300 → 16 GB, N = 493 → 59 GB.
  If it does not fit on the GPU it accumulates in host RAM, which then needs ~1.25× the tensor.
- the contraction's task matrices always stay on the GPU and scale with the functions on the
  largest atom times N.
- disk: the tensor once, in the result file, which `ft_eri` writes directly through the file cache
  (`run --long-range`: twice, for the two kinds of ERIs).
