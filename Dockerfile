# qe-sto-integrals engine image: ft_eri, sto-build-core-matrices, gto-eri-gpu,
# sto-dft-matrices and the qe-sto-integrals driver. Build:  docker build -t qe-sto-integrals .
# Run (needs the NVIDIA container toolkit):
#   docker run --rm --gpus all -v "$PWD:/work" -w /work qe-sto-integrals run input.json -o result.h5
ARG CUDA_VERSION=12.6.3
ARG UBUNTU=ubuntu24.04

FROM nvidia/cuda:${CUDA_VERSION}-devel-${UBUNTU} AS build
ARG HDF5_VERSION=2.0.0
ARG HDF5_SHA256=f4c2edc5668fb846627182708dbe1e16c60c467e63177a75b0b9f12c19d7efed
ARG LIBXC_VERSION=7.1.2
ARG LIBXC_SHA256=c517ce61820ea8114664a4280b6a6bc74a4f22f1fd1ea4ddecd6df0caeeae4f4
ARG CUDA_ARCHITECTURES="70;80;90"
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git ninja-build cmake g++ zlib1g-dev nlohmann-json3-dev libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*
# HDF5 with its C++ API (Ubuntu's packages are older than the 1.14+ this needs).
RUN curl -fsSL -o /tmp/hdf5.tar.gz \
        https://github.com/HDFGroup/hdf5/releases/download/${HDF5_VERSION}/hdf5-${HDF5_VERSION}.tar.gz \
    && echo "${HDF5_SHA256}  /tmp/hdf5.tar.gz" | sha256sum -c - \
    && mkdir /tmp/hdf5 && tar xzf /tmp/hdf5.tar.gz -C /tmp/hdf5 --strip-components=2 \
    && cmake -S /tmp/hdf5 -B /tmp/hdf5/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/hdf5 \
        -DHDF5_BUILD_CPP_LIB=ON -DBUILD_TESTING=OFF -DHDF5_BUILD_EXAMPLES=OFF -DHDF5_BUILD_TOOLS=OFF \
        -DHDF5_BUILD_FORTRAN=OFF -DHDF5_BUILD_JAVA=OFF -DHDF5_ENABLE_ZLIB_SUPPORT=ON \
    && cmake --build /tmp/hdf5/build && cmake --install /tmp/hdf5/build && rm -rf /tmp/hdf5 /tmp/hdf5.tar.gz
# Libxc with its CUDA evaluator (first derivatives only) for sto-dft-matrices. Shared: MPL-2.0.
RUN curl -fsSL --retry 8 --retry-delay 20 -o /tmp/libxc.tar.gz \
        https://gitlab.com/libxc/libxc/-/archive/${LIBXC_VERSION}/libxc-${LIBXC_VERSION}.tar.gz \
    && echo "${LIBXC_SHA256}  /tmp/libxc.tar.gz" | sha256sum -c - \
    && mkdir /tmp/libxc && tar xzf /tmp/libxc.tar.gz -C /tmp/libxc --strip-components=1 \
    && cmake -S /tmp/libxc -B /tmp/libxc/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/libxc \
        -DCMAKE_INSTALL_LIBDIR=lib -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF -DMAXORDER=1 -DENABLE_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
    && cmake --build /tmp/libxc/build && cmake --install /tmp/libxc/build \
    && install -D -m 644 /tmp/libxc/COPYING /opt/libxc/COPYING && rm -rf /tmp/libxc /tmp/libxc.tar.gz
COPY . /src
RUN cmake -S /src -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=/opt/hdf5;/opt/libxc" \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" -DCMAKE_INSTALL_PREFIX=/opt/qe-sto-integrals \
    && cmake --build /build \
    && ctest --test-dir /build -LE gpu --output-on-failure \
    && cmake --install /build \
    && mkdir -p /opt/qe-sto-integrals/data/legendre /opt/qe-sto-integrals/data/taylor-tail \
    && cp /src/data/legendre/*.h5 /opt/qe-sto-integrals/data/legendre/ \
    && gunzip -c /src/data/taylor-tail/tail_tables_v1.bin.gz > /opt/qe-sto-integrals/data/taylor-tail/tail_tables_v1.bin \
    && echo "a7ea223f28c5051737498f634d283f5e16d8b95c4eb4ca7762ccf0c0f22f8529  /opt/qe-sto-integrals/data/taylor-tail/tail_tables_v1.bin" | sha256sum -c -

FROM nvidia/cuda:${CUDA_VERSION}-runtime-${UBUNTU}
RUN apt-get update && apt-get install -y --no-install-recommends \
        libopenblas0 libgomp1 zlib1g python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/hdf5/lib /opt/hdf5/lib
COPY --from=build /opt/libxc/lib /opt/libxc/lib
COPY --from=build /opt/libxc/COPYING /opt/libxc/COPYING
COPY --from=build /opt/qe-sto-integrals /opt/qe-sto-integrals
COPY python /tmp/python
RUN python3 -m venv /opt/qe-sto-integrals/venv \
    && /opt/qe-sto-integrals/venv/bin/pip install --no-cache-dir /tmp/python && rm -rf /tmp/python
ENV PATH=/opt/qe-sto-integrals/venv/bin:/opt/qe-sto-integrals/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/hdf5/lib:/opt/libxc/lib \
    QE_STO_DATA_DIR=/opt/qe-sto-integrals/data
LABEL org.opencontainers.image.source="https://github.com/Quantum-Endeavors/qe-sto-integrals" \
      org.opencontainers.image.licenses="Apache-2.0"
ENTRYPOINT ["qe-sto-integrals"]
CMD ["--help"]
