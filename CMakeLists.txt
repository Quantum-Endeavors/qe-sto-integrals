cmake_minimum_required(VERSION 3.28)

# The architectures must be set before project(): enabling CUDA puts CMake's own default (52)
# into the cache, after which the kernels would ship as compute_52 PTX for the driver to JIT.
# 70 V100, 80 A100, 90 H100.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 70 80 90)
endif()

project(qe_sto_integrals VERSION 1.1.0 LANGUAGES CXX)

# QE_STO_CUDA=OFF builds only the host libraries and the host-side tests (no CUDA toolkit
# needed). The programs themselves (ft_eri, sto-build-core-matrices, gto-eri-gpu) need CUDA.
option(QE_STO_CUDA "Build the GPU programs (needs the CUDA toolkit)" ON)
option(QE_STO_TESTS "Build the tests" ON)
option(QE_STO_DFT "Build the Kohn-Sham matrix builder (needs Libxc 7)" ON)
# A local copy of Kokkos mdspan (the directory holding include/mdspan/mdspan.hpp); empty = fetch it.
set(QE_STO_MDSPAN_DIR "" CACHE PATH "Local Kokkos mdspan source tree (default: download it)")

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(QE_STO_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES OFF)
  find_package(CUDAToolkit 12 REQUIRED)
endif()

find_package(Threads REQUIRED)
# HDF5 >= 1.14 with its C++ API (ft_eri's output writer and the archive readers use H5Cpp).
find_package(HDF5 CONFIG REQUIRED)
if(TARGET hdf5_cpp-shared)
  set(QE_STO_HDF5 hdf5_cpp-shared hdf5-shared)
elseif(TARGET hdf5::hdf5_cpp-shared)
  set(QE_STO_HDF5 hdf5::hdf5_cpp-shared hdf5::hdf5-shared)
else()
  message(FATAL_ERROR "HDF5 was found without its C++ library (build HDF5 with HDF5_BUILD_CPP_LIB=ON)")
endif()
message(STATUS "qe-sto-integrals: HDF5 ${HDF5_VERSION}")
find_package(nlohmann_json 3 REQUIRED)
find_package(BLAS)

# std::mdspan for C++23 compilers that lack it (GCC < 15): Kokkos' reference implementation.
include(FetchContent)
set(MDSPAN_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(MDSPAN_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
set(MDSPAN_ENABLE_BENCHMARKS OFF CACHE BOOL "" FORCE)
if(QE_STO_MDSPAN_DIR)
  add_subdirectory(${QE_STO_MDSPAN_DIR} ${CMAKE_BINARY_DIR}/_deps/mdspan EXCLUDE_FROM_ALL)
else()
  # The `stable` branch head the first GPU-validated build used (2026-12-11).
  FetchContent_Declare(mdspan_impl
    GIT_REPOSITORY https://github.com/kokkos/mdspan.git
    GIT_TAG        fd7a1b843faffe510ed41ee5c79365c64e8ad581)
  FetchContent_MakeAvailable(mdspan_impl)
endif()
set(QE_STO_MDSPAN_COMPAT ${CMAKE_BINARY_DIR}/mdspan_compat)
file(WRITE ${QE_STO_MDSPAN_COMPAT}/mdspan "#pragma once\n#include <experimental/mdspan>\n")

set(QE_STO_DATA_DIR ${CMAKE_CURRENT_SOURCE_DIR}/data)
set(QE_STO_LEGENDRE_DIR ${QE_STO_DATA_DIR}/legendre)

if(QE_STO_TESTS)
  enable_testing()
endif()

include(GNUInstallDirs)
# GPU tests that are also installed, so `qe-sto-integrals selftest` can run them on the machine
# the image lands on. qe_sto_selftest(<name> <target> [args...]): an argument naming an existing
# file is installed next to the manifest and rewritten as @SELFTEST@/<name>/<file name>.
set(QE_STO_SELFTEST_DIR ${CMAKE_INSTALL_DATADIR}/qe-sto-integrals/selftest)
function(qe_sto_selftest name target)
  set(args "")
  foreach(arg IN LISTS ARGN)
    if(EXISTS "${arg}" AND NOT IS_DIRECTORY "${arg}")
      get_filename_component(base "${arg}" NAME)
      install(FILES "${arg}" DESTINATION ${QE_STO_SELFTEST_DIR}/${name})
      list(APPEND args "\"@SELFTEST@/${name}/${base}\"")
    else()
      list(APPEND args "\"${arg}\"")
    endif()
  endforeach()
  list(JOIN args ", " args)
  install(TARGETS ${target} RUNTIME DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/qe-sto-integrals/selftest)
  set_property(GLOBAL APPEND PROPERTY QE_STO_SELFTESTS
    "    {\"name\": \"${name}\", \"program\": \"${target}\", \"args\": [${args}]}")
endfunction()

add_subdirectory(engine/eri)
add_subdirectory(engine/core-matrices)
if(QE_STO_CUDA)
  add_subdirectory(engine/taylor-tail)
endif()
add_subdirectory(engine/ft-eri)
if(QE_STO_DFT)
  add_subdirectory(engine/dft-matrices)
endif()
add_subdirectory(reference/gto-eri-gpu)

get_property(selftests GLOBAL PROPERTY QE_STO_SELFTESTS)
list(JOIN selftests ",\n" selftests)
file(WRITE ${CMAKE_BINARY_DIR}/selftest_manifest.json
  "{\n  \"libexec\": \"${CMAKE_INSTALL_LIBEXECDIR}/qe-sto-integrals/selftest\",\n  \"tests\": [\n${selftests}\n  ]\n}\n")
install(DIRECTORY examples/ DESTINATION ${CMAKE_INSTALL_DATADIR}/qe-sto-integrals/examples FILES_MATCHING PATTERN "*.json" PATTERN "*.py")
install(FILES ${CMAKE_BINARY_DIR}/selftest_manifest.json DESTINATION ${QE_STO_SELFTEST_DIR} RENAME manifest.json)
