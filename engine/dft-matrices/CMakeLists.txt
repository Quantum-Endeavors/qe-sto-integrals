# sto_dft: Kohn-Sham matrices (J, exact exchange, V_xc) over Slater functions for one density at a
# time, and the program sto-dft-matrices. The host library is the reference implementation the GPU
# code is tested against; it shares the numerics of single points (basis, partition, VV10) with it.

find_package(Libxc 7 REQUIRED CONFIG)
find_package(OpenMP REQUIRED COMPONENTS CXX)
if(NOT BLAS_FOUND)
  message(FATAL_ERROR "QE_STO_DFT needs a BLAS with cblas.h (OpenBLAS)")
endif()

add_library(sto_dft STATIC
  src/basis.cpp
  src/grid.cpp
  src/functional.cpp
  src/coulomb_exchange_host.cpp
  src/coulomb_grid.cpp
  src/exchange_forces_host.cpp
  src/forces.cpp
  src/forces_host.cpp
  src/grid_potential_host.cpp
  src/host_threads.cpp
  src/matrix_builder.cpp
  src/matrix_store.cpp
  src/serve.cpp
  src/starting_density.cpp
  src/files.cpp
  src/x2c.cpp
)
target_include_directories(sto_dft PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(sto_dft PUBLIC fourier_sto sto_core_host nlohmann_json::nlohmann_json ${QE_STO_HDF5} PRIVATE Libxc::xc OpenMP::OpenMP_CXX BLAS::BLAS)
target_compile_options(sto_dft PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")

if(QE_STO_CUDA)
  if(NOT Libxc_ENABLE_CUDA)
    message(FATAL_ERROR "the GPU build needs a Libxc built with -DENABLE_CUDA=ON (docs/building.md)")
  endif()
  target_sources(sto_dft PRIVATE src/cuda/coulomb_exchange.cu src/cuda/coulomb_grid.cu src/cuda/exchange_forces.cu
                               src/cuda/forces.cu src/cuda/grid_potential.cu)
  target_compile_definitions(sto_dft PUBLIC STO_DFT_HAVE_CUDA)
  target_link_libraries(sto_dft PUBLIC cudax PRIVATE CUDA::cublas CUDA::cudart)
endif()

add_executable(sto-dft-matrices src/main.cpp)
target_link_libraries(sto-dft-matrices PRIVATE sto_dft)
target_compile_options(sto-dft-matrices PRIVATE -Wall -Wextra)
if(QE_STO_CUDA)
  install(TARGETS sto-dft-matrices RUNTIME DESTINATION bin)
endif()

if(QE_STO_TESTS)
  add_subdirectory(tests)
endif()
