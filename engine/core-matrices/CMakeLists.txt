# sto-build-core-matrices: S, T, V_ne, H_core and the dipole integrals on the GPU (atomic
# grids, sums as cuBLAS DGEMMs), with exact same-centre and two-centre S/T on the
# host.

add_library(sto_core_host STATIC
  src/angular.cpp
  src/gauss_legendre.cpp
  src/grid_math.cpp
  src/spherical_harmonics.cpp
  src/config.cpp
  src/plan.cpp
  src/quadrature.cpp
  src/same_center.cpp
  src/two_center.cpp
  src/builder.cpp
  src/hdf5_writer.cpp
)
target_include_directories(sto_core_host PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(sto_core_host PUBLIC nlohmann_json::nlohmann_json ${QE_STO_HDF5})
target_compile_options(sto_core_host PRIVATE -Wall -Wextra)
set_target_properties(sto_core_host PROPERTIES CXX_STANDARD 20)

if(QE_STO_CUDA)
  add_library(sto_core STATIC src/gpu_builder_cuda.cu)
  target_link_libraries(sto_core PUBLIC sto_core_host CUDA::cublas CUDA::cudart)
  set_target_properties(sto_core PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

  add_executable(sto-build-core-matrices src/main.cpp)
  target_link_libraries(sto-build-core-matrices PRIVATE sto_core)
  install(TARGETS sto-build-core-matrices RUNTIME DESTINATION bin)
endif()

if(QE_STO_TESTS)
  add_subdirectory(tests)
endif()
