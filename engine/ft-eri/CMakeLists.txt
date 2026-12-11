# ft_eri: canonical pair-cache generation on the GPU fused with the contraction (../eri), the
# exact passes and the momentum tails. Nothing is written to disk but the packed ERIs.

# Host side: plan parsing + definition hash, analytic rotations, the global and canonical
# layouts, the in-memory PairCache assembly and the rational-Filon tail rule.
add_library(ft_eri_host STATIC
  src/plan.cpp
  src/wigner.cpp
  src/math.cpp
  src/layout.cpp
  src/cache_assembly.cpp
  src/tail_rule.cpp
  src/tail_samples.cpp
)
target_include_directories(ft_eri_host PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ft_eri_host PUBLIC fourier_sto)
target_compile_options(ft_eri_host PRIVATE -Wall -Wextra -Wpedantic)

add_executable(ft_plan_hash tools/ft_plan_hash.cpp)
target_link_libraries(ft_plan_hash PRIVATE ft_eri_host)

if(QE_STO_CUDA)
  # Device side: payload generation and on-demand rotation records.
  add_library(ft_eri_cuda STATIC
    src/cuda/generator.cu
    src/cuda/rotation_source.cu
    src/cuda/moments.cu
  )
  target_link_libraries(ft_eri_cuda PUBLIC ft_eri_host fourier_sto_cuda fourier_sto cudax CUDA::cublas CUDA::cudart)
  target_compile_options(ft_eri_cuda PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra;--expt-relaxed-constexpr>")

  add_executable(ft_eri src/main.cpp)
  target_link_libraries(ft_eri PRIVATE ft_eri_cuda fourier_sto_cuda fourier_sto cudax ft_tail)
  target_compile_definitions(ft_eri PRIVATE ERI_HAVE_CUDA)
  install(TARGETS ft_eri RUNTIME DESTINATION bin)
endif()

if(QE_STO_TESTS)
  add_subdirectory(tests)
endif()
