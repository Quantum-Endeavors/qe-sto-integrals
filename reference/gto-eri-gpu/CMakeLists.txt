# gto-eri-gpu: the independent reference engine (STOs expanded in Gaussians, McMurchie-Davidson
# integrals), one shell quartet at a time on the GPU. See README.md.

add_library(gto_expansion STATIC src/gto_expansion.cpp)
target_include_directories(gto_expansion PUBLIC src)
target_compile_options(gto_expansion PRIVATE -Wall -Wextra)

if(QE_STO_CUDA)
  add_library(gto_eri_gpu_core STATIC src/engine.cu)
  target_include_directories(gto_eri_gpu_core PUBLIC src)
  target_link_libraries(gto_eri_gpu_core PUBLIC gto_expansion Threads::Threads CUDA::cudart)
  target_compile_options(gto_eri_gpu_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -lineinfo>)

  add_executable(gto-eri-gpu src/main.cpp)
  target_link_libraries(gto-eri-gpu PRIVATE gto_eri_gpu_core)
  install(TARGETS gto-eri-gpu RUNTIME DESTINATION bin)

  if(QE_STO_TESTS)
    add_executable(gto_eri_gpu_test tests/gpu_test.cpp)
    target_link_libraries(gto_eri_gpu_test PRIVATE gto_eri_gpu_core)
    add_test(NAME gto_eri_gpu.closed_forms COMMAND gto_eri_gpu_test)
    set_tests_properties(gto_eri_gpu.closed_forms PROPERTIES LABELS gpu)
    qe_sto_selftest(gto_eri_gpu.closed_forms gto_eri_gpu_test)
  endif()
endif()
