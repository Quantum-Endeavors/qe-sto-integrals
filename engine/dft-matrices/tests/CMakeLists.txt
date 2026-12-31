# sto_dft tests, on the host engine: matrices and energies of all functionals against PySCF in the same
# Gaussian basis, on the same grid and with the same integrals (make_reference.py writes the file).

add_executable(test_gaussian_reference test_gaussian_reference.cpp)
target_link_libraries(test_gaussian_reference PRIVATE sto_dft)
set(reference ${CMAKE_CURRENT_SOURCE_DIR}/data/water_gaussian_reference.h5)
add_test(NAME dft.gaussian_reference.host COMMAND test_gaussian_reference ${reference} host)

add_executable(test_slater_grid test_slater_grid.cpp)
target_link_libraries(test_slater_grid PRIVATE sto_dft)
add_test(NAME dft.slater_grid.host COMMAND test_slater_grid host)

add_executable(test_coulomb_partition test_coulomb_partition.cpp)
target_link_libraries(test_coulomb_partition PRIVATE sto_dft OpenMP::OpenMP_CXX)
add_test(NAME dft.coulomb_partition COMMAND test_coulomb_partition)

add_executable(test_forces test_forces.cpp)
target_link_libraries(test_forces PRIVATE sto_dft)
add_test(NAME dft.forces.host COMMAND test_forces host ${reference})

add_executable(test_x2c test_x2c.cpp)
target_link_libraries(test_x2c PRIVATE sto_dft OpenMP::OpenMP_CXX)
add_test(NAME dft.x2c.host COMMAND test_x2c host)

add_executable(test_host_threads test_host_threads.cpp)
target_link_libraries(test_host_threads PRIVATE sto_dft OpenMP::OpenMP_CXX BLAS::BLAS)
add_test(NAME dft.host_threads COMMAND test_host_threads)
set_tests_properties(dft.host_threads PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=512")

add_executable(measure_exchange_forces measure_exchange_forces.cpp) # not a test; run by hand
target_link_libraries(measure_exchange_forces PRIVATE sto_dft)

add_executable(test_matrix_store test_matrix_store.cpp)
target_link_libraries(test_matrix_store PRIVATE sto_dft)
add_test(NAME dft.matrix_store.host COMMAND test_matrix_store host ${CMAKE_CURRENT_BINARY_DIR})

if(QE_STO_CUDA)
  add_test(NAME dft.gaussian_reference.cuda COMMAND test_gaussian_reference ${reference} cuda)
  add_test(NAME dft.gaussian_reference.stream COMMAND test_gaussian_reference ${reference} cuda stream)
  add_test(NAME dft.slater_grid.cuda COMMAND test_slater_grid cuda)
  add_test(NAME dft.forces.cuda COMMAND test_forces cuda ${reference})
  add_test(NAME dft.x2c.cuda COMMAND test_x2c cuda)
  add_test(NAME dft.matrix_store.cuda COMMAND test_matrix_store cuda ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(dft.gaussian_reference.cuda dft.gaussian_reference.stream dft.slater_grid.cuda dft.forces.cuda dft.x2c.cuda dft.matrix_store.cuda
    PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu)
  install(TARGETS measure_exchange_forces RUNTIME DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/qe-sto-integrals/selftest)
  qe_sto_selftest(dft.gaussian_reference.cuda test_gaussian_reference ${reference} cuda)
  qe_sto_selftest(dft.gaussian_reference.stream test_gaussian_reference ${reference} cuda stream)
  qe_sto_selftest(dft.slater_grid.cuda test_slater_grid cuda)
  qe_sto_selftest(dft.forces.cuda test_forces cuda ${reference})
  qe_sto_selftest(dft.x2c.cuda test_x2c cuda)
  qe_sto_selftest(dft.matrix_store.cuda test_matrix_store cuda /tmp)
endif()
