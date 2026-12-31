# ft-eri checks (plain executables with exit status).
#
# Host only (no GPU needed):
#   ft_eri.tail_rule      the infinite-tail rule's nodes and weights against the Python reference
#                         (tests/tailref, validated against mpmath) and internal identities.
#   ft_eri.small_k_transform the exact same-centre transform at small k against mpmath.
#   ft_eri.plan_hashes    the plan definition hash.
# GPU:
#   ft_eri.moments_*      the Bessel moment tables, per plan.
#   ft_eri.tail_samples_* the exact same-centre transforms and the refined-grid generation at the
#                         tail nodes, against a 40-digit mpmath table (data/tail_sto_reference.json).
#
# Study scripts, not registered as tests: run_tail_stress.py (two-centre tail plans against exact
# analytic values), tail_rotation_check.py, tail_generation_convergence.py.
#
# Every test plan uses made-up exponents (plans/, data/poles.json, data/tail_plans/).

set(FT_ERI_PLANS ${CMAKE_CURRENT_SOURCE_DIR}/plans)
set(FT_ERI_TEST_PLANS ${FT_ERI_PLANS}/water_dzp.json ${CMAKE_CURRENT_SOURCE_DIR}/data/poles.json)

add_executable(tail_rule_check tail_rule_check.cpp)
target_link_libraries(tail_rule_check PRIVATE ft_eri_host)
add_test(NAME ft_eri.tail_rule COMMAND tail_rule_check ${CMAKE_CURRENT_SOURCE_DIR}/data/tail_rule_reference.json)
qe_sto_selftest(ft_eri.tail_rule tail_rule_check ${CMAKE_CURRENT_SOURCE_DIR}/data/tail_rule_reference.json)

# The same-centre radial transform at small k (the long-range operator's band).
add_executable(small_k_transform_check small_k_transform_check.cpp)
target_link_libraries(small_k_transform_check PRIVATE ft_eri_host)
add_test(NAME ft_eri.small_k_transform COMMAND small_k_transform_check)
qe_sto_selftest(ft_eri.small_k_transform small_k_transform_check)

add_test(NAME ft_eri.plan_hashes COMMAND ft_plan_hash ${FT_ERI_TEST_PLANS})

if(QE_STO_CUDA)
  add_executable(moments_check moments_check.cpp)
  target_link_libraries(moments_check PRIVATE ft_eri_cuda)
  add_executable(tail_samples_check tail_samples_check.cpp)
  target_link_libraries(tail_samples_check PRIVATE ft_eri_cuda)

  foreach(plan IN LISTS FT_ERI_TEST_PLANS)
    get_filename_component(name ${plan} NAME_WE)
    add_test(NAME ft_eri.moments_${name} COMMAND moments_check ${plan})
    qe_sto_selftest(ft_eri.moments_${name} moments_check ${plan})
  endforeach()
  add_test(NAME ft_eri.moments_long_range COMMAND moments_check ${FT_ERI_PLANS}/water_dzp.json --omega 0.3)
  qe_sto_selftest(ft_eri.moments_long_range moments_check ${FT_ERI_PLANS}/water_dzp.json --omega 0.3)
  add_test(NAME ft_eri.tail_samples_water_dzp
           COMMAND tail_samples_check ${FT_ERI_PLANS}/water_dzp.json ${CMAKE_CURRENT_SOURCE_DIR}/data/tail_sto_reference.json)
  qe_sto_selftest(ft_eri.tail_samples_water_dzp tail_samples_check
                  ${FT_ERI_PLANS}/water_dzp.json ${CMAKE_CURRENT_SOURCE_DIR}/data/tail_sto_reference.json)
  set_tests_properties(ft_eri.moments_water_dzp ft_eri.moments_poles ft_eri.moments_long_range ft_eri.tail_samples_water_dzp PROPERTIES LABELS gpu)
endif()
