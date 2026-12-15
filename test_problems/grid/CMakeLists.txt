# Copyright (c) 2026 AUTHORS
# Distributed under the Boost Software License, Version 1.0.

add_hpx_executable(grid_state_test
  DEPENDENCIES optionslib hydrolib octolib
  SOURCES grid_state.cpp)
octotiger_require_strict_fp(grid_state.cpp)
separate_arguments(grid_arch_options NATIVE_COMMAND "${OCTOTIGER_ARCH_FLAG}")
target_compile_options(grid_state_test PRIVATE ${grid_arch_options})

foreach(case prolong_species prolong_energy prolong_wd prolong_linear wd_floor outflow
             dwd_translation entropy_cold_wd entropy_single_species)
  add_test(NAME grid.${case}
    COMMAND grid_state_test --hpx:threads=1 --hpx:bind=none ${case})
  set_tests_properties(grid.${case} PROPERTIES PROCESSORS 1 TIMEOUT 60 LABELS "cpu;hydro")
endforeach()
