# Copyright (c) 2026 AUTHORS
# Distributed under the Boost Software License, Version 1.0.

add_executable(silo_ghosts_check check.cpp)
target_link_libraries(silo_ghosts_check PRIVATE Silo::silo)

add_test(NAME test_problems.cpu.silo_ghosts
  COMMAND ${CMAKE_COMMAND}
    -DOCTOTIGER=$<TARGET_FILE:octotiger>
    -DCHECKER=$<TARGET_FILE:silo_ghosts_check>
    -DGRID_SIZE=${OCTOTIGER_WITH_GRIDDIM}
    -DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/runs
    -P ${CMAKE_CURRENT_SOURCE_DIR}/run.cmake)
set_tests_properties(test_problems.cpu.silo_ghosts PROPERTIES
  PROCESSORS 2 RUN_SERIAL TRUE TIMEOUT 780 LABELS "silo;cpu")

foreach(boundary outflow reflecting adaptive unsupported)
  add_test(NAME test_problems.cpu.staged_hydro_exchange.${boundary}
    COMMAND ${CMAKE_COMMAND}
      -DOCTOTIGER=$<TARGET_FILE:octotiger>
      -DCHECKER=$<TARGET_FILE:silo_ghosts_check>
      -DGRID_SIZE=${OCTOTIGER_WITH_GRIDDIM}
      -DBOUNDARY=${boundary}
      -DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/staged_exchange/${boundary}
      -P ${CMAKE_CURRENT_SOURCE_DIR}/staged_exchange.cmake)
  set_tests_properties(test_problems.cpu.staged_hydro_exchange.${boundary} PROPERTIES
    PROCESSORS 2 TIMEOUT 660 LABELS "hydro;cpu")
endforeach()

add_hpx_executable(piecemeal_hydro_phases_test DEPENDENCIES octolib SOURCES hydro_phases.cpp)
separate_arguments(hydro_arch_options NATIVE_COMMAND "${OCTOTIGER_ARCH_FLAG}")
target_compile_options(piecemeal_hydro_phases_test PRIVATE ${hydro_arch_options})
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # Keep the Kokkos globals in hydrolib alive during shared library teardown.
  get_filename_component(hydro_cxx_driver "${CMAKE_CXX_COMPILER}" NAME)
  if(hydro_cxx_driver STREQUAL "nvcc_wrapper")
    target_link_options(piecemeal_hydro_phases_test PRIVATE "SHELL:-Xcompiler -Xlinker,--no-as-needed")
    target_link_libraries(piecemeal_hydro_phases_test PRIVATE hydrolib)
  else()
    target_link_libraries(piecemeal_hydro_phases_test PRIVATE
      "-Wl,--push-state,--no-as-needed" hydrolib "-Wl,--pop-state")
  endif()
endif()
add_test(NAME test_problems.cpu.piecemeal_hydro_phases COMMAND piecemeal_hydro_phases_test)
set_tests_properties(test_problems.cpu.piecemeal_hydro_phases PROPERTIES
  PROCESSORS 1 TIMEOUT 120 LABELS "hydro;cpu")
