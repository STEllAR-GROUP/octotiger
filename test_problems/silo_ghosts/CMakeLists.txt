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
    PROCESSORS 2 TIMEOUT 420 LABELS "hydro;cpu")
endforeach()
