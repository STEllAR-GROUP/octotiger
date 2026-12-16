# Copyright (c) 2026 AUTHORS
# Distributed under the Boost Software License, Version 1.0.

add_executable(radiation_problem_check check.cpp)
target_link_libraries(radiation_problem_check PRIVATE Silo::silo)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9)
  target_link_libraries(radiation_problem_check PRIVATE stdc++fs)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(radiation_problem_check PRIVATE -fno-fast-math -ffp-contract=off)
endif()
add_dependencies(radiation_tests radiation_problem_check)

function(check_radiation_problem case level duration)
  set(directory "${CMAKE_CURRENT_BINARY_DIR}/${case}")
  file(MAKE_DIRECTORY "${directory}")
  add_test(NAME test_problems.cpu.radiation.${case}
    COMMAND ${CMAKE_COMMAND} -DOCTOTIGER=$<TARGET_FILE:octotiger>
      -DCHECKER=$<TARGET_FILE:radiation_problem_check> -DCASE=${case}
      -DLEVEL=${level} -DDURATION=${duration} -P ${CMAKE_CURRENT_SOURCE_DIR}/run.cmake)
  set_tests_properties(test_problems.cpu.radiation.${case} PROPERTIES
    WORKING_DIRECTORY "${directory}" PROCESSORS 2 TIMEOUT 240 LABELS "cpu;radiation;radiation_problems")
endfunction()

if(OCTOTIGER_WITH_GRIDDIM EQUAL 8)
  check_radiation_problem(gaussian_pulse 2 0.2)
  check_radiation_problem(ensman_heating 1 6000)
  check_radiation_problem(ensman_cooling 1 6000)
  check_radiation_problem(subcritical_shock 1 0.05)
  check_radiation_problem(supercritical_shock 1 0.05)
endif()
