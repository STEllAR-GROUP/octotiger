# Copyright (c) 2026 AUTHORS
# Distributed under the Boost Software License, Version 1.0.

add_executable(silo_restart_check check.cpp)
target_compile_features(silo_restart_check PRIVATE cxx_std_17)
target_compile_definitions(silo_restart_check PRIVATE OCTOTIGER_GRIDDIM=${OCTOTIGER_WITH_GRIDDIM})
target_link_libraries(silo_restart_check PRIVATE Silo::silo)

set(cases radiation wd paths phase root dimensions groups output)
if(HPX_WITH_NETWORKING AND HPX_WITH_PARCELPORT_TCP AND NOT WIN32)
  find_program(HPXRUN hpxrun.py HINTS "${HPX_DIR}/../../../bin")
  if(HPXRUN)
    list(APPEND cases distributed)
  else()
    message(STATUS "hpxrun.py unavailable, skipping the two-locality SILO restart test")
  endif()
endif()

foreach(case IN LISTS cases)
  set(test test_problems.cpu.silo_restart.${case})
  add_test(NAME ${test}
    COMMAND "${CMAKE_COMMAND}" "-DCASE=${case}"
      "-DOCTOTIGER=$<TARGET_FILE:octotiger>" "-DCHECKER=$<TARGET_FILE:silo_restart_check>"
      "-DHPXRUN=${HPXRUN}" -P "${CMAKE_CURRENT_SOURCE_DIR}/run.cmake")
  set_tests_properties(${test} PROPERTIES
    PROCESSORS 2 RUN_SERIAL TRUE TIMEOUT 360 LABELS "silo;cpu")
endforeach()
