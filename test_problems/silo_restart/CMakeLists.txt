# Copyright (c) 2026 AUTHORS
# Distributed under the Boost Software License, Version 1.0.

find_package(Python3 3.8 QUIET COMPONENTS Interpreter)
if(NOT Python3_Interpreter_FOUND)
  message(STATUS "Python 3 unavailable, skipping SILO restart tests")
  return()
endif()

add_executable(silo_restart_check check.cpp)
target_compile_features(silo_restart_check PRIVATE cxx_std_17)
target_link_libraries(silo_restart_check PRIVATE Silo::silo)
set(cases radiation wd paths phase root dimensions groups output)
if(HPX_WITH_NETWORKING AND HPX_WITH_PARCELPORT_TCP AND NOT WIN32)
  list(APPEND cases distributed)
endif()

foreach(case IN LISTS cases)
  set(test test_problems.cpu.silo_restart.${case})
  add_test(NAME ${test}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/run.py ${case}
      $<TARGET_FILE:octotiger> $<TARGET_FILE:silo_restart_check> ${OCTOTIGER_WITH_GRIDDIM})
  set_tests_properties(${test} PROPERTIES
    PROCESSORS 2 RUN_SERIAL TRUE TIMEOUT 360 LABELS "silo;cpu")
endforeach()
