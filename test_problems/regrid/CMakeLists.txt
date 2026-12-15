# Copyright (c) 2026 AUTHORS
# Distributed under the Boost Software License, Version 1.0.

add_hpx_executable(regrid_test
  DEPENDENCIES optionslib hydrolib octolib
  SOURCES tree.cpp prolong.cpp)
separate_arguments(regrid_arch_options NATIVE_COMMAND "${OCTOTIGER_ARCH_FLAG}")
target_compile_options(regrid_test PRIVATE ${regrid_arch_options})

foreach(case coarsen exchange radiation prolong blast)
  add_test(NAME regrid.${case}
    COMMAND regrid_test --hpx:threads=3 --hpx:bind=none ${case})
  set_tests_properties(regrid.${case} PROPERTIES
    PROCESSORS 3 TIMEOUT 120 LABELS "cpu;regrid")
endforeach()

find_package(Python3 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  set(silo_test ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/silo.py
    $<TARGET_FILE:octotiger> "${Silo_BROWSER}")
  add_test(NAME regrid.root_restart COMMAND ${silo_test})
  set_tests_properties(regrid.root_restart PROPERTIES
    PROCESSORS 2 TIMEOUT 200 LABELS "cpu;regrid;silo")

  if(HPX_WITH_NETWORKING AND HPX_WITH_PARCELPORT_TCP)
    add_test(NAME regrid.migration
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/run_pair.py
      $<TARGET_FILE:regrid_test> migration)
    add_test(NAME regrid.empty_locality COMMAND ${silo_test} --distributed)
    set_tests_properties(regrid.migration regrid.empty_locality PROPERTIES
      PROCESSORS 4 RUN_SERIAL TRUE TIMEOUT 240 LABELS "cpu;regrid;distributed")
  endif()
endif()
