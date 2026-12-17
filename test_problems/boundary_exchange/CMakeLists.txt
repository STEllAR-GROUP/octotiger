# Copyright (c) 2026 AUTHORS
# Distributed under the Boost Software License, Version 1.0.

add_hpx_executable(boundary_exchange_test
  DEPENDENCIES optionslib hydrolib octolib
  SOURCES exchange.cpp)
separate_arguments(boundary_arch_options NATIVE_COMMAND "${OCTOTIGER_ARCH_FLAG}")
target_compile_options(boundary_exchange_test PRIVATE ${boundary_arch_options})

function(add_boundary_test name)
  add_test(NAME boundary_exchange.${name}
    COMMAND boundary_exchange_test --hpx:threads=3 --hpx:bind=none ${ARGN})
  set_tests_properties(boundary_exchange.${name} PROPERTIES
    PROCESSORS 3 TIMEOUT 120 LABELS "cpu;boundary_exchange")
endfunction()

add_boundary_test(local local)
foreach(mode direct packed)
  foreach(kernel legacy optimized)
    add_boundary_test(${mode}.${kernel} ${mode} ${kernel})
  endforeach()
endforeach()

if(HPX_WITH_NETWORKING AND HPX_WITH_PARCELPORT_TCP)
  find_program(HPXRUN hpxrun.py HINTS "${HPX_DIR}/../../../bin")
  if(HPXRUN)
    add_test(NAME boundary_exchange.distributed
      COMMAND ${HPXRUN} $<TARGET_FILE:boundary_exchange_test> -l 2 -t 3 -p tcp
        -- --hpx:bind=none --hpx:ini=hpx.parcel.bootstrap=tcp direct optimized distributed)
    set_tests_properties(boundary_exchange.distributed PROPERTIES
      PROCESSORS 6 RUN_SERIAL TRUE TIMEOUT 120 LABELS "cpu;boundary_exchange;distributed")
  endif()
endif()

# GPU hydro alone leaves boundary interpolation on the CPU.
function(add_analytic_boundary_test name backend kernel)
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/${kernel}")
  add_test(NAME ${name}
    COMMAND ${CMAKE_COMMAND} -DSOLVER=$<TARGET_FILE:octotiger> -DKERNEL=${kernel}
      -P ${CMAKE_CURRENT_SOURCE_DIR}/analytic.cmake)
  set_tests_properties(${name} PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/${kernel}"
    PROCESSORS 3 TIMEOUT 120 LABELS "${backend};boundary_exchange")
endfunction()

if(OCTOTIGER_WITH_GRIDDIM EQUAL 8)
  add_analytic_boundary_test(boundary_exchange.analytic cpu AMR_OPTIMIZED)
  if(OCTOTIGER_WITH_CUDA)
    add_analytic_boundary_test(test_problems.gpu.boundary_exchange.amr_cuda gpu AMR_CUDA)
  endif()
endif()
