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
