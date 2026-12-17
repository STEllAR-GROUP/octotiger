# Copyright (c) 2026 AUTHORS
# Distributed under the Boost Software License, Version 1.0.

function(run_case label)
  execute_process(COMMAND "${OCTOTIGER}" --hpx:threads=2 --hpx:bind=none
      --min_level=${LEVEL} --max_level=${LEVEL} --disable_diagnostics=on
      ${ARGN} RESULT_VARIABLE status OUTPUT_FILE "${label}.log" TIMEOUT 90)
  if(NOT "${status}" STREQUAL "0")
    message(FATAL_ERROR "${label} failed (${status}), see ${label}.log")
  endif()
endfunction()

if(CASE STREQUAL restart)
  run_case(initial "--config_file=${CMAKE_CURRENT_LIST_DIR}/marshak.ini"
    --stop_time=0.01 --odt=1 --disable_analytic=on)
  run_case(restart --restart_filename=final.silo --stop_step=0 --output=restored)
  set(result restored)
else()
  # A hydro-only analytic solution must preserve the original radiation fields.
  run_case(sod --problem=sod --radiation=on --gravity=off --stop_time=0)
  set(result analytic)
endif()

execute_process(COMMAND "${CHECKER}" final.silo.data/0.silo
    "${result}.silo.data/0.silo" "${LEVEL}" "${CASE}" RESULT_VARIABLE status)
if(NOT "${status}" STREQUAL "0")
  message(FATAL_ERROR "Radiation fields changed during ${CASE}")
endif()

if(CASE STREQUAL restart AND LEVEL EQUAL 0)
  # Match the step sequence on both sides of the checkpoint.
  file(MAKE_DIRECTORY whole resumed)
  set(evolve --stop_time=0.02 --hard_dt=0.002 --disable_analytic=on)
  run_case(whole "--config_file=${CMAKE_CURRENT_LIST_DIR}/marshak.ini"
    --datadir=whole/ --odt=1 ${evolve})
  run_case(resumed --restart_filename=final.silo --datadir=resumed/ ${evolve})
  execute_process(COMMAND "${CHECKER}" whole/final.silo.data/0.silo
    resumed/final.silo.data/0.silo 0 restart RESULT_VARIABLE status)
  if(NOT "${status}" STREQUAL "0")
    message(FATAL_ERROR "Restarted radiation evolution differs from uninterrupted evolution")
  endif()
endif()
