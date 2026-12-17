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
  # Split the same adaptive evolution after one regrid interval. Stop
  # indices are inclusive and restart numbering begins at zero.
  set(evolve --stop_time=2 --odt=3 --disable_analytic=on)
  run_case(initial "--config_file=${CMAKE_CURRENT_LIST_DIR}/marshak.ini"
    --stop_step=4 ${evolve})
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
  file(MAKE_DIRECTORY whole resumed)
  run_case(whole "--config_file=${CMAKE_CURRENT_LIST_DIR}/marshak.ini"
    --datadir=whole/ --stop_step=9 ${evolve})
  run_case(resumed --restart_filename=final.silo --datadir=resumed/ --stop_step=4 ${evolve})
  foreach(part initial resumed whole)
    file(STRINGS "${part}.log" ${part}_steps REGEX "^M1 CFL ")
  endforeach()
  list(APPEND initial_steps ${resumed_steps})
  if(NOT initial_steps STREQUAL whole_steps OR
      NOT whole_steps MATCHES "substeps=([2-9]|[1-9][0-9]+) ")
    message(FATAL_ERROR "Expected the same subcycled timesteps across restart")
  endif()
  execute_process(COMMAND "${CHECKER}" whole/final.silo.data/0.silo
    resumed/final.silo.data/0.silo 0 restart RESULT_VARIABLE status)
  if(NOT "${status}" STREQUAL "0")
    message(FATAL_ERROR "Restarted radiation evolution differs from uninterrupted evolution")
  endif()
endif()
