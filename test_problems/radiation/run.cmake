# Copyright (c) 2026 AUTHORS
# Distributed under the Boost Software License, Version 1.0.

# A fresh run writes X.0 at t=0. Using --output would stop before the first step.
file(TOUCH run.started)
execute_process(COMMAND "${OCTOTIGER}" --hpx:threads=2 --hpx:bind=none
    "--config_file=${CMAKE_CURRENT_LIST_DIR}/${CASE}.ini"
    --min_level=${LEVEL} --max_level=${LEVEL} --disable_output=off
    --odt=${DURATION} --hard_dt=${DURATION} --stop_time=${DURATION}
    RESULT_VARIABLE status OUTPUT_FILE run.log TIMEOUT 210)
if(NOT "${status}" STREQUAL "0")
  message(FATAL_ERROR "${CASE} failed (${status}), see run.log")
endif()
foreach(snapshot X.0.silo final.silo)
  if(NOT EXISTS "${snapshot}" OR NOT "${snapshot}" IS_NEWER_THAN run.started)
    message(FATAL_ERROR "${CASE} did not write ${snapshot}, see run.log")
  endif()
endforeach()

execute_process(COMMAND "${CHECKER}" "${CASE}" X.0.silo final.silo "${DURATION}"
    RESULT_VARIABLE status)
if(NOT "${status}" STREQUAL "0")
  message(FATAL_ERROR "Radiation check failed for ${CASE} (${status})")
endif()
