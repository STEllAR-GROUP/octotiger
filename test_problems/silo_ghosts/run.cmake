# Copyright (c) 2026 AUTHORS
# Distributed under the Boost Software License, Version 1.0.

foreach(required OCTOTIGER CHECKER GRID_SIZE TEST_DIRECTORY)
  if(NOT DEFINED ${required})
    message(FATAL_ERROR "Missing ${required}")
  endif()
endforeach()

file(MAKE_DIRECTORY "${TEST_DIRECTORY}")
set(common_config [=[problem=sod
gravity=off
radiation=off
min_level=1
max_level=1
unigrid=on
xscale=1.25
code_to_cm=2.5
stop_step=1
stop_time=0.0001
hard_dt=0.0001
odt=1
disable_diagnostics=on
disable_analytic=on
idle_rates=off
n_species=5
sod_theta=23
sod_phi=61
hydro_host_kernel_type=LEGACY
hydro_device_kernel_type=OFF
number_gpus=0
]=])

function(run_case name config checkpoint)
  set(directory "${TEST_DIRECTORY}/${name}")
  file(REMOVE_RECURSE "${directory}")
  file(MAKE_DIRECTORY "${directory}")
  file(WRITE "${directory}/input.ini" "${config}")
  if(NOT "${checkpoint}" STREQUAL "")
    # The legacy restart reader resolves the checkpoint's external references
    # relative to its working directory. Give this run independent data files,
    # since its final output will overwrite final.silo.data.
    file(COPY "${TEST_DIRECTORY}/${checkpoint}/final.silo"
      "${TEST_DIRECTORY}/${checkpoint}/final.silo.data" DESTINATION "${directory}")
    file(RENAME "${directory}/final.silo" "${directory}/restart.silo")
    if(name STREQUAL "restart_on")
      execute_process(COMMAND "${CHECKER}" --add-legacy-fields "${directory}/restart.silo"
        RESULT_VARIABLE result)
      if(NOT "${result}" STREQUAL "0")
        message(FATAL_ERROR "Could not prepare legacy restart fixture (${result})")
      endif()
    endif()
  endif()
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env
      "HPX_COMMANDLINE_OPTIONS=--hpx:ini=hpx.bind!=none"
      "HPX_NUM_WORKER_THREADS=2"
      "${OCTOTIGER}" "--config_file=${directory}/input.ini"
      --hpx:threads=2 ${ARGN}
    WORKING_DIRECTORY "${directory}"
    OUTPUT_FILE "${directory}/run.log"
    ERROR_FILE "${directory}/run.err"
    RESULT_VARIABLE result TIMEOUT 120)
  if(NOT "${result}" STREQUAL "0")
    message(FATAL_ERROR "${name} failed (${result}); see ${directory}/run.log and run.err")
  endif()
  if(NOT EXISTS "${directory}/final.silo")
    message(FATAL_ERROR "${name} produced no final.silo; see ${directory}/run.log")
  endif()
endfunction()

# The enabled case deliberately reads the new Boolean from a configuration file.
# The shifted enabled case exercises the command-line spelling instead.
run_case(off "${common_config}" "")
run_case(on "${common_config}silo_ghost_zones=on\n" "")
run_case(shift_off "${common_config}" ""
  --silo_offset_x=1 --silo_offset_y=-2 --silo_offset_z=3)
run_case(shift_on "${common_config}" "" --silo_ghost_zones=on
  --silo_offset_x=1 --silo_offset_y=-2 --silo_offset_z=3)
foreach(name shift_off shift_on)
  file(READ "${TEST_DIRECTORY}/${name}/run.log" log)
  file(READ "${TEST_DIRECTORY}/${name}/run.err" errors)
  string(TOLOWER "${log}\n${errors}" messages)
  if(NOT messages MATCHES "deprecat")
    message(FATAL_ERROR "${name} did not report deprecated offset use")
  endif()
endforeach()

string(REPLACE "stop_time=0.0001" "stop_time=0.0002" restart_config "${common_config}")
string(REPLACE "stop_step=1" "stop_step=2" restart_config "${restart_config}")
run_case(restart_off "${restart_config}" off --restart_filename=restart.silo)
run_case(restart_on "${restart_config}" on --silo_ghost_zones=on
  --restart_filename=restart.silo)

execute_process(
  COMMAND "${CHECKER}" "${GRID_SIZE}"
    "${TEST_DIRECTORY}/off/final.silo"
    "${TEST_DIRECTORY}/on/final.silo"
    "${TEST_DIRECTORY}/shift_off/final.silo"
    "${TEST_DIRECTORY}/shift_on/final.silo"
    "${TEST_DIRECTORY}/restart_off/final.silo"
    "${TEST_DIRECTORY}/restart_on/final.silo"
  RESULT_VARIABLE result TIMEOUT 60)
if(NOT "${result}" STREQUAL "0")
  message(FATAL_ERROR "Native SILO validation failed (${result})")
endif()
