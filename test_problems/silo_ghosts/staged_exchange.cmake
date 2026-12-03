# Copyright (c) 2026 AUTHORS
# Distributed under the Boost Software License, Version 1.0.

if(BOUNDARY STREQUAL "unsupported")
  file(MAKE_DIRECTORY "${TEST_DIRECTORY}")
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env "HPX_COMMANDLINE_OPTIONS=--hpx:ini=hpx.bind!=none"
      "${OCTOTIGER}" --hpx:threads=2 --problem=sod --staged_hydro_exchange=1
      --optimize_local_communication=1
    WORKING_DIRECTORY "${TEST_DIRECTORY}" RESULT_VARIABLE result
    OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr TIMEOUT 15)
  if(result STREQUAL "0" OR NOT "${stdout}${stderr}" MATCHES
      "staged_hydro_exchange requires optimize_local_communication=0")
    message(FATAL_ERROR "Missing rejection for optimized local copies: ${stdout}${stderr}")
  endif()
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env "HPX_COMMANDLINE_OPTIONS=--hpx:ini=hpx.bind!=none"
      "${OCTOTIGER}" --hpx:threads=2 --problem=sod --piecemeal_hydro=1
      --staged_hydro_exchange=0 --optimize_local_communication=0
    WORKING_DIRECTORY "${TEST_DIRECTORY}" RESULT_VARIABLE result
    OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr TIMEOUT 15)
  if(result STREQUAL "0" OR NOT "${stdout}${stderr}" MATCHES
      "piecemeal_hydro requires staged_hydro_exchange=1")
    message(FATAL_ERROR "Missing rejection for piecemeal hydro with direct exchange: ${stdout}${stderr}")
  endif()
  return()
elseif(BOUNDARY STREQUAL "outflow")
  # A 4 x 4 x 4 block mesh contains blocks with all 26 neighbors.
  set(level 2)
  set(reflect 0)
elseif(BOUNDARY STREQUAL "reflecting")
  # All eight blocks have a physical corner and seven same-level neighbors.
  set(level 1)
  set(reflect 1)
elseif(BOUNDARY STREQUAL "adaptive")
  # Refine around the oblique Sod front and preserve coarse leaves away from it.
  set(level 3)
  set(reflect 0)
else()
  message(FATAL_ERROR "Unknown boundary '${BOUNDARY}'")
endif()
if(BOUNDARY STREQUAL "adaptive")
  set(uniform 0)
  set(min_level 1)
  set(leaves adaptive)
else()
  set(uniform 1)
  set(min_level ${level})
  math(EXPR leaves "1 << (3 * ${level})")
endif()
foreach(mode direct staged piecemeal)
  set(staged 1)
  set(piecemeal 0)
  if(mode STREQUAL "direct")
    set(staged 0)
  elseif(mode STREQUAL "piecemeal")
    set(piecemeal 1)
  endif()
  set(directory "${TEST_DIRECTORY}/${mode}")
  file(MAKE_DIRECTORY "${directory}")
  file(REMOVE "${directory}/final.silo")
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env "HPX_COMMANDLINE_OPTIONS=--hpx:ini=hpx.bind!=none"
      "${OCTOTIGER}" --hpx:threads=2 --problem=sod --sod_theta=23 --sod_phi=61
      --unigrid=${uniform} --min_level=${min_level} --max_level=${level} --reflect_bc=${reflect}
      --optimize_local_communication=0 --staged_hydro_exchange=${staged}
      --piecemeal_hydro=${piecemeal}
      --hydro_host_kernel_type=LEGACY --hydro_device_kernel_type=OFF --number_gpus=0
      --gravity=0 --radiation=0 --n_species=5 --silo_ghost_zones=1
      --xscale=1.25 --code_to_cm=2.5 --stop_step=2 --hard_dt=0.0001 --stop_time=0.0002
      --odt=1 --disable_diagnostics=1 --disable_analytic=1 --idle_rates=0
    WORKING_DIRECTORY "${directory}" OUTPUT_FILE "${directory}/run.log"
    ERROR_FILE "${directory}/run.err" RESULT_VARIABLE result TIMEOUT 180)
  if(NOT result STREQUAL "0" OR NOT EXISTS "${directory}/final.silo")
    message(FATAL_ERROR "${mode} hydro failed (${result}); see ${directory}")
  endif()
  if(NOT mode STREQUAL "direct")
    execute_process(COMMAND "${CHECKER}" --compare-halos "${GRID_SIZE}" "${leaves}"
      "${TEST_DIRECTORY}/direct/final.silo" "${directory}/final.silo"
      RESULT_VARIABLE result TIMEOUT 60)
    if(NOT result STREQUAL "0")
      message(FATAL_ERROR "Direct and ${mode} snapshots differ (${BOUNDARY} boundaries)")
    endif()
  endif()
endforeach()
