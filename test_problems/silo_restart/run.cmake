# Copyright (c) 2026 AUTHORS
# Distributed under the Boost Software License, Version 1.0.

cmake_minimum_required(VERSION 3.14)
# Keep the input files intact for rewrites. Leave the directory for inspection
# on failure and remove only this invocation's output on success.
string(RANDOM LENGTH 12 suffix)
set(root "${CMAKE_CURRENT_BINARY_DIR}/silo-${suffix}")
if(EXISTS "${root}")
  message(FATAL_ERROR "Test directory already exists at ${root}")
endif()
file(MAKE_DIRECTORY "${root}")
message(STATUS "Running ${CASE} in ${root}")

set(ENV{HPX_COMMANDLINE_OPTIONS} "--hpx:ini=hpx.bind!=none")
set(ENV{HPX_NUM_WORKER_THREADS} 2)
set(common --disable_analytic=on --disable_diagnostics=on --idle_rates=off
  --hydro_host_kernel_type=LEGACY --hydro_device_kernel_type=OFF --number_gpus=0)
set(sod --problem=sod --gravity=off --unigrid=on --hard_dt=0.0001 --stop_time=1)
set(rad_sod ${sod} --sod_theta=23 --sod_phi=61 --radiation=on --rad_implicit=off)

function(run directory)
  cmake_parse_arguments(PARSE_ARGV 1 sim "PAIR" "LEVEL;STEPS;ERROR" "")
  if(NOT DEFINED sim_LEVEL)
    set(sim_LEVEL 1)
  endif()
  if(NOT DEFINED sim_STEPS)
    set(sim_STEPS 2)
  endif()
  # stop_step is inclusive.
  math(EXPR last_step "${sim_STEPS} - 1")
  file(MAKE_DIRECTORY "${directory}")
  if(sim_PAIR)
    set(launcher "${HPXRUN}" "${OCTOTIGER}" -l 2 -t 1 -p tcp -r none --
      --hpx:ini=hpx.parcel.bootstrap=tcp)
  else()
    set(launcher "${OCTOTIGER}" --hpx:threads=2)
  endif()
  execute_process(
    COMMAND ${launcher} ${common} "--min_level=${sim_LEVEL}" "--max_level=${sim_LEVEL}"
      "--stop_step=${last_step}" ${sim_UNPARSED_ARGUMENTS}
    WORKING_DIRECTORY "${directory}" RESULT_VARIABLE result TIMEOUT 75
    OUTPUT_VARIABLE log ERROR_VARIABLE log)
  if(DEFINED sim_ERROR)
    string(FIND "${log}" "${sim_ERROR}" found)
    if("${result}" STREQUAL "0" OR "${result}" MATCHES "timeout" OR found EQUAL -1)
      message(FATAL_ERROR "Expected failure containing '${sim_ERROR}', got ${result}\n${log}")
    endif()
  elseif(NOT "${result}" STREQUAL "0")
    message(FATAL_ERROR "Simulation failed in ${directory} (${result})\n${log}")
  endif()
endfunction()

function(check mode)
  execute_process(COMMAND "${CHECKER}" "${mode}" ${ARGN}
    RESULT_VARIABLE result TIMEOUT 60)
  if(NOT "${result}" STREQUAL "0")
    message(FATAL_ERROR "SILO check ${mode} failed (${result}) for ${ARGN}")
  endif()
endfunction()

function(roundtrip directory filename mode)
  file(MAKE_DIRECTORY "${directory}/copy")
  run("${directory}" ${ARGN} --rewrite_silo=on "--restart_filename=${filename}" --datadir=copy/)
  check("${mode}" "${directory}/${filename}" "${directory}/copy/X.0.silo")
endfunction()

if(CASE STREQUAL "radiation")
  run("${root}" ${rad_sod})
  roundtrip("${root}" final.silo radiation ${rad_sod})
  run("${root}/full" ${rad_sod} STEPS 4)
  run("${root}/resume" ${rad_sod} --restart_filename=../final.silo)
  check(evolved "${root}/full/final.silo" "${root}/resume/final.silo")
  # Even at time zero a restart has radiation to prolong to new children.
  run("${root}/initial" ${rad_sod} --rewrite_silo=on LEVEL 0)
  run("${root}/refined" ${rad_sod} --rewrite_silo=on --extra_regrid=1
    --restart_filename=../initial/X.0.silo)
  check(refined "${root}/refined/X.0.silo")

elseif(CASE STREQUAL "wd")
  set(config "--config_file=${CMAKE_CURRENT_LIST_DIR}/../wd_equilibrium/equilibrium.ini")
  run("${root}/cold" "${config}" --radiation=off --rewrite_silo=on)
  roundtrip("${root}/cold" X.0.silo cold "${config}" --radiation=off)
  run("${root}/rad" "${config}" --radiation=on --rewrite_silo=on)
  check(seed "${root}/rad/X.0.silo.data/0.silo")
  roundtrip("${root}/rad" X.0.silo wd_radiation "${config}" --radiation=on)
  check(physical "${root}/cold/X.0.silo" "${root}/rad/X.0.silo")

elseif(CASE STREQUAL "paths")
  # Same block names and dimensions, different data in the working directory.
  run("${root}/a" ${sod} --sod_theta=23 --sod_phi=61)
  run("${root}/b" ${sod} --sod_theta=77 --sod_phi=124)
  run("${root}/b" ${sod} --rewrite_silo=on --restart_filename=../a/final.silo)
  check(hydro "${root}/a/final.silo" "${root}/b/X.0.silo")

elseif(CASE STREQUAL "phase")
  # Mistaking seconds for turns would switch driving off after the restart.
  set(driven ${sod} --omega=1 --entropy_driving_rate=1 --entropy_driving_time=0.0001)
  run("${root}/full" ${driven} STEPS 4)
  run("${root}/half" ${driven})
  run("${root}/resume" ${driven} "--restart_filename=${root}/half/final.silo")
  check(phase "${root}/full/final.silo" "${root}/resume/final.silo")

elseif(CASE STREQUAL "root")
  run("${root}" ${sod} LEVEL 0)
  check(root "${root}/final.silo")
  roundtrip("${root}" final.silo hydro ${sod} LEVEL 0)

elseif(CASE STREQUAL "dimensions")
  run("${root}" ${sod} --rewrite_silo=on LEVEL 0)
  foreach(size IN ITEMS smaller larger)
    set(dest "${root}/${size}")
    file(MAKE_DIRECTORY "${dest}/X.0.silo.data")
    file(COPY "${root}/X.0.silo" DESTINATION "${dest}")
    check("${size}" "${dest}/X.0.silo.data/0.silo")
    run("${dest}" ${sod} --restart_filename=X.0.silo LEVEL 0
      ERROR "Incompatible SILO block dimensions")
  endforeach()

elseif(CASE STREQUAL "groups")
  foreach(count IN ITEMS 0 -2)
    run("${root}" ${sod} --rewrite_silo=on "--silo_num_groups=${count}"
      ERROR "silo_num_groups must be")
    file(GLOB masters "${root}/*.silo")
    if(masters)
      message(FATAL_ERROR "Published a master with an invalid group count")
    endif()
  endforeach()

elseif(CASE STREQUAL "output")
  file(MAKE_DIRECTORY "${root}/out")
  # Include an asynchronous intermediate snapshot before the blocking final one.
  run("${root}" ${sod} --odt=0.0001 --datadir=out --cfl=0.4 STEPS 6)
  foreach(name IN ITEMS X.0 X.1 final)
    check(zones "${root}/out/${name}.silo")
  endforeach()
  file(MAKE_DIRECTORY "${root}/X.0.silo.data/0.silo")
  run("${root}" ${sod} --rewrite_silo=on ERROR "Unable to open SILO output file")
  if(EXISTS "${root}/X.0.silo")
    message(FATAL_ERROR "Published a checkpoint after a group write failed")
  endif()

elseif(CASE STREQUAL "distributed")
  # First an idle worker, then one locality to two active localities and back.
  run("${root}" ${sod} --rewrite_silo=on PAIR LEVEL 0)
  check(idle "${root}/X.0.silo")
  run("${root}/one" ${rad_sod})
  run("${root}/two" ${rad_sod} --rewrite_silo=on --restart_filename=../one/final.silo PAIR)
  check(distributed "${root}/one/final.silo" "${root}/two/X.0.silo")
  roundtrip("${root}/two" X.0.silo radiation ${rad_sod})
else()
  message(FATAL_ERROR "Unknown SILO restart case ${CASE}")
endif()
file(REMOVE_RECURSE "${root}")
