# Each invocation starts with an empty output directory. Keep failed checkpoints
# and the solver log so the first incorrect handoff can be inspected.
string(RANDOM LENGTH 12 suffix)
set(run_dir "${CMAKE_CURRENT_BINARY_DIR}/particle_orbit_${localities}_${suffix}")
file(MAKE_DIRECTORY "${run_dir}")
execute_process(
  COMMAND ${launcher} "${octotiger}" ${postflags} --hpx:threads=2
    --config_file=${CMAKE_CURRENT_LIST_DIR}/particle_orbit.ini
    --silo_num_groups=${localities}
  WORKING_DIRECTORY "${run_dir}"
  OUTPUT_FILE "${run_dir}/solver.log"
  RESULT_VARIABLE status)
if(NOT status STREQUAL "0")
  message(FATAL_ERROR "Orbit simulation failed (${status}). See ${run_dir}/solver.log")
endif()

# The output interval is one quarter period. Check actual checkpoint times,
# since the solver writes at the next mesh synchronization.
execute_process(
  COMMAND "${checker}" ${localities} X.0.silo X.1.silo X.2.silo X.3.silo final.silo
  WORKING_DIRECTORY "${run_dir}"
  RESULT_VARIABLE status)
if(NOT status STREQUAL "0")
  message(FATAL_ERROR "Orbit verification failed (${status}). Checkpoints in ${run_dir}")
endif()
file(REMOVE_RECURSE "${run_dir}")
