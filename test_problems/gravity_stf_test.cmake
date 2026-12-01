# Use an off-axis center so the discretized sphere has no coordinate reflection symmetry.
set(level 3)
if(GRID_DIM GREATER 8)
  set(level 2)
endif()
string(RANDOM LENGTH 10 run_id)
set(work "${CMAKE_CURRENT_BINARY_DIR}/gravity_stf_${run_id}")
set(outputs)
foreach(correction false true)
  foreach(stf false true)
    set(case "${work}/stf-${stf}_correction-${correction}")
    file(MAKE_DIRECTORY "${case}")
    execute_process(COMMAND "${SOLVER}" --problem=solid_sphere --hydro=off --gravity=on
      --radiation=off --disable_diagnostics=true --disable_analytic=true
      --solid_sphere_xcenter=0.197 --solid_sphere_ycenter=-0.123 --solid_sphere_zcenter=0.261
      --max_level=${level} --stop_step=1 --hpx:threads=2
      --gravity_stf=${stf} --correct_am_grav=${correction}
      WORKING_DIRECTORY "${case}" RESULT_VARIABLE result
      OUTPUT_FILE "${case}/solver.log" ERROR_FILE "${case}/solver.log")
    if(NOT "${result}" STREQUAL "0")
      message(FATAL_ERROR "Gravity solve failed (${result}). See ${case}/solver.log")
    endif()
    list(APPEND outputs "${case}/final.silo.data/0.silo")
  endforeach()
endforeach()
execute_process(COMMAND "${CHECKER}" ${outputs} RESULT_VARIABLE result)
if(NOT "${result}" STREQUAL "0")
  message(FATAL_ERROR "Force or torque check failed (${result}). Solver outputs are in ${work}")
endif()
file(REMOVE_RECURSE "${work}")
