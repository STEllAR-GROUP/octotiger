set(level 3)
if(AMR_PROBE)
  set(corrections true)
  set(checker_args --amr-probe)
  set(sphere --solid_sphere_xcenter=0.476 --solid_sphere_ycenter=0.650 --solid_sphere_zcenter=0.159
    --solid_sphere_radius=0.018 --solid_sphere_rho_min=1e-24)
else()
  set(corrections false true)
  # The off-axis sphere exposes torque errors along all three coordinate axes.
  set(sphere --solid_sphere_xcenter=0.197 --solid_sphere_ycenter=-0.123 --solid_sphere_zcenter=0.261)
  if(GRID_DIM GREATER 8)
    set(level 2)
  endif()
endif()
string(RANDOM LENGTH 10 run_id)
set(work "${CMAKE_CURRENT_BINARY_DIR}/gravity_stf_${run_id}")
set(outputs)
foreach(correction IN LISTS corrections)
  foreach(stf false true)
    set(case "${work}/stf-${stf}_correction-${correction}")
    file(MAKE_DIRECTORY "${case}")
    execute_process(COMMAND "${SOLVER}" --problem=solid_sphere --hydro=off --gravity=on
      --radiation=off --disable_diagnostics=true --disable_analytic=true
      ${sphere}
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
execute_process(COMMAND "${CHECKER}" ${checker_args} ${outputs} RESULT_VARIABLE result)
if(NOT "${result}" STREQUAL "0")
  message(FATAL_ERROR "Force or torque check failed (${result}). Solver outputs are in ${work}")
endif()
file(REMOVE_RECURSE "${work}")
