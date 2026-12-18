string(RANDOM LENGTH 10 run_id)
set(work "${CMAKE_CURRENT_BINARY_DIR}/fmm_amr_gravity_${run_id}")
file(MAKE_DIRECTORY "${work}")
execute_process(COMMAND "${SOLVER}" --problem=solid_sphere --hydro=off --gravity=on
  --radiation=off --disable_diagnostics=true --disable_analytic=true
  --solid_sphere_xcenter=0.476 --solid_sphere_ycenter=0.650 --solid_sphere_zcenter=0.159
  --solid_sphere_radius=0.018 --solid_sphere_rho_min=1e-24
  --max_level=3 --stop_step=1 --hpx:threads=2 --correct_am_grav=true
  WORKING_DIRECTORY "${work}" RESULT_VARIABLE result
  OUTPUT_FILE "${work}/solver.log" ERROR_FILE "${work}/solver.log")
if(NOT "${result}" STREQUAL "0")
  message(FATAL_ERROR "Gravity solve failed (${result}). See ${work}/solver.log")
endif()
execute_process(COMMAND "${CHECKER}" "${work}/final.silo.data/0.silo" RESULT_VARIABLE result)
if(NOT "${result}" STREQUAL "0")
  message(FATAL_ERROR "Coarse probe check failed (${result}). Solver outputs are in ${work}")
endif()
file(REMOVE_RECURSE "${work}")
