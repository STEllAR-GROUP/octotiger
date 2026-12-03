# Each invocation starts with an empty output directory. Keep failed checkpoints
# and the solver log so the first incorrect handoff can be inspected.
string(RANDOM LENGTH 12 suffix)
set(run_dir "${CMAKE_CURRENT_BINARY_DIR}/particle_orbit_${localities}_${suffix}")
file(MAKE_DIRECTORY "${run_dir}")
if(regrid)
  # A dilute gas clump straddles the two occupied level-1 blocks. Refining
  # both grows the tree from 9 to 25 nodes. A target of 15 makes the density
  # threshold rise on the fine tree and fall on the coarse tree.
  set(mesh_options --problem=star --star_xcenter=0.625 --star_ycenter=0.625 --star_zcenter=0
    --star_rmax=0.2 --star_alpha=0.2 --star_rho_center=1e-11 --star_rho_out=1e-12
    --star_egas_out=5e-14 --refinement_floor=6e-12 --ngrids=15
    --particles_smoothing=RUFFERT --particles_smoothing_length=0.05
    --cfl=0.4 --hard_dt=0.0078125 --odt=0.0001 --stop_step=19)
  # The last zero-based step is 19. Request output at every five-step mesh
  # synchronization, even when the hydrodynamic CFL limit shortens a step.
  set(check_options --regrid)
endif()
execute_process(
  COMMAND ${launcher} "${octotiger}" ${postflags} --hpx:threads=2
    --config_file=${CMAKE_CURRENT_LIST_DIR}/particle_orbit.ini
    --silo_num_groups=${localities} ${mesh_options}
  WORKING_DIRECTORY "${run_dir}"
  OUTPUT_FILE "${run_dir}/solver.log"
  RESULT_VARIABLE status)
if(NOT status STREQUAL "0")
  message(FATAL_ERROR "Orbit simulation failed (${status}). See ${run_dir}/solver.log")
endif()

# The fixed mesh is sampled every quarter orbit, the changing mesh after each regrid.
execute_process(
  COMMAND "${checker}" ${localities} ${check_options} X.0.silo X.1.silo X.2.silo X.3.silo final.silo
  WORKING_DIRECTORY "${run_dir}"
  RESULT_VARIABLE status)
if(NOT status STREQUAL "0")
  message(FATAL_ERROR "Orbit verification failed (${status}). Checkpoints in ${run_dir}")
endif()
file(REMOVE_RECURSE "${run_dir}")
