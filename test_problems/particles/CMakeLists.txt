# Copyright (c) 2026 AUTHORS
#
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

##############################################################################
# Gravitating particles
##############################################################################

# particle_gravity_check compares the potential and the accelerations in a checkpoint with a direct sum
# over all leaf cells and particles. It needs no reference file.
add_executable(particle_gravity_check particle_gravity_check.cpp)
target_link_libraries(particle_gravity_check Silo::silo)
set_property(TARGET particle_gravity_check PROPERTY FOLDER "Tests")

set(particle_test_source_dir ${PROJECT_SOURCE_DIR}/test_problems/particles)

# Limits for theta = 0.35. Without particles the same mesh gives 2.3e-3 (rms) and 6.5e-3 (largest) for the
# gas acceleration and 1.2e-4 for the gas potential, so the gas limits are about two to three times the
# truncation error of the multipole method. Measured over all cells with particles: 2.6e-3 to 3.3e-3 (rms)
# and at most 7.0e-3 (largest). The net force must vanish to rounding error.
set(particle_check_limits
  --tol_momentum=1e-10
  --tol_particle_g=1e-2
  --tol_particle_phi=1e-3
  --tol_gas_g_rms=5e-3
  --tol_gas_g_max=2e-2
  --tol_gas_phi_rms=5e-4)

# Every scenario runs in a directory of its own, so the tests can run in parallel.
function(test_particle_gravity test_name particle_count extra_config extra_parameters extra_limits)
  set(mesh_parameters "--max_level=3")
  set(check_limits ${particle_check_limits} ${extra_limits})
  set(check_pass "PARTICLE GRAVITY CHECK PASSED")
  if("${ARGV5}" STREQUAL "ROOT_ONLY")
    set(mesh_parameters "--min_level=0 --max_level=0")
    # The unrefined root sums every pair directly, so only floating-point rounding is expected.
    set(check_limits --gas_stride=1 --tol_momentum=1e-11 --tol_particle_g=1e-11
      --tol_particle_phi=1e-11 --tol_gas_g_rms=1e-11 --tol_gas_g_max=1e-11 --tol_gas_phi_rms=1e-11)
    math(EXPR root_cells "${OCTOTIGER_WITH_GRIDDIM} * ${OCTOTIGER_WITH_GRIDDIM} * ${OCTOTIGER_WITH_GRIDDIM}")
    set(check_pass "(^|\n)${root_cells} leaf cells, ${particle_count} particles,.*PARTICLE GRAVITY CHECK PASSED")
  endif()
  set(run_dir ${CMAKE_CURRENT_BINARY_DIR}/${test_name})
  file(MAKE_DIRECTORY ${run_dir})
  set(config ${run_dir}/config.ini)
  file(READ ${particle_test_source_dir}/particle_gravity.ini config_text)
  if (NOT "${extra_config}" STREQUAL "none")
    file(READ ${particle_test_source_dir}/${extra_config} extra_text)
    string(APPEND config_text "\n${extra_text}")
  endif()
  file(WRITE ${config} "${config_text}")

  add_test(NAME ${test_name}
    COMMAND sh -c "${PROJECT_BINARY_DIR}/octotiger --config_file=${config} ${mesh_parameters} ${extra_parameters} > log.txt"
    WORKING_DIRECTORY ${run_dir})
  set_tests_properties(${test_name} PROPERTIES
    FIXTURES_SETUP ${test_name}
    LABELS "gravity;particles")

  add_test(NAME ${test_name}.direct_sum
    COMMAND particle_gravity_check final.silo --expect_particles=${particle_count} ${check_limits}
    WORKING_DIRECTORY ${run_dir})
  set_tests_properties(${test_name}.direct_sum PROPERTIES
    FIXTURES_REQUIRED ${test_name}
    PASS_REGULAR_EXPRESSION "${check_pass}"
    LABELS "gravity;particles")

  # The restart must recover the particles and their settings from the checkpoint on the same mesh.
  add_test(NAME ${test_name}.restart
    COMMAND sh -c "cp final.silo restart.silo && ${PROJECT_BINARY_DIR}/octotiger --restart_filename=restart.silo ${mesh_parameters} --theta=0.35 --disable_diagnostics=on --stop_step=1 --monopole_host_kernel_type=LEGACY --multipole_host_kernel_type=LEGACY --monopole_device_kernel_type=OFF --multipole_device_kernel_type=OFF > restart_log.txt"
    WORKING_DIRECTORY ${run_dir})
  set_tests_properties(${test_name}.restart PROPERTIES
    FIXTURES_REQUIRED ${test_name}
    DEPENDS ${test_name}.direct_sum
    FIXTURES_SETUP ${test_name}.restarted
    LABELS "gravity;particles")

  add_test(NAME ${test_name}.restart.direct_sum
    COMMAND particle_gravity_check final.silo --expect_particles=${particle_count} ${check_limits}
    WORKING_DIRECTORY ${run_dir})
  set_tests_properties(${test_name}.restart.direct_sum PROPERTIES
    FIXTURES_REQUIRED "${test_name};${test_name}.restarted"
    PASS_REGULAR_EXPRESSION "${check_pass}"
    LABELS "gravity;particles")

  add_test(NAME ${test_name}.fixture_cleanup
    COMMAND ${CMAKE_COMMAND} -E remove_directory ${run_dir}/final.silo.data)
  set_tests_properties(${test_name}.fixture_cleanup PROPERTIES
    FIXTURES_CLEANUP "${test_name};${test_name}.restarted")
endfunction()

# Unsoftened interactions.
test_particle_gravity(test_problems.cpu.particles.gravity_exact 8 none "" "")
# Ruffert (1993) softening.
test_particle_gravity(test_problems.cpu.particles.gravity_ruffert 8 none
  "--particles_smoothing=RUFFERT --particles_smoothing_length=0.05" "")
# Monaghan (1992) spline softening inside the near field.
test_particle_gravity(test_problems.cpu.particles.gravity_monaghan 8 none
  "--particles_smoothing=MONAGHAN --particles_smoothing_length=0.05" "")
# Spline softening reaching into the multipole interactions; needs MONAGHAN_MULTI. With plain MONAGHAN and
# this length the largest gas error is 38 percent and the particle error 4.6 percent.
# MONAGHAN_MULTI softens the whole multipole of every cell that contains a particle, so the gas in such a
# cell attracts nearby gas with the softened kernel as well. That approximation, not the truncation error,
# sets the largest gas error here (2.5e-2 over all cells), hence the wider limit for this scenario.
test_particle_gravity(test_problems.cpu.particles.gravity_monaghan_multi 8 none
  "--particles_smoothing=MONAGHAN_MULTI --particles_smoothing_length=0.15" "--tol_gas_g_max=5e-2")
# Interactions of a particle with its own cell and with a second particle in the same cell.
test_particle_gravity(test_problems.cpu.particles.gravity_self_interact 10 particle_pair_same_cell.ini
  "--particles_smoothing=MONAGHAN --particles_smoothing_length=0.05" "")

test_particle_gravity(test_problems.cpu.particles.root_leaf_exact 8 none "" "" ROOT_ONLY)
test_particle_gravity(test_problems.cpu.particles.root_leaf_self_interact 10 particle_pair_same_cell.ini
  "--particles_smoothing=MONAGHAN --particles_smoothing_length=0.05" "" ROOT_ONLY)

# Particles are implemented in the legacy gravity kernels only. Any other selection must be rejected at
# startup instead of running without the particle interactions.
add_test(NAME test_problems.cpu.particles.reject_unsupported_kernels
  COMMAND sh -c "${PROJECT_BINARY_DIR}/octotiger --config_file=${particle_test_source_dir}/particle_gravity.ini --monopole_host_kernel_type=VC --multipole_host_kernel_type=VC 2>&1; true"
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(test_problems.cpu.particles.reject_unsupported_kernels PROPERTIES
  PASS_REGULAR_EXPRESSION "particles are currently supported by the LEGACY gravity host kernels only"
  LABELS "particles")

add_executable(particle_orbit_check particle_orbit_check.cpp)
target_link_libraries(particle_orbit_check PRIVATE Silo::silo)
set_property(TARGET particle_orbit_check PROPERTY FOLDER "Tests")

function(test_particle_orbit name localities regrid)
  set(name test_problems.cpu.particles.${name})
  if(localities GREATER 1)
    set(launcher ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${localities} ${MPIEXEC_PREFLAGS})
    set(postflags ${MPIEXEC_POSTFLAGS} --hpx:localities=${localities})
  endif()
  math(EXPR workers "2 * ${localities}")
  add_test(NAME ${name}
    COMMAND ${CMAKE_COMMAND} -Dlocalities=${localities} -Dregrid=${regrid} "-Dlauncher=${launcher}"
      "-Dpostflags=${postflags}" -Doctotiger=$<TARGET_FILE:octotiger>
      -Dchecker=$<TARGET_FILE:particle_orbit_check> -P ${CMAKE_CURRENT_SOURCE_DIR}/run_orbit.cmake)
  set_tests_properties(${name} PROPERTIES LABELS "gravity;particles" PROCESSORS ${workers}
    TIMEOUT 900)
endfunction()

test_particle_orbit(orbit_one_locality 1 OFF)
test_particle_orbit(orbit_regrid_one_locality 1 ON)
if(HPX_WITH_NETWORKING AND HPX_WITH_PARCELPORT_MPI AND MPIEXEC_EXECUTABLE)
  test_particle_orbit(orbit_two_localities 2 OFF)
  test_particle_orbit(orbit_regrid_two_localities 2 ON)
endif()
