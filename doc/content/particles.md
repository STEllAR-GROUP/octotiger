# Gravitating particles

Octo-Tiger can evolve point masses together with the gas. A particle attracts the gas and the other particles, is
attracted by them, and moves under that attraction. Particles are typically used for the unresolved core of a star
whose envelope is on the mesh.

This page describes what is implemented and tested. Anything not listed under "Supported" has not been validated.

## Enabling particles

Set `particles=on` and give one entry per particle for each of the following. Lists are easiest to write in a
configuration file, one line per value: on the command line a negative number in a multi-value option is read as
the next option.

* `particle_mass`, `particle_x`, `particle_y`, `particle_z`: mass and position in code units.
* `particle_vx`, `particle_vy`, `particle_vz`: velocity in code units.
* `particle_type`: optional. If given it needs one entry per particle and every entry must be `1`, a point mass
  that gravitates and moves. Other values are rejected.

Particle ids are the positions in these lists, starting at zero.

Particles require `gravity=on` and the legacy gravity kernels:

```
monopole_host_kernel_type=LEGACY
multipole_host_kernel_type=LEGACY
monopole_device_kernel_type=OFF
multipole_device_kernel_type=OFF
```

Any other kernel selection is rejected at startup. The Vc, Kokkos and device kernels do not evaluate the particle
interactions.

Particles only move while the gas is evolved: with `hydro=off` Octo-Tiger takes no time steps.

## Softening

`particles_smoothing` selects the kernel of every interaction that involves a particle. Gas cells attract each
other with the Newtonian kernel in all cases.

| Value | Kernel | `particles_smoothing_length` |
| --- | --- | --- |
| `EXACT` (default) | Newtonian point mass | not used |
| `RUFFERT` | Ruffert (1993): potential `-1 / sqrt(r^2 + l^2 exp(-r^2 / l^2))` | `l`, required |
| `MONAGHAN` | Monaghan (1992) cubic spline, Newtonian beyond `2 h` | `h`, required |
| `MONAGHAN_MULTI` | as `MONAGHAN`, also applied to the multipole interactions | `h`, required |

`RUFFERT` and `MONAGHAN` soften the directly summed pairs only. These reach about one cell width divided by `theta`
from a cell. If the softened range is larger than that, the multipole terms inside it use the Newtonian kernel and
the forces there are wrong; Octo-Tiger prints a warning at startup. Use `MONAGHAN_MULTI` in that case.

`MONAGHAN_MULTI` softens the whole multipole of a cell that contains a particle, including the gas in it. Gas close
to a particle therefore attracts nearby gas with the softened kernel as well. `particles_smoothing_multi_f` scales
the box around a cell centre that is searched for particles when deciding this.

`particles_self_interact=on` adds the interaction of a particle with the gas of the cell it is in and with other
particles in the same cell. By default these are left out.

## Time integration

`particles_evolution_type` selects the integrator:

* `RUTH` (default): the third-order symplectic scheme of Ruth (1983), one kick and one drift per Runge-Kutta stage
  of the gas.
* `RK3`: the same strong-stability-preserving third-order scheme as the gas.

Particles must be evolved on a non-rotating grid (`omega=0`). The particle update has no rotating-frame terms: on a
rotating grid the gas is advected relative to the frame and its momentum is rotated, but a particle is moved with
its inertial velocity as if the grid stood still. The time step is the hydrodynamic one; there is no limit yet that
accounts for the particle speed or acceleration.

With particles the gas energy is updated with the work done by gravity. The total energy is then no longer conserved
to rounding error as it is without particles; how well it is conserved depends on the time step.

## Output and restart

Checkpoints contain the particles as a point mesh with the variables `p_mass`, `p_id`, `p_type`, `p_pot`, `p_vx`,
`p_vy`, `p_vz`, `p_gx`, `p_gy` and `p_gz`, in cgs units like the gas fields. The checkpoint header records
`particles`, `particles_smoothing`, `particles_smoothing_length`, `particles_smoothing_multi_f`,
`particles_evolution_type` and `particles_self_interact`. A restart takes these settings from the checkpoint, so
only the kernel selection has to be repeated on the command line. Checkpoints written without particles load
unchanged.

With diagnostics enabled, `sums.dat` gains three columns at the end of each row when particles are on: the net
gravitational force on gas and particles in x, y and z, divided by the sum of the force magnitudes.

At the beginning of every step each subgrid prints one line per particle it holds, starting with `particle`,
with the id, time, mass, position, velocity and acceleration in code units.

## Stellar models with a core particle

`STAR` and `MOVING_STAR` with `particles_smoothing=MONAGHAN` or `MONAGHAN_MULTI`, the `MESA_STAR` problem, and
binaries whose `scf.init` names a profile with `filename1` or `filename2` use structure models that contain a core
particle. These have not been validated on this branch yet.

## Accuracy

The static gravity tests in `test_problems/particles` compare a checkpoint with a direct sum over all leaf cells and particles
(`particle_gravity_check`). With `theta=0.35` next to a uniform gas sphere, particle accelerations agree with the
direct sum to 0.2 percent (0.8 percent for `MONAGHAN_MULTI`), particle potentials to 3e-5, and the sum of all
gravitational forces vanishes to rounding error. The gas acceleration differs by 0.3 percent (rms), which is the
truncation error of the multipole method at that `theta`; at the default `theta=0.5` it is 1.7 percent without any
particles.

The two-body orbit test evolves two equal masses in dilute gas for one period on a nonrotating grid, using
`RUTH`, `MONAGHAN` smoothing and the legacy CPU gravity kernels. Both particles cross the fixed interface between
levels 1 and 2 in each direction. In the two-locality run the leaves on opposite sides of each crossing belong
to different HPX localities. Five checkpoints verify the particle IDs, masses, owning leaves, positions and
velocities. On both one and two localities the largest sampled position error was `9.1e-6` of the orbital radius
and the largest velocity error was `9.4e-6` of the orbital speed. Both regression limits are `1e-3`.

The regridding test follows a short arc of the same orbit with `RUFFERT` smoothing. A dilute gas clump and a
target of 15 grid blocks make the density criterion split and merge the two occupied blocks during evolution.
Every five steps the test locates each particle's current position in both the old and new meshes. On one and
two HPX localities, the occupied blocks coarsened at steps 5 and 15 and refined at steps 10 and 20. Both
particles retained their IDs and masses. In the two-locality run each locality kept one particle through
the mesh changes. Over those 20 steps the largest sampled position and velocity errors were `4.2e-10` of the
orbital radius and `9.6e-9` of the orbital speed, respectively.

Run `ctest -R 'particles\.orbit_' --output-on-failure` from the build directory. The two-locality cases use
HPX's MPI parcelport and an MPI launcher.

## Supported

* On one HPX locality with legacy CPU gravity kernels, all four softening kernels, runs with and without self
  interaction, and restart of runs with particles.
* Two-body evolution across a fixed coarse–fine interface and live refinement and coarsening of the occupied
  blocks on one or two HPX localities in the configurations above.

## Known limitations

* Vc, Kokkos, CUDA, HIP and SYCL gravity kernels with particles.
* A rotating grid. Binaries built by SCF rotate with the orbit, and a restart restores that rotation from the
  checkpoint, so evolving such a model with core particles gives wrong particle motion.

## Awaiting validation

* Particle runs on more than two HPX localities and distributed particle restarts.
* The stellar models with a core particle listed above.
