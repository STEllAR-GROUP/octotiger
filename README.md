# Octo-Tiger  

[![Codacy Badge](https://app.codacy.com/project/badge/Grade/ebc6d3e2e4f0407aa6a80dfc4fd03b97)](https://www.codacy.com/gh/STEllAR-GROUP/octotiger?utm_source=github.com&amp;utm_medium=referral&amp;utm_content=STEllAR-GROUP/octotiger&amp;utm_campaign=Badge_Grade) [![CITATION-cff](https://github.com/STEllAR-GROUP/octotiger/actions/workflows/cff-validator.yml/badge.svg)](https://github.com/STEllAR-GROUP/octotiger/actions/workflows/cff-validator.yml)  [![DOI](https://zenodo.org/badge/73526736.svg)](https://zenodo.org/badge/latestdoi/73526736)

![Logo](https://stellar-group.org/wp-content/uploads/2020/11/octotigerlogoArtboard-github.png)

From <https://doi.org/10.1145/3204919.3204938>:
> Octo-Tiger is an astrophysics program simulating the evolution of star systems
> based on the fast multipole method on adaptive Octrees. It was implemented using
> high-level C++ libraries, specifically HPX and Vc, which allows its use on
> different hardware platforms.

## Build Status [master]

#### Jenkins - All CPU / GPU node-level tests for the 8 major build configurations:
|   	|   	|
|---	|---	|
| CPU/GPU Tests with Kokkos, CUDA, HIP, SYCL | [![Build Status](https://rostam.cct.lsu.edu/jenkins/buildStatus/icon?job=Octo-Tiger+Node-Level%2Fmaster&config=nodelevel)](https://rostam.cct.lsu.edu/jenkins/job/Octo-Tiger%20Node-Level/job/master/) |

#### Jenkins - Special machine tests:

|   	|   	|
|---	|---	|
|  KNL Kokkos HPX Backend / SIMD tests 	| [![Build Status](https://simsgs.informatik.uni-stuttgart.de/jenkins/buildStatus/icon?job=Octo-Tiger+KNL%2Fmaster&config=knlbuild)](https://simsgs.informatik.uni-stuttgart.de/jenkins/view/Octo-Tiger%20and%20Dependencies/job/Octo-Tiger%20KNL/job/master/)  	|
| Development environment tests 	|  [![Build Status](https://simsgs.informatik.uni-stuttgart.de/jenkins/buildStatus/icon?job=Octo-Tiger+DEV%2Fmaster&config=devbuild)](https://simsgs.informatik.uni-stuttgart.de/jenkins/view/Octo-Tiger%20and%20Dependencies/job/Octo-Tiger%20DEV/job/master/)

## Quick Reference
  * **Building Octo-Tiger**:
    Use the [Octo-Tiger Spack Package](https://github.com/G-071/octotiger-spack)
   
  * **Where to get help**:

   Join the Ste||ar group on [discord](https://discord.gg/Tn9QuzVjvy)
  
  * **Where to file issues**:

  [Octo-Tiger Issue Tracker](https://github.com/STEllAR-GROUP/octotiger/issues)

  * **Documentation**:
  
  The [documentation](https://stellar-group.github.io/octotiger/doc/html/) of the master branch.

## Unitiger

Unitiger runs the Octo-Tiger hydrodynamics routines on a single uniform grid. In an HPX 2 build, configure Octo-Tiger with `-DOCTOTIGER_WITH_CXX20=ON` and point `HPX_DIR` to the HPX 2 CMake package. Build the `unitiger` target and run it from a directory for the experiment.

```sh
cmake --build build --target unitiger
mkdir -p runs/sod
(cd runs/sod && ../../build/unitiger sod --stop-time 0.1)
```

Select the experiment with `unitiger NAME` or `unitiger --problem NAME`. Ordinary runs stop at time 1 by default. Use `--stop-time` to choose a different final time. The default experiment evolves a 64 × 64 Kepler disk. The same grid supports `contact`, `kh` (Kelvin–Helmholtz), and `blast` (Sedov, requires `OCTOTIGER_WITH_BLAST_TEST=ON`). The Sod shock tube uses an 8 × 8 × 8 grid. Each run writes Silo snapshots, field integrals in `sums.dat`, absolute field integrals in `mags.dat`, and elapsed seconds in `time.dat`.

Select spatial reconstruction and time integration independently. The defaults are `--reconstruction=weno3` and `--time_integrator=rk3`.

| Reconstruction | Face states and flux integration |
| --- | --- |
| `weno4` | CWENO4 cubic fitted to 33 cell averages in 3D (the central 3 × 3 × 3 cube plus six axial neighbors two cells away), blended with eight one-sided trilinears. Four Gauss–Legendre fluxes per face in 3D, two in 2D and one in 1D. |
| `weno3` | CWENO3 quadratic from the cell, its six face neighbors and eight corner neighbors in 3D. Each face uses four Gauss points in 3D, two in 2D and one in 1D. |
| `weno2` | Piecewise linear with generalized minmod at θ = 4/3 on face-normal differences. Slopes come from differences of neighboring primitive values, including density, velocity components and EOS pressure. One Riemann solve at the center of each face. |
| `weno1` | Piecewise constant cell averages. One Riemann solve at the center of each face. |
| `legacy` | Original PPM reconstruction and face quadrature. |

In 3D, both lower-order methods use the six face centers. WENO2 converts the limited face values back to a conserved state for the Riemann solve. A moving density jump at uniform pressure and velocity has zero primitive pressure and velocity slopes. With `weno2`, an inadmissible extrapolated state reverts to its own cell average. Reconstructed species densities are rescaled to sum to the reconstructed total density when their sum is positive.

The time integrators are ten-stage fourth-order SSPRK(10,4) (`rk4`), three-stage Shu–Osher TVD RK3 (`rk3`), two-stage Shu–Osher TVD RK2 (`rk2`), and forward Euler (`rk1`). The full-step CFL is scaled by the SSP coefficient relative to RK3. RK1, RK2 and RK3 have coefficient 1. RK4 has coefficient 6 and uses Euler increments of one sixth of its full step. For example, `unitiger mms --reconstruction=weno2 --time_integrator=rk2` measures the second-order pair. Select `--reconstruction=legacy --time_integrator=rk2` to reproduce the historical PPM snapshot update.

CWENO3 and CWENO4 use the selected EOS pressure Jacobian frozen at the target-cell average and one set of nonlinear weights for all fields. Density, velocity and pressure indicators use the target density, sound speed and pressure as their scales. The regularization is `epsilon = h` on the unit domain. A single factor reduces all polynomial deviations when a face state would violate positivity, preserving its cell average. [CWENO3 scheme specification](https://github.com/STEllAR-GROUP/octotiger/blob/db865668e02e891bb89560bf62e99eb0c5691d5c/handoff/weno4.md#selected-scheme-15-cell-cweno3-with-four-gauss-points-per-face) · [CWENO4 stencil, weights and Gauss points](https://github.com/STEllAR-GROUP/octotiger/blob/1f9479a1467a0e29572ee119e8843fb980945f86/handoff/weno4.md#33-cell-cweno4-with-22-gausslegendre-face-fluxes)

The shared smoothness measurement includes density, velocity, thermodynamic variables, gravitational potential and species. It excludes total angular momentum because translating the origin changes the orbital contribution by the displacement crossed with linear momentum. This keeps the Euler flux independent of the origin. Each angular momentum component uses the same conservative reconstruction, and its flux includes the pressure torque at each quadrature point.

CWENO3 and CWENO4 default to the native double SIMD width of the compiler target for both donor-cell reconstruction and HLLC. Each HLLC lane carries one quadrature point and evaluates the two traces at that point. AVX-512 processes eight points from two adjacent faces, AVX/AVX2 processes one four-point face, and two-lane targets process half a face per vector. A single face at a block edge uses a shorter pack when necessary. HLL and exact recovery run only on exceptional points. To override the donor batch width use `--simd-width=1|2|4|8`. To schedule one or two faces per call use `--hllc-layout=face4|faces`. WENO1 and WENO2 use one midpoint flux per face.

Choose the Riemann solver independently. Unitiger defaults to `--riemann=hllc`. Its HLLC solver uses full Davis wave speeds from both reconstructed states. It falls back to HLL and then to an exact Riemann solve if the approximate state or flux is inadmissible. The ideal gas uses analytic wave curves. Cold WD and ideal gas plus radiation (IPR) use a scalar star-pressure solve with EOS shock Hugoniots and rarefaction isentropes at fixed composition on each side. The auxiliary-field flux is the mass flux times upwind `tau/rho`. WD uses a thermal entropy tracer. IPR recovers temperature from material energy and the species mixture. At each quadrature point the gravitational energy flux is the mass flux times the mean of the two reconstructed specific potentials. Octo-Tiger forms this product from its species-summed mass flux before face averaging and adds its divergence once during gravity coupling. Select `--riemann=legacy` to reproduce the original two-wave flux and energy equation. The HLLC implementation is adapted from [MathLib](https://github.com/dmarce1/mathlib/tree/4bbad342cd6c5d8a223c4f17c4b950663de1f50b/include/mathlib/riemann).

### Octo-Tiger AMR blocks

For an ideal-gas CPU run, `octotiger --config_file=sod.ini --reconstruct=weno3 --time_integrator=rk3` selects CWENO3, full-Davis HLLC, and SSPRK3. Choose the spatial and time methods independently. Octo-Tiger defaults to `legacy` reconstruction and RK3. WENO uses HLLC by default. Select `--hydro_riemann=legacy` for the two-wave solver or `--hydro_riemann=hllc-shock` for the transverse shock correction. The native SIMD width can be overridden with `--hydro_simd_width=1|2|4|8` or `--hydro_hllc_layout=face4|faces`.

Select cold WD with `--eos=wd` or IPR with `--eos=ipr`. Both support WENO1 through WENO4 on the CPU. Cold WD uses degeneracy pressure plus thermal pressure, including a zero-temperature cold state. IPR includes equilibrium radiation pressure and uses `--radiation=off` for separate radiation transport. Run `unitiger convergence --eos=wd` or `unitiger convergence --eos=ipr` for uniform manufactured, Sod shock tube, moving-contact and sinusoidal-contact tests. Select just one with its study name, for example `unitiger mms --eos=ipr`. For graded AMR, `tools/amr_mms_convergence.py build/octotiger --eos wd ipr --orders 3 4 --levels 1 2 --with-uniform --legacy` exercises all three schemes with the same profile and final time.

The reconstruction selects the physical allocation for every hydro block. The startup log reports `hydro_ghost_width`. With an 8³ interior, the resident sizes and the ordinary same-level stencil are

| `--reconstruct` | Ghost cells per side | Cells allocated per hydro field | Ghost cells exchanged per field for a WENO RHS |
|---|---:|---:|---:|
| `weno1` | 1 | 10³ = 1,000 | 384 |
| `weno2` | 2 | 12³ = 1,728 | 768 |
| `weno3` | 2 | 12³ = 1,728 | 1,088 |
| `weno4` | 3 | 14³ = 2,744 | 1,472 |
| `legacy` | 3 | 14³ = 2,744 | Field-dependent |

Select the interblock algorithm with `--hydro_face_exchange=halo|traces`. The default `halo` sends enough cell averages to reconstruct both sides of a boundary face locally. With `traces`, each leaf reconstructs its own side, packs the Gauss states on each shared face, then exchanges them with its same-level leaf neighbors. Both use the same Riemann solver and coarse–fine flux correction. Faces on a physical boundary or next to a different refinement level use the original exterior-donor reconstruction. The allocated block pitch still accommodates those faces. WENO1 sends its piecewise-constant trace directly as the ordinary cell average in either mode.

For an interior 8³ block with six same-level leaf neighbors, the `traces` mode requests 384, 488 and 872 ghost cell averages per field for WENO2, WENO3 and WENO4 respectively, before the optional shock sensor. The second exchange sends 384 face values per field for WENO2 and 1,536 for WENO3 or WENO4. These counts include local neighbors. Actual network traffic depends on where the blocks are placed.

The WENO1 and WENO2 shock sensor adds 96 edge cells on an 8³ block. The final dual-energy update also needs the energy in its first layer of edge and corner cells. Coarse/fine transfers use the same conservative child averages for new blocks and ghost cells. The exchange groups values by destination locality and can send either shared coarse inputs or prolonged children. WENO refinement tags owned cells using centered differences and the tree enforces proper nesting. Radiation keeps its own grid dimensions.

Use `--time_integrator=rk1|rk2|rk3|rk4` for forward Euler, SSPRK2, SSPRK3, or ten-stage SSPRK4. The RK4 full-step CFL scales by its SSP coefficient of six. Silo restarts restore the saved methods unless explicitly overridden. For example, `--restart_filename=final.silo --reconstruct=weno1` loads the saved interiors into one-layer blocks.

For a regression experiment, run once with `-C` to write references, then repeat the same problem, reconstruction, time integrator, Riemann solver, and stop time with `--compare`. Unitiger checks the conserved fields, reconstructed face states, and fluxes after every step and at the final time. A missing or differing reference makes the comparison exit with a failure. Generate fresh references with this version because older files stored incomplete fields. A short stop time keeps per-step reference files small.

### Running the carbuncle problem

`unitiger carbuncle` evolves a stationary Mach 8 ideal-gas shock on a 16 × 16 unit square. The central shock column starts with a downstream volume fraction of 0.7. A displacement alternating by 0.001 cell widths from row to row seeds odd–even decoupling, with a smaller four-row perturbation to excite transverse velocity. The problem holds the upstream and downstream Rankine–Hugoniot states fixed and wraps the transverse direction periodically. Run each solver in its own directory to keep both sets of snapshots.

```sh
mkdir -p baseline corrected
(cd baseline && unitiger carbuncle --riemann=hllc)
(cd corrected && unitiger carbuncle --riemann=hllc-shock)
```

Both commands use CWENO3 and SSPRK3 by default. Add `--reconstruction=weno4` to both commands to compare CWENO4. The default stop time is 0.375, three upstream crossing times. Use `--stop-time` to sample a different evolution time. Each run writes the initial and final states to `Y.0.silo` and `Y.1.silo`. The final diagnostics report the largest alternating density amplitude across rows, normalized by the shock density jump, and the largest absolute transverse velocity, normalized by the upstream speed.

The `hllc-shock` solver checks the two cells adjoining each face. If either cell borders a compressive pressure jump of at least a factor of two along a transverse axis, it selects the two-wave HLL flux at every quadrature point of that face. The detector uses cell-average pressures with the hydro EOS. The flux uses the CWENO left and right traces at their original Gauss points. HLLC handles the other faces, including the faces normal to the propagation of a planar shock. The sensor uses the existing ghost cells and needs no additional grid field. [Correction equations, face stencil and measured Mach 8 results](doc/content/unitiger-carbuncle.md)

### Measuring hydro convergence

Run `unitiger convergence` or `unitiger --convergence` to run all four studies with the selected reconstruction, time integrator and Riemann solver. Each writes its own timestamped report. The following command runs the fourth-order pair on one logical CPU (choose an available CPU on your machine).

```sh
taskset -c 18 unitiger convergence --reconstruction=weno4 --time_integrator=rk4
```

Build Unitiger with the double-precision FFTW3 development library, then run `unitiger --mms` (also `unitiger mms`) from a directory for the results. This runs the selected 3D reconstruction and Riemann solver on a smooth, time-dependent manufactured flow with periodic boundaries. The HLLC study includes the flux of the prescribed potential in both the numerical energy equation and the analytic forcing. Both modes use the same exact fields, with no self-gravity solve or rotation.

The experiment uses the same seeded, low-pass-filtered four-dimensional Fourier spectrum at every resolution. It computes the continuous Euler forcing independently of the hydro stencil and uses cell averages for initialization, forcing, and comparison. The 8³, 16³, and 32³ grids each evolve to time 1. Unitiger clips the last step on each grid to reach that time exactly. The full-step CFL is 1/6 for RK1–RK3 and 1 for RK4.

Each invocation creates a `unitiger-mms-YYYY-MM-DD_HHMMSS.txt` report in the current directory. The report records the reconstruction, time integrator, Riemann solver, build’s Git revision, absolute and relative L1, L2 and L∞ errors, orders between successive grids, and single-thread wall times. Momentum is reported both per component and as a vector. Each completed grid is written immediately. For reproducible timings on Linux, pin the executable to one available logical CPU with `taskset -c`.

### Manufactured solution on a graded octree

The production MMS run exercises HLLC, stage sources, ghost exchange and coarse–fine flux correction. The left half of the unit cube has coarse leaves, and the right half has one finer level. Refinement preserves the position and area of the interface at x = 0. Physical ghosts receive the exact time-dependent cell averages. The manufactured energy source uses the production gravity-free gas energy equation.

```sh
python3 tools/amr_mms_convergence.py build/octotiger --levels 1 2 --orders 1 2 3 4 --with-uniform --output-dir mms-results
```

With 8³ blocks the graded cases use spacings of 1/16 and 1/32, then 1/32 and 1/64. They contain 36 and 288 leaf blocks. The optional uniform controls have spacings of 1/16 and 1/32 throughout. The driver defaults to one worker and WENO3/RK3. Each study writes a timestamped text report with the measured build revision, wall times, absolute and relative norms, and observed orders. It reports errors across the full leaf volume and next to the coarse–fine interface.

To run one graded case, use `octotiger --problem=amr_mms --min_level=1 --max_level=2 --reconstruct=weno3 --time_integrator=rk3 --disable_output=on`. At the final time, the solver writes `production-mms.json` with leaf counts, interface face counts and norms.

The single-thread study at revision `547dfdd3a` measured whole-domain density L1 orders of 0.93, 1.80, 3.03 and 4.27 for WENO1 through WENO4. In the coarse–fine interface strip, WENO3 and WENO4 reached 3.16 and 4.19. [Full convergence report](mms-results/octotiger-amr-mms-2026-12-01_031307.txt) · [Convergence figure](mms-results/octotiger-amr-mms-2026-12-01_031307.png)

### Measuring shock tube convergence

Run `unitiger sod-convergence` (or `unitiger --sod-convergence`) for a planar, one-dimensional Sod shock tube. The diaphragm at the center of [−2.5, 2.5] separates gas initially at rest with density and pressure (1, 1) on the left and (0.125, 0.1) on the right. Unitiger evolves 16, 32, 64, 128, 256, and 512 cells to time 1 with the selected time integrator at full-step CFL 1/6 for RK1–RK3 or 1 for RK4. At this time all waves are inside the domain.

The timestamped `unitiger-sod-convergence-YYYY-MM-DD_HHMMSS.txt` report compares density, momentum, and gas energy with exact cell averages across the rarefaction, contact, and shock. Every study reports orders for L1, L2 and L∞. Absolute L∞ is the largest cell error, and relative L∞ divides it by the largest exact cell magnitude on the same grid. Use `unitiger sod-convergence --riemann=legacy` for the original solver. The existing `unitiger sod` command runs the three-dimensional shock tube and writes snapshots.

### Measuring contact advection

`unitiger contact-discontinuity` and `unitiger contact-wave` run the individual contact studies. Both use pressure 1, constant subsonic velocity 0.5, and an ideal gas with γ = 1.4. The discontinuity on [−2.5, 2.5] starts at the origin between densities 1 and 0.5, reaches x = 0.5 at time 1, and uses transmissive boundaries. The periodic wave on [−0.5, 0.5] has density 1 + 0.1 sin(2π(x − 0.5t)). Both run to time 1 with the same six cell counts as Sod. The reference is the translated profile averaged over each cell, including the cell crossed by the moving jump. Each contact report also gives the maximum deviations from the prescribed pressure and velocity.

## Citing

In publications, please use the following publication to cite Octo-Tiger:

*  Dominic C. Marcello, Sagiv Shiber, Orsola De Marco, Juhan Frank, Geoffrey C. Clayton, Patrick M. Motl, Patrick Diehl, Hartmut Kaiser, "Octo-Tiger: A New, 3D Hydrodynamic Code for Stellar Mergers that uses HPX Parallelisation", accepted for publication in the Monthly Notices of the Royal Astronomical Society, 2021

For more publications, please review Octo-Tigers' [documentation](https://octotiger.stellar-group.org/papers/).


# Funding

## Allocations
 
* Porting Octo-Tiger, an astrophysics program simulating the evolution of star systems based on the fast multipole method on adaptive Octrees, Testbed, Ookami, Stony Brook University
* Porting Octo-Tiger, an astrophysics program simulating the evolution of star systems based on the fast multipole method on adaptive Octrees, Testbed, Fugaku, RIKEN Center for Computational Science 


## License
Distributed under the Boost Software License, Version 1.0. (See 
<http://www.boost.org/LICENSE_1_0.txt>)
