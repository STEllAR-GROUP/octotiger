# Helmholtz hydro and self-gravity validation

These tests cover the material equation of state in Octo-Tiger's legacy CPU hydrodynamics. The reference adds Timmes's ideal-ion and electron/positron contributions and uses the Newtonian sound speed. Radiation is off throughout the hydrodynamic campaign. The Fortran reference and the full application solve independently.

## Hydro results

The 153 planar evolutions comprise 30 acoustic waves, 120 affine compressions or expansions, and three moving composition contacts. A further 12 shock tubes cover three resolutions and four EOS/initial-state combinations. A full three-dimensional shock run with eight leaf blocks reproduced the 16-cell planar density, longitudinal momentum, total energy, pressure and temperature profiles to within 4.5e-13 of each field's peak. Both transverse momenta stayed zero.

At 128 cells per wavelength the largest phase-speed error was 0.00293%. The density profile error decreased at both refinements for every background. For the compression tests below, density increased by 10.6%. In expansion it decreased by 8.76%. The last two columns compare temperature recovered from the continuously advected tracer with the physical constant-entropy Timmes solution.

| Initial material and regime | Density (g/cm³) | Temperature (K) | Acoustic speed error | Tracer T / adiabatic T, compression | Tracer T / adiabatic T, expansion |
|---|---:|---:|---:|---:|---:|
| C, classical | 1 | 1e7 | +0.00288% | 1.0001 | 0.99989 |
| C, cold nonrelativistic degeneracy | 1e4 | 1e6 | +0.00292% | 1.0621 | 0.94648 |
| C, partial degeneracy | 1e4 | 5e7 | +0.00292% | 1.0010 | 0.99911 |
| C, onset of relativistic degeneracy | 2e6 | 1e7 | +0.00292% | 4.9069 | 0.00031850 |
| C, strong relativistic degeneracy | 1e9 | 1e7 | +0.00293% | 187.40 | 0.00031883 |
| C, onset of pair production | 1e4 | 1e9 | +0.00279% | 1.0044 | 0.99562 |
| C, pair-rich | 1e4 | 2e9 | +0.00281% | 1.0085 | 0.99245 |
| C, hot relativistic | 2.8e9 | 3.25e10 | +0.00256% | 1.0114 | 0.98960 |
| He, partial degeneracy | 1e4 | 5e7 | +0.00292% | 1.0008 | 0.99933 |
| 50/50 C/O by mass | 2e6 | 1e7 | +0.00292% | 5.2683 | 0.00031844 |

**Conserved energy passed the deformation tests.** All 20 finest-grid deformations recovered the physical adiabat within 0.0018% in pressure and 0.329% in temperature. With the tracer forced active and refresh disabled, 12 of the same 20 exceeded 1% in pressure or temperature. The measured tracer evolution agreed with the independently computed tracer law within 0.0020% in pressure and 0.0012% in temperature. Its defining relation is internal energy density $u=\tau^\gamma$. Advecting $\tau$ as a density keeps $u/\rho^\gamma$ constant along the flow. Physical adiabatic motion obeys $d\ln u/d\ln\rho=1+P/u$, which varies across these regimes. For pair-rich carbon, compression raised the tracer pressure 5.05% above the reference.

At 128 cells, the initially pressure-balanced moving He/C contact gave a maximum pressure excursion of 0.0214%, and the maximum spurious speed was 0.0231% of the reference sound speed. Periodic-domain mass, species, momentum and total energy were conserved to 1.8e-15 relative. Its mean pressure error decreased on refinement.

All 12 shock evolutions reached the requested end time. At 512 cells, the shock speed errors against the independent general-EOS Riemann solution were 0.082% for classical carbon, 0.168% across the degeneracy transition and 0.185% across pair production. The greatest error in a postshock density plateau was 0.477%. The pressure, density and rarefaction-profile errors decreased on refinement. The independent Riemann solver also passed a closed-form ideal-gas control. [Planar methods and fixtures](planar/README.md) · [Shock-tube initial states and reference solver](shocks/README.md)

## White dwarfs with self-gravity

The existing cold-WD control passed its ten short-run physical checks. The finite-temperature calculations used new pure-carbon models with mass 1 M☉, central temperature 1e7 K, an isentropic interior, and an outer envelope at the 3000 K EOS floor. The rotating model has equatorial radius 6085 km, polar radius 5778 km, and angular velocity 0.23027 rad/s, or 30% of equatorial breakup. It evolved on an inertial grid. The spherical model has radius 5724 km. The continuum virial residual was below 6e-6 of the binding energy in both initial models.

**Both stars failed the central temperature criterion at every resolution.** Each production-CFL run evolved for two steps. We stopped each trajectory when the core temperature or floor-mass test failed. The intended ten dynamical times for the sphere and two rotation periods for the rotating star were not reached. We repeated the 25- and 50-cell runs with smaller timesteps, matching the elapsed physical time of the 100-cell run separately for each star. The table compares these matched-time measurements. Percent changes use each grid's measured initial state.

| Model | Cells across diameter | Elapsed (s) | Central density change | Central T (MK) | Dense core mass at 3000 K | Mass-weighted dense core T change |
|---|---:|---:|---:|---:|---:|---:|
| Sphere | 25 | 0.02127852 | -1.042% | 50.95 | 38.01% | +23.128% |
| Sphere | 50 | 0.02127852 | -0.460% | 35.93 | 2.691% | -0.330% |
| Sphere | 100 | 0.02127852 | -0.176% | 22.28 | 0.001552% | -0.073% |
| Rotating | 25 | 0.02268139 | -1.064% | 49.02 | 35.34% | +21.340% |
| Rotating | 50 | 0.02268139 | -0.470% | 35.13 | 1.207% | -0.507% |
| Rotating | 100 | 0.02268139 | -0.178% | 21.99 | 0.01625% | -0.066% |

The center is the mean of the eight innermost cells. The dense core contains cells above 1% of the continuum central density. At 100 cells across, the mass-weighted temperature inside 0.1 equatorial radii increased by 3.64% in the sphere and 3.37% in the rotating star. Inside 0.25 radii the corresponding changes were −0.087% and −0.083%. Both finest initial meshes had zero dense-core mass at the temperature floor.

In the 100-cell rotating star, the equatorial and polar 1%-density contour radii moved by −0.00474% and −0.00306%. Total energy changed by +1.07e-13 relative and conserved axial angular momentum by −1.73e-9. At the final checkpoint all dense-core cell centers selected the conserved energy. An independent Timmes evaluation at the local densities identified the same mass below the energy corresponding to 3000 K as the stellar output placed at the floor. These checkpoint measurements establish a local thermal-energy error even when global integrals and stellar shape are accurate. The recorded fallback fraction describes saved cell centers. Reconstructed faces and intermediate RK states were not instrumented in the star.

## Timings on Sagan

These are full Octo-Tiger Release runs on one AMD Ryzen 9 3900X physical core, using GCC 13.4, the LEGACY hydro kernel for both EOS choices, a fixed 16³ mesh with eight 8³ leaves, three RK stages, five species slots, no radiation and no checkpoint output. Each pair used identical initial conserved fields and advanced six steps of 0.004 code time units. Each table entry is the median of three runs, using the mean wall time of steps 2–6 within each run. HPX reported the same pinned worker CPU in every process. The timings exclude launch, table initialization and output.

| Full application workload | Ideal gas (s/step) | Helmholtz (s/step) | Helmholtz / ideal |
|---|---:|---:|---:|
| Dilute carbon shock | 0.191 | 0.782 | 4.09× |
| Pair-producing carbon shock | 0.193 | 1.733 | 8.99× |
| Spherical blast, gravity off | 0.195 | 0.497 | 2.54× |
| Rotating white dwarf, gravity on | 0.324 | 1.991 | 6.14× |

The blast initializes the ambient internal energy below the Helmholtz temperature floor. Most cells there take the floor branch, which reduces the inversion cost. The gravity timing used the same finite-temperature rotating-star input for both EOS choices. The ideal-gas run measures cost on that input. The equilibrium model was constructed with Helmholtz.

The planar hydro timing used 256 cells and three interleaved measured pairs per case after a warm-up pair. Both EOS choices started with equal pressure and density and integrated to the same physical time using their own CFL steps. The values below are microseconds per cell per completed three-stage RK step. They isolate the one-dimensional hydro evolution from Octo-Tiger scheduling, gravity, output and table loading.

| Planar shock | Ideal gas (µs) | Helmholtz (µs) | Cell-step ratio | Steps (ideal / Helmholtz) | Evolution time (s, ideal / Helmholtz) |
|---|---:|---:|---:|---:|---:|
| Classical | 0.610 | 7.222 | 11.84× | 304 / 303 | 0.0474 / 0.560 |
| Degeneracy transition | 0.614 | 10.864 | 17.69× | 324 / 329 | 0.0510 / 0.915 |
| Pair-producing | 0.611 | 17.110 | 27.99× | 376 / 387 | 0.0588 / 1.695 |

Measured samples are available for the [planar hydro sweep](results/planar.json), [shock convergence](results/shocks.json), [stellar evolution](stars/stellar_results.json), [full application timings](results/application_timing.json) and [planar timings](results/planar_timing.json).

## Reproduction

On a test-enabled grid-size-8 build, the following commands run the Helmholtz regressions, the full planar accuracy sweep, and the fixed-work application timings. Set the binary, model and output paths for the local checkout and choose an available CPU. The full planar report includes an independent physical-adiabat verdict for both energy paths. The `--require-adiabatic` invocation below returns a failure for the measured tracer departures. The stellar campaign provides a separate equilibrium acceptance check.

```sh
export HPX_USE_GUARD_PAGES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ctest --test-dir "$build" -R 'test_problems.cpu.helmholtz' --output-on-failure
python3 test_problems/helmholtz/planar/check.py \
    "$build/test_problems/helmholtz_planar" "$results/planar.json" --require-adiabatic
taskset -c "$cpu" python3 test_problems/helmholtz/benchmark.py \
    "$build/octotiger" "$results/timings" dilute_shock pair_shock blast rotating_star \
    --star-model "$models/rotating"
```

The planar regression uses a frozen Timmes reference fixture. Regenerating the general-EOS Riemann solutions and stellar models requires the Fortran reference. The three-dimensional slice comparison and spherical smoke use NumPy and a shared Silo library. [White-dwarf model and run commands](stars/README.md) · [Planar reference generator](planar/reference.py) · [Full-application benchmark](benchmark.py)
