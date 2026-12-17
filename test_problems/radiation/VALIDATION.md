# Radiation problem checks

Configure with `OCTOTIGER_WITH_TESTS=ON` and `OCTOTIGER_WITH_GRIDDIM=8`. From the build directory run

```sh
cmake --build . --target radiation_tests
ctest -L '^radiation_problems$' --output-on-failure
```

| Case | Uniform mesh | Comparison time |
| --- | ---: | ---: |
| `gaussian_pulse` | 32³ | 0.2 |
| `ensman_heating`, `ensman_cooling` | 16³ | 6,000 s |
| `subcritical_shock`, `supercritical_shock` | 16³ | 0.05 s |

Each test runs Octo-Tiger once with two CPU threads in `test_problems/radiation/<case>` below the build directory. The runner overrides both refinement levels and sets the output interval and stop time to the requested end time. The solver keeps its normal timestep limits and radiation subcycling. See `run.log` for solver output. Add `-V` to CTest to see the measured errors and trends for passing cases.

A fresh launch writes `X.0.silo` at time zero and `final.silo` after evolution. Using `--output=initial` stops after writing the initial state. To check saved runs, including finer uniform meshes, use the top-level SILO paths with their data directories in place. For example, from the build directory run

```sh
test_problems/radiation/radiation_problem_check gaussian_pulse \
    /path/to/X.0.silo /path/to/final.silo 0.2
```

The optional last argument checks the final time. The Gaussian comparison always requires 0.2. The checker reads one leaf at a time. It verifies uniform mesh coverage, box size, equal resolution, finite fields, positive density, gas internal energy, entropy tracer and radiation energy, and the bound |F| ≤ (1 + 10⁻¹²)cE.

## Gaussian pulse

The [pulse](STATIC.md) has amplitude 0.01 on a unit background. Linearizing M1 about the isotropic background gives the pressure tensor E I/3 at first order. The reference evolves each Fourier mode of the initial cell averages according to

```text
E'' + 5 E' + |k|² E/3 = 0,     E'(0) = 0
F'  + 5 F  = −∇E/3,            F(0) = 0
```

The centered pulse has reflecting symmetry on each face. The reference uses a periodic cosine expansion through mode min(N/2 − 1, 19) on each axis. The Nyquist coefficient vanishes by symmetry. At finer resolutions the first omitted Gaussian envelope is below 8 × 10⁻¹⁸. The separable evaluation requires no FFT library.

Errors are summed absolute differences divided by the summed absolute reference values. The energy norm subtracts the unit background first, and the flux norm sums all three components. At the initial time the pulse error must be below 10⁻⁹ and flux must vanish. At 0.2 the relative errors must stay below 0.25 in pulse energy and 0.5 in flux. The integral of the excess energy must change by less than 10⁻⁷ relative to its initial value. These tolerances target gross errors against the small-amplitude solution.

## Ensman spheres

The [heating and cooling cases](STATIC.md) check the sign of changes in box-integrated gas plus radiation energy and in the mean radiation temperature of the eight central cells. Heating may gain at most the injected energy of 10³⁸ erg/s times elapsed time, with 1% tolerance. The checker requires stationary material, consistency between heat and its tracer, initial local thermodynamic equilibrium and an increase in central gas temperature during heating.

## Planar shocks

The [shock cases](README.md) check the initial inflow, temperature profile, exact cell averages of T⁴ and advected radiation flux. Across each transverse plane, deviations must stay below 10⁻⁸ relative to the local field for scalar fields, ρ times inflow speed for momentum, and cE for radiation flux. The leftmost cells must compress and decelerate while gas still enters from the right. The short tests check the initial response. Establishing shock criticality requires much longer integrations.

## Removing the M1 limiter impulse

We compared `ad2b43c48` with `862a71b51` on MrCharlie using GCC 13 Release,
8³ cells per block and FP contraction off. The [face correction and
flux opacity](../marshak/PD-ARS.md) affect different regimes. The
Gaussian pulse gave identical relative L1 errors at printed precision
(0.0264844 in energy and 0.0662238 in flux). Both shocks retained zero
reported transverse error and the same wall velocities through 0.05 s.
The central radiation temperatures of the Ensman spheres changed by
less than 3 × 10⁻⁶ K. Their peak flux factors moved from 0.72466 to
0.71877 in heating and from 0.94282 to 0.94489 in cooling. The
[Marshak control](../marshak/REFERENCE.md#conservative-m1-face-correction)
isolates the effect on a steep wave.

For the [level-4 CO/He binary](../dwd_m1/README.md), restart the same
initial model for both revisions. The short comparisons used one HPX
locality pinned to the 12 physical cores on the GPU socket with one
visible Quadro P400. Run each in a separate output directory.

~~~sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 taskset -c 0-11 "$BUILD/octotiger" \
  --hpx:threads=12 --hpx:use-process-mask --hpx:bind=balanced \
  --config_file="$SOURCE/test_problems/dwd_m1/dwd.ini" \
  --max_level=4 --stop_step=1 --rad_kernel="$BACKEND" --max_kernels_fused=8 \
  --restart_filename="$SEED"
~~~

Use scalar, simd and cuda for BACKEND. For ten steps use simd,
cores 0–19, 20 threads and stop_step=9. The table gives solver
seconds including regridding, excluding initial and final checkpoint I/O.
CPU times are single measurements. CUDA ran twice in opposite order.

| Backend | Hydro steps | Radiation substeps | Original | Updated |
| --- | ---: | ---: | ---: | ---: |
| Scalar | 2 | 289 | 35.99 | 34.16 |
| SIMD | 2 | 289 | 33.38 | 30.60 |
| CUDA | 2 | 289 | 139.80, 139.04 | 74.18, 74.03 |
| SIMD | 10 | 1,319 | 115.90 | 110.68 |

Each two-step run reached 0.09168019 s. Scalar, SIMD and CUDA agreed
exactly within each revision across all 305,152 cells in the four
radiation moments, five species densities, gas momentum, energy and
thermal tracer. The ten-step run reached 0.41811908 s, or 0.0082535
orbits, at full light speed and automatic timesteps. The maximum flux
factor changed from approximately 1 to 0.989673. The volume-weighted
relative L1 changes were 7.33 × 10⁻⁶ in radiation energy and
6.68 × 10⁻⁶ in flux using the Euclidean vector norm. Among cells with
at least half their original density in filler, the flux change was
1.61%. These differences measure sensitivity to the model. The binary
has no analytic reference. The minimum tracer stayed positive at
0.55627 while 90,142 cells still had negative total gas energy.
