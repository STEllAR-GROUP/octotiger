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

Each test runs Octo-Tiger once with two CPU threads in `test_problems/radiation/<case>` below the build directory. The runner overrides both refinement levels and sets the output interval and maximum step to the requested end time. The solver keeps its normal timestep limits and radiation subcycling. See `run.log` for solver output. Add `-V` to CTest to see the measured errors and trends for passing cases.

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
