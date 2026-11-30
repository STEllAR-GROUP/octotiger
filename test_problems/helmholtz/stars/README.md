# Finite-temperature white dwarf tests

These tests evolve a pure-carbon, one-solar-mass star with self-gravity and hydrodynamics. The central temperature is $10^7$ K. Radiation is off. The two models are spherical and uniformly rotating at $0.3\sqrt{GM/R_{\rm eq}^3}$. Both use an inertial frame and the normal dual-energy switches. The input file supplies the physical angular velocity.

The measured model residuals, checkpoint integrals and pass/fail decisions are available in [the campaign results](stellar_results.json). All six natural-CFL pilots crossed the thermal failure threshold. The coarse and intermediate grids were also run to the final physical time of the corresponding finest pilot.

## Equilibrium model

`model.py` samples the independent Timmes Fortran EOS for the sum of the ideal-ion and electron/positron pressures, specific energies and entropies. It fixes the interior physical specific entropy to the value at the central density and temperature. Where the isentrope crosses 3000 K, the model uses an isothermal envelope. The outer boundary is at $10^{-4}\,\mathrm{g\,cm^{-3}}$. OctoTiger supplies its own tagged atmosphere outside. The energy tracer is initialized by OctoTiger as `tau = (rho * e)^(1/gamma)`.

The code integrates $dH=dP/\rho$, solves the spherical enthalpy/mass ODE for the target mass, and iterates the axisymmetric Euler–Poisson equilibrium. The isolated Poisson integral uses 1001 radial samples, 32 angular quadrature points and even Legendre multipoles through degree 12. Each iteration enforces the specified mass and updates the angular velocity using the current equatorial radius. The final residuals include the interior RMS gradient of $H+\Phi-\Omega^2 R^2/2$ and the scalar virial error. The axisymmetric binary stores density and internal energy density in code units for OctoTiger's `ROTATING_STAR` initializer.

Fortran is required only to regenerate reference models. The following commands use a checkout of [the Timmes reference wrapper](https://github.com/dmarce1/helmholtz), GNU Fortran, NumPy and SciPy. Run them from this directory with the two paths set to the reference checkout and a scratch directory. Choose a CPU allocation before launching applications. Use an optimized OctoTiger grid8 build with gravity enabled.

```sh
python3 prepare_reference.py "$TIMMES_ROOT" "$WORK/oracle"
OPENBLAS_NUM_THREADS=1 python3 model.py \
    --fortran "$WORK/oracle/material_oracle" --table-dir "$WORK/oracle" \
    --columns "$TIMMES_ROOT/tests/reference_columns.json" --output "$WORK/models" \
    --smoke-archive "$WORK/sphere_smoke.zip"
```

The reference adapter reads this branch's 1081-by-401 free-energy table. The original reader also expects auxiliary electron tables. This adapter skips those absent inputs and uses only the three material quantities derived from the free energy. The model generator writes the table, driver and column-definition SHA-256 hashes in `material.json`. The default model binary has a half-width of 400 samples. The checked-in `sphere_smoke.zip` contains the spherical fixture sampled with a half-width of 48. Its ordinary CTest only needs Python, NumPy and Silo.

## Run and measure

Start each resolution independently with a two-step health check. Supported campaign resolutions are 25, 50 and 100 finest cells per equatorial diameter. Use `rotating` in place of `sphere` for the spinning model.

```sh
python3 evolve.py --binary "$OCTOTIGER" --model "$WORK/models/sphere" \
    --output "$WORK/sphere25" --cells 25 --threads 2 --stop-step 1
python3 analyze.py "$WORK/models/sphere" "$WORK/sphere25/X.0.silo" \
    "$WORK/sphere25/final.silo" --material "$WORK/models/material.npz" \
    --output "$WORK/sphere25/metrics.json" --require-thermal-health
```

The pilot validator returns a failing exit status if it trips a thermal gate. Its JSON records the measurements and individual checks. The two-step run uses the full production hydro, gravity, AMR, timestep selector and boundary treatment. It writes a checkpoint. For a thermally healthy run, continue in a fresh directory with the same resolution. The runner copies the input checkpoint’s data directory because the Silo master uses relative paths and OctoTiger writes its final output under the same name. The default endpoints are ten dynamical times for the sphere and two periods for the rotating star. A dynamical time is `sqrt(R_eq^3 / (G*M))`.

```sh
python3 evolve.py --binary "$OCTOTIGER" --model "$WORK/models/sphere" \
    --output "$WORK/sphere25_continued" --cells 25 --threads 2 \
    --restart "$WORK/sphere25/final.silo"
python3 analyze.py "$WORK/models/sphere" "$WORK/sphere25/X.0.silo" \
    "$WORK/sphere25_continued/final.silo" --material "$WORK/models/material.npz" \
    --output "$WORK/sphere25_continued/metrics.json" --require-equilibrium
```

Compare each later checkpoint to the original initial state. `--require-equilibrium` returns a failure if the duration is incomplete, central density or measured radii drift more than 1%, more than 1% of the dense-core mass reaches the 3000 K floor, or central or mass-weighted core temperature changes by more than 10%. The short smoke CTest separately tests mass and energy conservation and the ability to advance the hydro+gravity solver and prints the thermal diagnostics.

Metrics integrate only leaf cells using physical CGS mesh volumes. The core uses a fixed cutoff at 1% of the continuum central density. The polar and equatorial radii in `metrics.json` locate this same density contour along the central grid lines. The radii in `model.json` locate the outer enthalpy boundary of the continuum model. The shape test compares the same contour between snapshots. The diagnostics include both species tracer masses, `Egas + rho*Phi/2`, the separate orbital and evolved z-angular momenta, virial residual, normalized meridional speeds, temperature, pressure and tracer fallback. The optional `--material` checks cell energy against independent Timmes energy at 3000 K. The innermost eight cells define central temperature and density. Separate mass-weighted temperatures within 10% and 25% of the equatorial radius measure the extent of a central change. The discrete Euler force residual uses centered pressure gradients within each leaf's interior, the saved gravitational acceleration and the imposed rigid rotation.

The cold `STAR + WD` control has its own configuration and validator in [wd_equilibrium](../../wd_equilibrium/README.md).

For an equal-time comparison, use the fine-grid final physical time divided by twice the model's code time unit as the two-step `--hard-dt` ceiling on each coarser grid. Confirm that each final Silo time matches the fine result.
