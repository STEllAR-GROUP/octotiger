# Starting a double white dwarf with full-speed M1

This case exercises **startup and checkpoint restart**. The gas and gravity evolve,
the radiation propagates at the physical speed of light, and both absorption
and scattering are active. The case is too coarse and the atmosphere too far
from equilibrium for luminosity or mass-transfer estimates.

## Run

Use a Release CPU build with radiation enabled, 8 cells per block edge,
at least 15 hydro fields, and the VC gravity kernels. The MrCharlie build
uses C++20, GCC 13, HPX, SILO and FP contraction off. Load the runtime
library environment for that build. From the repository root, run

```bash
export HPX_NUM_WORKER_THREADS=20
exe=/path/to/build/octotiger
case_dir=test_problems/dwd_m1
"$case_dir/run.sh" "$exe" startup
"$case_dir/run.sh" "$exe" continued startup/final.silo 50
```

The first command creates a new directory, runs SCF, writes the CGS state
to `initial.silo`, then evolves from it for 50 steps. The second command
runs another 50 steps from the evolved state. To skip SCF, supply an
existing `initial.silo` as the third argument. Keep each SILO file together
with its matching `.silo.data` directory. Use a new output directory each
time. Step numbers restart at zero, while physical time and orbital phase
continue. The launch script converts the requested step count to Octo-Tiger's
inclusive stop index and checks the last index in `step.dat`. It then
[checks the timestep log](check-cfl.awk) for a disabled hydro cap, full
light speed, agreement between the winning signal and a leaf width, and
the smallest number of equal radiation substeps satisfying the light
crossing limit. To check a saved level-4 ten-step run independently, use

```bash
awk -v steps=10 -f "$case_dir/check-cfl.awk" run.log
```

The check validates the schedule given the reported signal. It cannot
recover the signal at every face from a log.

Set `DWD_RAD_KERNEL=simd` or `DWD_RAD_KERNEL=cuda` on either launch script
to choose the [radiation kernels](../marshak/KERNELS.md) during evolution.
The default is `scalar`. For comparisons, start each backend from the same
`initial.silo`. Each output directory contains the selected `rad_kernel` and
the solver time in `run.log`.

The default setup is an undriven 1.0 + 0.7 solar-mass carbon binary with
donor fill 0.99. The cold SCF density profile is retained. The optional
`radiation_temperature=10000` in `scf.init` assigns a common initial gas
temperature to the stars and filler after CGS conversion. The radiation
starts in local thermal equilibrium with zero flux. Omitting that setting
retains the original SCF heat. Existing radiation checkpoints retain their
moments on restart.

`clight_retard=1` gives physical c. The hydro CFL selects the timestep and
radiation subcycles within each hydro step. To run a tracer-only diagnostic, use

```bash
DWD_TRACER_ONLY=1 "$case_dir/run.sh" "$exe" control startup/initial.silo 50
```

This sets both dual-energy thresholds to one. It can suppress shock heating.
Use it to isolate the effect of total-energy synchronization. Compare snapshots at
matched physical times because the hydro timesteps can diverge.

## Check the saved state

The small read-only checker scans one leaf at a time. Build it from the
repository root with SILO development files and the WD math object from
the same CMake build.

```bash
build=$(dirname "$exe")
g++ -std=c++17 -O2 -DNDEBUG -ffp-contract=off -I. -DOCTOTIGER_HAVE_WD_ASINH \
    "$case_dir/dwd_audit.cpp" \
    "$build/CMakeFiles/octotiger_wd_asinh.dir/third_party/core-math/asinh.c.o" \
    -lsiloh5 -o dwd_check
./dwd_check startup/initial.silo > startup/initial.json
./dwd_check startup/final.silo > startup/final.json
./dwd_check continued/final.silo > continued/final.json
./dwd_check control/final.silo 1 > control/final.json
```

The exit status tests moment admissibility, finite fields, positive density,
tracer, selected source temperature and radiation energy, nonnegative species,
subluminal gas speed, and the presence of both stars. The flux tolerance
is 1e-12 in |F|/(c E). It only measures saved cell averages. Check
`positive_gas_energy`, `negative_egas_cells`, `negative_egas_mass_g` and
`raw_nonpositive_cells` separately. The raw thermal remainder subtracts
kinetic and cold WD energy from total gas energy. The M1 source uses the
tracer when that remainder is unreliable. A positive source temperature
can therefore coexist with negative conservative gas energy.

## Numerical scope

The [PD-ARS solver](../marshak/PD-ARS.md) performs two transport
stages per radiation substep. Each stage includes an implicit local
matter solve. The full-speed DWD setups use the default radiation CFL
of 0.2. The hydro setting `cfl=0.4` is independent.
To exercise the upper radiation CFL setting on the level-4 model, run

```bash
DWD_RAD_CFL=0.3333333333333333 \
    "$case_dir/run-level4.sh" "$exe" cfl-test level4/initial.silo 5
```

The M1 CFL line in the log reports the winning hydro signal, hydro step,
finest spacing, angular frequency, light speed, substep count and radiation
step. The [timestep calculation](../marshak/PD-ARS.md#timestep-and-controls)
includes the acoustic contribution from trapped radiation. Earlier runs
with fixed caps of 0.0005 s at level 3 or 0.00025 s at level 4 describe
a different timing regime.

The [mixed-frame source solve](../marshak/PD-ARS.md#mixed-frame-coupling-through-second-order-in-vc)
includes the quadratic velocity terms needed in dynamic diffusion.
It brackets final radiation energy directly and retains
the accepted moments and heat. When a trial has |F| > c E, the source
limits flux and applies the opposite impulse to the gas. It charges the
additional kinetic work to radiation as an elastic exchange. This last
step is a numerical closure choice. The local limiter count is logged at
powers of two. Covered cells receive restricted moments and never supply
a second implicit gas solve. Source tests include cold absorption, an
absorbing beam, and elastic recoil in very dilute gas.

The original split-solver runs kept the default dual-energy switches. At 0.025 s
on MrCharlie the standard run reached 8.89e7 K, while the tracer control
peaked at 1.003e4 K. Both had cells with negative gas energy. Treat the
temperature difference as a warning about the hydro atmosphere. A light
curve would also need to distinguish the artificial filler from stellar
material. The checker splits cells by which supplies at least half the
mass, assigning ties to filler.

### Open physics review — recoil from the M1 flux limiter

**The elastic treatment of the limiter impulse remains unvalidated.**
When an implicit trial exceeds `|F| = c E`, the
[shared source solver](../../octotiger/radiation/source_solve.hpp) reduces the
flux magnitude and transfers the corresponding momentum to the gas.
Commit `589c35bb2` assigns the extra kinetic work to radiation. This
changes the source equations whenever the limiter activates.

Even at rest, for fixed temperature, a backward Euler source step gives
E′ = (E + k_P aᵣ T⁴)/(1 + k_P) and F′ = F/(1 + k_R), with k = c Δt χ.
For sufficiently weak emission and k_P > k_R, a realizable input
can therefore yield |F′| > c E′. Adding the velocity terms preserves
moving LTE but cannot remove this static source of limiter activations.

The original level-3 carbon run failed at step 28. At a density of
1.19e-12 g/cm³, the impulse drove the selected gas heat from 27.69 to
−12.58 erg/cm³. The [elastic recoil test](../marshak/implicit.cpp)
checks the accounting under the chosen assumption. Whether a numerical
flux correction should impart that impulse to the gas is still open.

Before interpreting atmospheric acceleration or luminosity, trace the
first violation through the transport stages and the unconstrained source
update. Measure the momentum and work due solely to limiting, separately
for stellar material and filler, and compare with a discretization that
preserves the flux bound without this correction.

## Level 4 with carbon–oxygen cores and helium envelopes

Use `run-level4.sh` in place of `run.sh` for a new SCF model at level 4
(128 cells across the box at the finest spacing). The run defaults to 100
hydro steps with automatic radiation subcycling. Continue with the same script and a matching
level-4 checkpoint. A restart restores the saved composition, so an old
carbon checkpoint cannot initialize the layered model.

The core tracers represent equal masses of carbon and oxygen. This common
merger approximation, used for example in [helium-bearing binary models](https://doi.org/10.3847/1538-4357/ae8788),
preserves the mixture's fully ionized particle count with mean ion mass
96/7 and charge 48/7. Carbon and oxygen advect together. Both envelopes
and the separate numerical filler use helium. The filler contributes to
opacity and is excluded from the measured envelope masses.

[Romero et al. (2013), Table 1](https://doi.org/10.1088/0004-637X/779/1/58)
give helium mass fractions of 10^(-3.11) and 10^(-2.12) for nearby 0.998 and
0.705 solar-mass evolutionary models. The SCF targets these fractions via
density cuts. The grid discretizes the cuts. Use the measured core and
envelope masses in the initial audit. This two-zone model omits thin
hydrogen skins and composition gradients. It keeps the original 10,000 K
initialization for a controlled startup test.
