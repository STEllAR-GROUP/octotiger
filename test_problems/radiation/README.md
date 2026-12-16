# M1 verification problems

These five benchmarks use the production transport and PD-ARS stage
update with the physical speed of light. To run all five short checks,
see [validation and error measures](VALIDATION.md). Each configuration
is also a standalone input to Octo-Tiger.

| Case | Physical comparison |
|---|---|
| [Gaussian pulse](gaussian_pulse.ini) | Propagation and scattering against a [linearized M1 solution](VALIDATION.md) |
| [Heating sphere](ensman_heating.ini) | Response to a brighter central source |
| [Cooling sphere](ensman_cooling.ini) | Evolution after the central source switches off |
| [Subcritical shock](subcritical_shock.ini) | Relatively cool gas ahead of the shock |
| [Supercritical shock](supercritical_shock.ini) | Hot radiative precursor |

The [static cases](STATIC.md) keep the material at rest. With zero
velocity the implicit radiation flux update reduces to division by
1 + c χ Δt. The spheres exchange heat through the same bracketed
energy solver used for coupled M1. Static material has no recoil or
mechanical work. This specialized source step runs on the host for
all transport backends. The shocks evolve the gas and radiation
together and use the selected backend for both kernels.

## Planar radiative shocks

These tests adapt the subcritical and supercritical shocks from
[Ensman (1994), sections 5.1 and 5.2](https://doi.org/10.1086/173889).
They use the Cartesian setup in `hpxr2c_radiation` at `393d5de64`.
A stationary, reflecting left wall takes the place of the moving piston
in the spherical calculation. Both tests use the physical speed of light.

| Configuration | Initial gas velocity | Comparison time |
| --- | ---: | ---: |
| [subcritical_shock.ini](subcritical_shock.ini) | −6 km/s | 38,300 s |
| [supercritical_shock.ini](supercritical_shock.ini) | −20 km/s | 7,500 s |

### Short run

Run each case in its own empty output directory. Replace the paths below
with the executable and one configuration file.

```sh
/path/to/octotiger --config_file=/path/to/subcritical_shock.ini \
    --stop_time=0.05 --hard_dt=0.01
```

This advances to 0.05 s with hydro steps capped at 0.01 s. Compare the initial
and final SILO files for planar symmetry, positive gas and radiation
energies, and a radiation flux magnitude no larger than cE. Expect gas
to accumulate near the left wall. A short run checks the initial response.
Developing a radiative precursor takes much longer.

Omit both step overrides to run to the configured comparison time. At
32 cells per axis and a radiation Courant number of 0.2, a full run takes
roughly 2.6 million radiation substeps for the subcritical case or 514,000
for the supercritical case. Increase both refinement levels together to
resolve the shock structure.

### Initial and boundary data

The cube spans ±3.5 × 10¹⁰ cm on each axis. Fully ionized hydrogen has
initial density 7.78 × 10⁻¹⁰ g/cm³, γ = 5/3 and μ = 0.5. Pure absorption
sets both mean extinction coefficients to ρ times
(3.115 × 10⁻¹⁰)/(7.78 × 10⁻¹⁰) cm²/g.

The gas temperature falls linearly from 85 K at the wall to 10 K at the
right reservoir. The initial radiation moments use the exact cell average
of that profile's fourth power. For center temperature T and temperature
change d over half a cell,

```text
E  = (4σ/c) (T⁴ + 2T²d² + d⁴/5)
Fx = (4/3) vx E
Fy = Fz = 0
```

The left wall reverses normal gas momentum and radiation flux. The right
boundary holds the initial 10 K inflow state fixed. Transverse faces copy
the nearest interior state without clipping the flux.

### Profile checks

Compare gas and radiation temperatures and signed normal radiation flux
along x. In the subcritical case, gas ahead of the shock stays cooler than
the downstream equilibrium plateau. In the supercritical case, the
precursor approaches the cooled downstream temperature and a gas
temperature spike can remain at the front. Figures 9 and 13 of Ensman
give qualitative comparisons. The geometry and transport closure differ
from the original calculation, so absolute shock positions and temperatures
can differ.
