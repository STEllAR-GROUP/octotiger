# Plane-parallel Helmholtz hydro

`helmholtz_planar` instantiates OctoTiger's legacy Unitiger hydro operator in one dimension.
It uses the production PPM reconstruction, contact detector, HLL flux, RK coefficients
and dual-energy update. Gravity and radiation are disabled. The domain is one centimetre
long with its center at zero. Periodic acoustic waves and composition contacts conserve
the fluxes through the two ends. The affine problems use outflow boundaries and sample
only the center before information from those boundaries can arrive.

Run the full sweep from the OctoTiger source tree:

```sh
python3 test_problems/helmholtz/planar/check.py /path/to/build/test_problems/helmholtz_planar results.json
```

The output contains the signed relative errors, conservation errors, actual fraction of
face evaluations using the tracer, and fraction of cell updates eligible to refresh it.
`--quick` runs the acoustic matrix at 32/64 cells, the pair-rich deformations at 64 cells,
and the 64-cell contact. The full sweep uses 32/64/128 cells throughout. It runs the eight
pure-carbon thermodynamic states, plus a helium state and a 50/50 (by mass) C/O state.

The acoustic wave has relative density amplitude `1e-5`. We initialize a right-going
isentropic sinusoid, evolve a quarter period, measure the phase of the density mode,
and compare its speed with the Timmes Newtonian adiabatic sound speed. The profile error
is the mean absolute density perturbation error divided by the initial amplitude.

The affine velocity is `v = a*x` with `|a| = 0.8*c0`. After `0.12/c0` seconds the
unperturbed center has density `rho0/(1+a*t)`. Within `|x| < 0.06 cm` we compare the
mean to the constant-material-entropy state. Standard switches are `0.001/0.1`. A second
run uses `1.01/2` to keep the fallback active and suppress refresh without a bulk boost.
For that case the test also independently predicts the pressure and temperature obtained
from `tau/rho = constant`. Both errors are recorded. A numerically accurate advection of
the tracer can still produce a physically inaccurate isentrope. The reported specific
energy divided by `cv*T` quantifies the temperature sensitivity of the inversion.

The contact is pressure-balanced helium at `1e4 g/cm^3, 5e7 K` and pure carbon at
`1.1e4 g/cm^3`. Its material velocity is 0.2 times the greater sound speed. At a
displacement of 0.05 cm we measure pressure fluctuations, velocity fluctuations relative
to the material speed (in sound-speed units), and the mass, species, momentum and total
energy inventories of the periodic domain.

## Reference data

`reference.json` contains Timmes Fortran states in CGS. We add the ion and full electron/
positron terms. We compute the Newtonian sound speed as
`sqrt(P_rho + T * (P_T/rho)^2 / cv)`. Finite density changes are compared at constant
Timmes entropy; this integrates the material adiabat `de/d(rho)=P/rho^2`. The tracer
reference separately inverts the specific energy `e0*(rho/rho0)^(gamma-1)` with
`gamma=5/3` and the OctoTiger lower temperature limit of 3000 K. The reference uses the
Timmes distributed free-energy table. Small interpolation differences against OctoTiger's
finer free-energy grid can be visible when the temperature recovery is ill-conditioned.

To regenerate the fixture using the built Fortran reference in
[dmarce1/helmholtz](https://github.com/dmarce1/helmholtz):

```sh
python3 test_problems/helmholtz/planar/reference.py /path/to/helmholtz test_problems/helmholtz/planar/reference.json
```

For custom profiles, the executable accepts `EOS boundary t_end switch1 switch2` and
16, 32, 64, 128, 256, or 512 rows on standard input. Each row contains density, internal
energy density, x velocity and the He/C/O mass fractions in CGS. It emits a CSV profile
beginning with `x,rho,` and a step/counter summary on standard error. In that profile,
`eint` is the internal energy density recovered from total energy. Pressure and
temperature use the active dual-energy switch.

## Accuracy measured on the CPU legacy solver

At 128 cells per wavelength, the ten wave-speed errors were +0.00256% to +0.00293%.
For every state, the density profile's normalized L1 error decreased from about
0.00831 at 32 cells to 0.00065–0.00067 at 128 cells. In the moving helium/carbon
contact, the 128-cell peak pressure fluctuation was 0.0214%, the maximum spurious
velocity was 0.0231% of the sound speed and mass, species, momentum and total
energy were conserved to within 1.8e-15 relative. The mean pressure error decreased
with refinement. The peak pointwise pressure error did not decrease monotonically.

All twenty 128-cell conservative deformation cases (ten materials/states in both
directions) tracked the physical adiabat to within 0.0018% in pressure and 0.329%
in temperature. All faces used the conservative energy, and every cell was eligible
to refresh the tracer. With the tracer forced on, every face used it and no cell
qualified for a refresh. Twelve of those twenty cases exceeded 1% relative error
in temperature or pressure against the physical adiabat, even though they matched
the independently predicted tracer law within 0.0012% in temperature and 0.0020%
in pressure.

| Forced fallback at 128 cells | Timmes temperature (K) | Evolved temperature (K) | Pressure error |
|---|---:|---:|---:|
| Carbon at 1e9 g/cm³ and 1e7 K, compressed | 1.0693e7 | 2.0039e9 | +3.873% |
| Same state, expanded | 9.4095e6 | 3000 | −0.0139% |
| Carbon at 1e4 g/cm³ and 2e9 K, compressed | 2.0461e9 | 2.0636e9 | +5.052% |
| Same state, expanded | 1.9595e9 | 1.9447e9 | −4.394% |

The regression exit status covers the conservative adiabat and agreement with the
specified tracer law. The script also reports the physical accuracy of both energy
paths (1% criterion) under `adiabatic_accuracy`. Use `--require-adiabatic` to make
departures from that physical criterion return a failure status as well.
