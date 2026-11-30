# General-EOS shock tubes

These tests evolve the OctoTiger planar hydro driver with three materials regimes and
an ideal-gas control. The ideal and Helmholtz classical tubes start at the same
density and temperature. Their pressures differ slightly. All four tubes start
at rest, with pure carbon on both sides and a diaphragm at the center of a
one-centimeter domain. The run ends when the fastest wave reaches 0.38 cm.

| Tube | Left density (g/cm³) | Left temperature (K) | Right density (g/cm³) | Right temperature (K) |
| --- | ---: | ---: | ---: | ---: |
| Ideal-gas or Helmholtz classical | 1 | 10⁷ | 0.125 | 8 × 10⁶ |
| Electron degeneracy transition | 10⁵ | 7 × 10⁸ | 10⁴ | 10⁷ |
| Pair production | 2 × 10⁴ | 2 × 10⁹ | 10⁴ | 6 × 10⁸ |

The reference uses the [Timmes Fortran EOS](https://cococubed.com/code_pages/eos.shtml).
Its ideal ions and electron–positron terms match OctoTiger's material closure.
It computes the Newtonian sound speed from the material derivatives. OctoTiger
and the Fortran distribution interpolate their respective shipped tables, which
have different spacings.

For the left rarefaction, the reference integrates
\(d\rho/dp=1/c^2\), \(d\ln T/d\ln\rho=P_T/(\rho c_v)\), and
\(du/dp=-1/(\rho c)\) along the adiabat. Inside the fan it solves
\(x/t=u-c\). For the right shock, the specific internal energy jump is
\(e_*-e_R=(p_*+p_R)(1/\rho_R-1/\rho_*)/2\).
Continuity of pressure and velocity at the contact closes the system.
The driver checks the independent gamma-law formulas for star pressure and shock
speed before comparing the ideal control. The approach follows the general-EOS
wave construction in [Zingale & Katz (2015)](https://arxiv.org/abs/1501.01923).

Build the planar driver and a checkout of the [Timmes reference package](https://github.com/dmarce1/helmholtz)
with its Fortran validation option. The scripts need Python, NumPy and SciPy.
From the OctoTiger source root, run the following commands, replacing the paths
with the local build and output locations.

```sh
export HPX_USE_GUARD_PAGES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 test_problems/helmholtz/shocks/run.py \
    --timmes-root /path/to/helmholtz --driver /path/to/helmholtz_planar \
    --output /path/to/results
python3 test_problems/helmholtz/shocks/timing.py \
    --solutions /path/to/results/solutions.json --driver /path/to/helmholtz_planar \
    --output /path/to/results/timings.json
```

Each accuracy run writes a cell-centered profile and the driver's step counters.
The JSON records the reference wave states, shock speed from the final pressure
half-height crossing, median pressure, density and velocity over the middle half
of the shocked plateau, and global and fan-only mean absolute profile errors.
Density error is scaled by the left density, pressure by the initial pressure
jump, and fan density by its end-to-end jump. Errors compare point samples at
cell centers. The finest-grid acceptance criteria are two cells for the shock
offset and 3% for the postshock medians. The global and fan errors must improve
from the coarsest to finest mesh.

For each timing pair the ideal gas receives the same initial density and
pressure as Helmholtz. Each EOS takes its own CFL steps to the same final time.
The script alternates run order, discards an initial evolution of each EOS,
and reports three evolution-time samples, their medians, and microseconds per
cell per completed hydro step. The evolution timer starts after table loading
and excludes profile output. Pin the command to the intended CPU and use the
same Release executable for both closures.
