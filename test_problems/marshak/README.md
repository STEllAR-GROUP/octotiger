# Marshak wave regression

The CPU fixture in `marshak.ini` evolves a planar radiation wave to $t=1$ on a
uniform $32^3$ mesh with $\Delta x=1/32$. Gas motion and gravity are disabled. Radiation still
exchanges energy with the material. Two tests use the same final state.

- `test_problems.cpu.marshak.diff` compares every physical field and the mesh
  with `octotiger-testdata/marshak.silo` at the existing Silo tolerance.
- `test_problems.cpu.marshak.accuracy` compares gas energy (`egas`), the
  thermal energy tracer (`tau`), radiation energy (`er`), and radiation flux
  along the wave (`fx`) with the cell-centered solution from
  `marshak_wave_analytic`. It reads `analytic.silo.data/0.silo` written by
  the run and uses no stored numerical reference. On this uniform mesh the
  relative volume-weighted L1 error is `sum(abs(numerical - analytic)) /
  sum(abs(analytic))` over all 32,768 cells.

## Why the numerical reference changed

The fixture now uses face-normal PPM and the frozen-Eddington HLL flux.
The incident radiation data are prescribed at the illuminated face. Each
ghost cell mirrors the corresponding interior cell average about those
data, with its flux limited to $cE$ before reconstruction.

The stationary source sets $a_R T^4=e_{\rm gas}$, which requires
$\epsilon=1$ in the Su–Olson diffusion solution. The earlier analytic
reference used $\epsilon=16$ and therefore a different material heat
capacity. At $t=1$ the coupled diffusion length is about 0.041.
Changing `xscale` from 1 to 0.5 halves the cell width and leaves the
far boundary more than 24 diffusion lengths from the illuminated face.
[Su & Olson (1996)](https://www.sciencedirect.com/science/article/pii/0022407396845249)

| Field | Quokka M1 relative L1 | Test limit |
| --- | ---: | ---: |
| `egas` | 0.03387 | 0.08 |
| `tau`  | 0.03459 | 0.07 |
| `er`   | 0.03358 | 0.09 |
| `fx`   | 0.03174 | 0.15 |

## Earlier time-integration regression

The figures below describe the previous fixture at $\Delta x=1/16$ with
the earlier analytic material law.

The previous update placed two implicit material-source half-steps around
all the SSPRK3 radiation transport substeps. The new update applies Quokka's
PD-ARS scheme on **each radiation substep**. Its second transport evaluation
uses a predictor that already includes matter–radiation exchange. The driver
also evaluates the time-dependent incoming boundary at the two transport
stage times and splits the radiation interval into two halves around hydro
and gravity. These changes affect the wave profile even with gas motion
disabled. The four fields above were the only physical fields that differed
at the snapshot comparison tolerance. [He, Wibking & Krumholz, equations 27–29](https://arxiv.org/pdf/2404.08247#page=5)

The first PD-ARS reference (`a5e54f3`) let the material accelerate inside
the implicit solve and reset its momentum to zero afterward. The current
Marshak solve holds the velocity at zero throughout each stage. With constant
opacity and stationary material the stage flux damps as
$F^{n+1}=F^*/(1+\hat c\,\kappa\,h)$, where $h$ is the implicit stage duration.
The gas and radiation continue exchanging thermal energy.

| Field | SSPRK3 relative L1 | PD-ARS, momentum reset afterward | PD-ARS, stationary throughout | Test limit |
| --- | ---: | ---: | ---: | ---: |
| `egas` | 0.33362 | 0.06522 | 0.06025 | 0.08 |
| `tau`  | 0.37082 | 0.05729 | 0.06878 | 0.07 |
| `er`   | 0.34386 | 0.07489 | 0.05679 | 0.09 |
| `fx`   | 0.80968 | 0.79890 | 0.13013 | 0.15 |

Holding the gas at rest removed 83.7% of the PD-ARS flux error on this grid.
In the first cell next to the illuminated boundary, $F_x$ changed from
0.22078 to 0.10947, compared with the analytic value of 0.11947.

## Reproducing the reference

The reference in testdata commit `ae9e08c` was generated on MrCharlie with
GCC 13.3, HPX 2.0.0, four HPX threads, and the CPU Release build.
Its SHA-256 is `30eec5a16caba229c5828bd51c3a9dbe32ca9136092f5f25b0495ecd7adedc0d`.
The Silo regression compares field values, so different object write orders
or runtime metadata can produce a different checksum on regeneration.

Use a CPU Release build with tests enabled, `OCTOTIGER_WITH_GRIDDIM=8`, and
an initialized testdata submodule. From the OctoTiger source root, run the
fixture and check its analytic accuracy before copying the numerical leaf
data. A second run checks the stored snapshot independently.

```sh
export HPX_USE_GUARD_PAGES=0 HPX_NUM_THREADS=4
ctest --test-dir build -R '^test_problems\.cpu\.marshak\.accuracy$' --output-on-failure
cp build/test_problems/marshak/final.silo.data/0.silo octotiger-testdata/marshak.silo
ctest --test-dir build -R '^test_problems\.cpu\.marshak(\.|$)' --output-on-failure
```
