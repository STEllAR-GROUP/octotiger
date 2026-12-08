# Marshak wave regression

The CPU fixture in `marshak.ini` evolves a planar radiation wave to $t=1$ on a
uniform $32^3$ mesh. Gas motion and gravity are disabled. Radiation still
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

The previous update placed two implicit material-source half-steps around
all the SSPRK3 radiation transport substeps. The new update applies Quokka's
PD-ARS scheme on **each radiation substep**. Its second transport evaluation
uses a predictor that already includes matter–radiation exchange. The driver
also evaluates the time-dependent incoming boundary at the two transport
stage times and splits the radiation interval into two halves around hydro
and gravity. These changes affect the wave profile even with gas motion
disabled. The four fields above were the only physical fields that differed
at the snapshot comparison tolerance. [He, Wibking & Krumholz, equations 27–29](https://arxiv.org/pdf/2404.08247#page=5)

| Field | Previous reference relative L1 | PD-ARS relative L1 | Test limit |
| --- | ---: | ---: | ---: |
| `egas` | 0.33362 | 0.06522 | 0.08 |
| `tau`  | 0.37082 | 0.05729 | 0.07 |
| `er`   | 0.34386 | 0.07489 | 0.09 |
| `fx`   | 0.80968 | 0.79890 | 0.85 |

The limits allow some variation above the measured errors on this grid. The
flux has a large amplitude error in both runs. In the first cell next to the
illuminated boundary, PD-ARS gives $F_x=0.22078$ and the analytic solution
gives $0.11947$. The flux limit therefore catches further degradation and
is specific to this resolution.

## Reproducing the reference

The reference in testdata commit `a5e54f3` was generated on MrCharlie with
GCC 13.3, HPX 2.0.0, four HPX threads, and the CPU Release build.
Its SHA-256 is `ce58def39f1167f61c3eb9a502d35be35fe4ff392d6054e06f0705314dd8c482`.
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
