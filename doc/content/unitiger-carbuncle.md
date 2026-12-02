# Unitiger’s transverse HLL correction for grid-aligned shocks

Select `--riemann=hllc-shock` to enable the correction. Consider a planar shock propagating along `x`. Its pressure jump is along `x`, while odd–even density striping is a difference between neighboring rows along `y`. At their common `y`-face, HLLC can see equal pressures and zero normal velocity. Those states form a stationary contact, so HLLC gives zero mass flux even when the rows have different densities. This is the reason to look for a shock *beside* the face where extra dissipation is needed. Multidimensional pressure sensing for HLLC has also been studied by Simon and Mandal. [Simon and Mandal](https://arxiv.org/abs/1803.04954)

## Decide once per face

At each Runge–Kutta stage, take a face with normal along axis `n` and adjacent cells `L` and `R`. For each of those cells, examine its immediate neighbors along every axis `d` perpendicular to `n`. In 2D this gives four cell pairs, in 3D eight. For each pair, let `a` be the cell at the lower coordinate and `b` the cell at the higher coordinate. The two tests must hold on the **same pair**.

1. **Compression.** The velocity component along the pair decreases, `u_d(a) > u_d(b)`, where `u_d = momentum_d / density`.
2. **Pressure jump.** The larger pressure is at least twice the smaller pressure. With positive pressures, the code checks `abs(p(a) - p(b)) >= min(p(a), p(b))`.

Use the equation of state on the **cell-averaged conserved state**. For an ideal gas, compute pressure from gas energy minus kinetic energy, using the cell’s entropy tracer when the existing dual-energy switch fires. If any pair passes both tests, mark the face for HLL. With no qualifying pair, keep HLLC. The 1D case always keeps HLLC. This tests only existing ghost-cell data and allocates no sensor field. [Detector implementation](../../octotiger/unitiger/shock_sensor.hpp)

For a planar shock propagating along `x`, this marks nearby `y`-faces and, in 3D, `z`-faces. The `x`-faces retain HLLC. An isolated constant-pressure contact leaves the detector off even with a large density jump. The factor of two is a **per-neighbor threshold**. A broad shock can span a large total pressure change while each adjacent pair stays below the threshold.

## Compute the flux on a marked face

CWENO3 and CWENO4 each supply left and right reconstructed states at the same face Gauss points. Keep the reconstruction, nonlinear weights, positivity limiter and quadrature. On a marked face, use the existing checked two-wave HLL solver at **each** point. The flux uses the reconstructed point states, even though the detector used cell averages. Average the two point fluxes in 2D or the four in 3D. Each physical face gets its own decision, including when the eight-lane path processes two faces together. [Face integration](../../octotiger/unitiger/reconstruction_flux.hpp)

At one Gauss point, let `vL` and `vR` be the left and right normal velocities relative to the face and `cL` and `cR` the sound speeds. Use the same Davis bounds as HLLC. For the conserved Euler fields and their moving-face physical fluxes, the calculation is

```text
SL = min(vL - cL, vR - cR)
SR = max(vL + cL, vR + cR)

SL >= 0       F = FL
SR <= 0       F = FR
SL < 0 < SR   F = (SR*FL - SL*FR + SL*SR*(UR - UL)) / (SR - SL)
```

For the stationary row-to-row contact with symmetric speeds `SL = -a` and `SR = a`, the HLL mass flux reduces to `-a * (rhoR - rhoL) / 2`. Mass flows from the denser reconstructed trace toward the lighter one, damping the stripe. Unitiger uses that mass flux to choose the donor for species, the entropy tracer and potential. Its angular-momentum flux uses the numerical momentum flux and the Gauss-point position. Selecting HLL for a marked face leaves the admissibility-fallback counters available for actual failed solves. [Riemann flux and field transport](../../octotiger/unitiger/riemann.hpp)

## Reproduce the measured effect

Run the commands in separate directories so both sets of Silo snapshots are retained.

```sh
mkdir -p baseline corrected
(cd baseline && unitiger carbuncle --riemann=hllc)
(cd corrected && unitiger carbuncle --riemann=hllc-shock)
```

The default case is a stationary Mach 8 shock on a 16 × 16 unit square with fixed normal reservoirs and periodic transverse boundaries. The initial transition column contains 70% downstream gas. The alternating shock displacement is 0.001 cell widths with a smaller four-row component. SSPRK3 evolves the solution to time 0.375, three upstream box crossings. To repeat with CWENO4, add `--reconstruction=weno4` to both commands. Each run prints initial and final diagnostics and writes `Y.0.silo` and `Y.1.silo`. [Problem definition](../../src/unitiger/carbuncle.cpp)

The measured quantity below is the maximum over shock-normal columns of the absolute alternating row sum of density, divided by the number of rows and by the upstream-to-downstream density jump. Thus 0.001 means 0.1% of the shock jump.

| Reconstruction | Initial amplitude | Final HLLC | Final HLLC with correction |
| --- | ---: | ---: | ---: |
| CWENO3 | 0.001 | 0.0959808 | 0.0000046962 |
| CWENO4 | 0.001 | 0.0983717 | 0.0000045353 |

Subcell shock position matters. In the original subcell-position study, a 50% downstream fraction let plain HLLC damp the seed for both reconstructions over the same interval. The 70% case exposes growth with both. The regression checks growth with plain HLLC, damping with the correction and preservation of the unseeded front’s alternating density amplitude at roundoff. These measurements cover this stationary grid-aligned shock. [Evolved regression](../../test_problems/unitiger_carbuncle.cpp)
