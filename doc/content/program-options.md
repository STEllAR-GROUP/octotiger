# Program Options

## Gravity source moments

`--fmm_expansion_degree=3` selects the default cubic expansion.
`--fmm_expansion_degree=4` adds the hexadecapole (degree four) to the
source moments and local potential. Nine coefficients suffice at this
degree because the Newtonian kernel obeys Laplace's equation away from
the source. In the differential-operator basis this gives
`∂zz = -∂xx - ∂yy`, leaving five fourth derivatives without a z index
and four with one z index. Both moment layouts use these nine coefficients.

`--fmm_expansion_degree=5` also includes the eleven independent degree-five
coefficients in both the source and local expansions.

| Source coefficients per cell | Degree 3 | Degree 4 | Degree 5 |
| --- | ---: | ---: | ---: |
| Cartesian lower moments (default) | 20 | 29 | 40 |
| Trace-free lower moments (`--gravity_stf=true`) | 16 | 25 | 36 |

Both higher degrees apply the same opening criterion and AMR direct-pair lists
at a given `--theta`. With `--correct_am_grav=true`, the correction contracts the
highest-degree mutual moment with one higher derivative of the potential.
At degree five this includes the quadrupole–octupole terms and requires
sixth derivatives to conserve angular momentum.
The [gravity expansion benchmark](gravity-expansion/index.html) compares both
degree-three layouts and compact degrees four and five against direct
summation and analytic uniform-sphere and polytrope forces. It also includes
CPU and native CUDA solve timings at θ = 0.50 and 0.34.

Set `--gravity_stf=true` to store and exchange five quadrupole and seven
octupole components per source cell. The default, `--gravity_stf=false`,
stores six and ten. Both layouts include the mass and three dipole components.
With trace-free storage at degree three, interaction kernels read the 16 source coefficients
directly. Root interactions read the source field in place, and neighbor
buffers carry one plane per stored coefficient. The local potential expansion
still has 20 coefficients.

`--correct_am_grav` controls the angular momentum correction in either
layout. At degree three, the trace-free moments give the same
uncorrected forces to roundoff. With the correction enabled, removing the
octupole trace changes the force along the line between interacting cell
centers and preserves their net torque.

## Gravity at coarse–fine boundaries

At a coarse–fine AMR boundary, pairs that fail the multipole acceptance
criterion use the actual eight fine-cell masses and their centers. The
coarse cell and the fine cells receive opposite, central pair forces;
these direct interactions need no angular momentum correction. Accepted
far interactions retain the multipole expansion and its optional correction.
This applies to both source layouts and to both density and density-derivative
gravity solves.

The extra boundary masses are packed into existing upward, neighbor, and
downward messages, without adding message exchanges. Cell indices and
positions are implicit in cached mesh geometry. Only masses needed by the
opened pairs are transmitted.
