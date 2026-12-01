# Program Options

## Gravity source moments

Set `--gravity_stf=true` to store and exchange five quadrupole and seven
octupole components per source cell. The default, `--gravity_stf=false`,
stores six and ten. Both layouts include the mass and three dipole components.
With trace-free storage, interaction kernels read the 16 source coefficients
directly. Root interactions read the source field in place, and neighbor
buffers carry one plane per stored coefficient. The local potential expansion
still has 20 coefficients.

`--correct_am_grav` controls the angular momentum correction in either
layout. For Newtonian interactions, the trace-free moments give the same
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
