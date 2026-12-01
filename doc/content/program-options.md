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
