# Program Options

## Pan DG hydrodynamics in Unitiger

`unitiger --hydro=pan_dg` evolves the five conserved ideal-gas Euler fields on
a uniform three-dimensional Cartesian mesh. It implements the hydrodynamic part
of Pan, Chen, Qiu, and Xiong's scheme at zero gravity. Each field has 20
total-degree cubic Legendre modes per cell. Four-point Gauss quadrature in each
active direction integrates the volume fluxes and the face HLLC fluxes.
SSPRK3 advances the coefficients with three stages per timestep. The spatial
discretization is fourth order for smooth flows and the time integrator is
third order. [Pan et al., equations 3.2–3.9 and sections 3.5–3.6](https://arxiv.org/html/2510.04112v1#S3)

```sh
unitiger --hydro=pan_dg --backend=simd --threads=4 --cells=32 --time=0.02
unitiger --hydro=pan_dg --backend=cuda --cells=32 --time=0.02
unitiger --hydro=pan_dg --problem=sod --cells=16 --gamma=1.4 --time=0.05
```

The default problem is an oblique entropy wave on the periodic cube
`[-1,1]³`. Use `--boundary=analytic` to supply exact exterior traces for the
smooth-wave comparison. The Sod problem uses the same periodic cube, with two
Riemann interfaces, and enables oscillation elimination and positivity limiting
at every stage. `--oe=on|off` selects the stage filter explicitly on periodic
meshes. `--steps=N` fixes the timestep at the requested final time divided by
`N`. By default the driver chooses a fixed timestep from the initial problem's
signal speed. `--threads` selects OpenMP workers for the SIMD advance.

The wave output includes the volume-mean absolute density error for cell
averages (`density_l1`) and for the full polynomial sampled at volume quadrature
points (`density_dg_l1`). `seconds` measures all RK stages, including final CUDA
synchronization, with projection and host/device transfers outside the timer.
The three-scheme comparison also records whole-process elapsed time.
[Convergence and benchmark results](../../test_problems/pan_hydro_comparison.md)

## Inspecting hydro ghost zones in SILO

Set `silo_ghost_zones=1` in a configuration file or pass
`--silo_ghost_zones=1` on the command line to include a diagnostic hydro mesh in
SILO output. The default is `0`, which leaves the existing output unchanged.

The diagnostic mesh is named `hydro_ghosts/mesh`. Each leaf block includes its
interior cells and all `H_BW` stored ghost layers on each side, at their actual
coordinates. Hydro variables use their existing names under `hydro_ghosts/`,
for example `hydro_ghosts/rho_1`. The accompanying zone-centered fields are:

| Field | Meaning |
| --- | --- |
| `hydro_ghosts/is_ghost` | `0` for an interior cell and `1` for a ghost cell. |
| `hydro_ghosts/ghost_region` | `0` for the interior and `1` through `26` for the six face, twelve edge, and eight corner regions. |
| `hydro_ghosts/level` | Refinement level of the block storing the cell. |

For each axis, define the direction `s` as `-1` below the block's owned range,
`0` within it, and `+1` above it. Region codes use
`q = (sx + 1) + 3 * (sy + 1) + 9 * (sz + 1)`: the interior has code `0`;
otherwise the code is `q + 1` when `q < 13`, or `q` when `q > 13`.
Thus `is_ghost` is `ghost_region != 0`, and `level` repeats the storing block's
refinement level throughout its interior and halo. Coordinates and hydro fields
use the same units as ordinary output; these diagnostic labels are dimensionless.

Neighboring blocks overlap in this mesh. This is intentional: a block's stored
ghost value and its neighbor's owned value can differ, and both are useful for
debugging. SILO ghost metadata identifies the non-owned layers. Gravity and
radiation fields are not extended. The ordinary mesh, its variable names, and
the restart layout remain unchanged; restart loading ignores the diagnostic
namespace.

Ghost output records the hydro arrays as stored when output is taken. It does
not refresh boundaries before writing. Depending on the solver stage, particular
fields or parts of the halo may be stale or only partially populated. This also
applies to physical boundaries and coarse/fine boundaries. Interpret the values
in the context of that output stage; enabling this option does not promise a
fresh halo.

The diagnostic namespace records
`snapshot_policy=stored_at_output_request_no_halo_refresh`. This describes the
sampling policy, not a guarantee of time validity for every stored field.

In VisIt, plot a variable from `hydro_ghosts/` and apply the
[InverseGhostZone operator](https://visit-sphinx-github-user-manual.readthedocs.io/en/v3.3.3/using_visit/Operators/OperatorTypes/InverseGhostZone_operator.html)
to inspect ghost cells. Use domain selection to isolate a block and avoid
ambiguous overlapping values. A separate ordinary plot can show the owned cells
for comparison. The `ghost_region` field can select a particular face, edge, or
corner with a Threshold operator. VisIt interaction has not been validated in a
GUI as part of this change.

## Deprecated SILO offsets

`silo_offset_x`, `silo_offset_y`, and `silo_offset_z` remain accepted, default to
`0`, and retain their previous behavior. They shift the source indices used to
write hydro values on the ordinary output mesh: output cell `(i,j,k)` reads
hydro cell `(i-silo_offset_x,j-silo_offset_y,k-silo_offset_z)`. Mesh coordinates,
gravity, and radiation are not shifted. Nonzero offsets produce a startup
deprecation warning recommending `silo_ghost_zones=1` for ghost inspection.

The diagnostic `hydro_ghosts` mesh always uses the actual stored cell coordinates
and values; these legacy offsets do not shift it. Existing offset-based workflows
continue to work, but use the new option when inspecting ghost zones.
