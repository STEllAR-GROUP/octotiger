# Program Options

## Grey M1 radiation

Set `radiation=on` and `rad_implicit=on` for transport and matter coupling.
With `rad_implicit=off`, only transport advances the radiation moments.
The four fields are radiation energy density `er` and physical fluxes `fx`,
`fy`, and `fz`. Set `clight_rsla` to the ratio of physical to transport light
speed, $c/\hat c$. Its default of one uses the physical speed of light.

The transport solver reconstructs $E$ and $\mathbf F/(cE)$ along each face
normal with monotone PPM. A face falls back to both donor cell averages
when either reconstructed energy is nonpositive or either reduced flux
reaches unit magnitude. HLL uses the Levermore M1 pressure tensor and
frozen-Eddington wave speeds. [Quokka transport method](https://academic.oup.com/mnras/article/512/1/1430/6530656)

Each radiation substep uses a PD-ARS predictor and corrector. Their local
backward-Euler solves use intervals $\Delta t$ and $\Delta t/2$.
The mixed-frame source includes terms through order $(v/c)^2$, uses the
Planck mean for energy exchange and the Rosseland mean for momentum
exchange, and evaluates both at the updated thermal state. The conserved
source sums are $E_{\rm gas}+(c/\hat c)E$ and
$\rho\mathbf v+\mathbf F/(c\hat c)$. The Marshak problem constrains the
material to remain at rest and uses its linear thermal exchange law.
[Quokka IMEX scheme and four-force equations](https://arxiv.org/abs/2404.08247)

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
