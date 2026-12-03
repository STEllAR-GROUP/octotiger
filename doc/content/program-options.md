# Program Options

## Hydro boundary exchange

With `optimize_local_communication=0`, set
`staged_hydro_exchange=1` to send hydro halos through face neighbors in three
stages. The x packets contain owned face cells. The y packets add the x ghost
strips from the first stage. The z packets add the x and y strips and the xy
corners. An interior block sends six same-level packets per exchange, two per
stage. Physical boundaries and parent–child transfers use their usual routines.
By default the solver completes the entire halo before computing the block's hydro fluxes.

For a direct comparison, run the same configuration with
`staged_hydro_exchange=0` (the default). It sends directly to each of the
26 neighbors of an interior block. On an adaptive mesh, a fine edge or corner
neighbor can exist across a gap in the same-level face route. In that case the
source sends that edge or corner directly. Ghost cells with a coarser source
use the same parent data and interpolation in both modes.

### Four-node Queen Bee comparison

On December 3, 2026, Slurm job `1227213` ran commit `9445d9ac2` on
`qbd381` through `qbd384`. Each node hosted one MPI locality with 32 HPX
threads pinned to physical cores. A uniform level-3 Sod problem had 512 leaf
blocks of 8³ cells. Both runs used the same executable, whole-block legacy CPU
hydro, CFL 0.4 and `optimize_local_communication=0`, with gravity, diagnostics
and output disabled. The direct run went first. Only the exchange flag changed.

| Measurement | Direct | Staged x, y, z | Reduction |
|---|---:|---:|---:|
| Mean wall time per step, steps 6–10 | 226.7 ms | 206.1 ms | 9.1% |
| MPI_Isend calls, entire launch | 61,747 | 35,372 | 42.7% |
| MPI_Isend payload bytes, entire launch | 682,875,504 | 574,011,864 | 15.9% |

The driver timed the second batch of five distributed steps after five warmup
steps. All ten reported simulation times and step sizes matched. The MPI
counters include startup and other solver traffic. These measurements cover
one paired run on this mesh and rank placement.

### Eight-node Queen Bee comparison

Slurm job `1227271` repeated the same A/B on `qbd381` through `qbd388`
with the same executable and the same 512 leaf blocks. This gave 64 leaf
blocks per node on average. The direct run again went first, followed by the
staged run. All ten reported simulation times and step sizes matched across
both modes and both node counts.

| Measurement | Direct | Staged x, y, z | Reduction |
|---|---:|---:|---:|
| Mean wall time per step, steps 6–10 | 137.24 ms | 136.54 ms | 0.51% |
| MPI_Isend calls, entire launch | 118,351 | 64,096 | 45.8% |
| MPI_Isend payload bytes, entire launch | 975,897,822 | 712,325,985 | 27.0% |

Staging saved 0.70 ms per step in this pair, compared with 20.56 ms on four
nodes. The single short eight-node run leaves the timing effectively tied.

### Adaptive Queen Bee comparison

On December 3, 2026, Slurm job `1227438` ran all four pairs in 2 minutes
30 seconds with commit `b0cdcc5aa`. The 5° Sod shock used 4,169 subgrids,
including 3,648 leaves. Its 2,816 fine faces touched 704 coarse faces. The
tree had 77,792 directed same-level neighbors. Staging used 21,384 face sends
and 188 direct edge or corner sends per same-level halo exchange. The
[input file](../../test_problems/sod/sod_amr_exchange.ini) reproduces the case.

Each node hosted one MPI rank with 32 pinned HPX workers. Each pair ran direct
first, then staged, using the same executable. Five warmup steps ended with a
regrid. The next two steps were timed together by the distributed driver. The
mesh counts and physical timesteps matched in all eight launches.

| Nodes | Direct s/step | Staged s/step | Staged time change | MPI_Isend calls, direct → staged | MPI_Isend payload MB, direct → staged |
|---:|---:|---:|---:|---:|---:|
| 1 | 4.6332 | 4.3373 | −6.4% | 0 → 0 | 0 → 0 |
| 2 | 2.3841 | 2.3471 | −1.5% | 69,297 → 38,869 | 592.3 → 579.7 |
| 4 | 1.1808 | 1.2226 | +3.5% | 163,549 → 89,274 | 1,277.8 → 1,006.4 |
| 8 | 0.6374 | 0.6275 | −1.6% | 442,343 → 224,720 | 3,942.3 → 2,453.2 |

MPI counters cover the whole launch and MB denotes one million bytes. Staging
reduced traffic at every distributed node count. The direction of the timing
difference varied across these short pairs.

### Computing hydro fluxes during the staged exchange

Set `piecemeal_hydro=1` with `staged_hydro_exchange=1`,
`optimize_local_communication=0`, `hydro_host_kernel_type=LEGACY` and
`hydro_device_kernel_type=OFF`. For a timing comparison, change only
`piecemeal_hydro` to `0` to run whole-block hydro with the same exchange.

Each Runge–Kutta hydro stage seeds the three directional flux registers with
the current cell state. After posting the x sends, the solver starts the
interior reconstruction. It then processes newly available stencils after x,
after y, and after the final boundary fills. On a fully surrounded 8³ leaf the
four sets of newly available owned reconstruction centers and completed faces are

| Halos available | New owned centers | Newly completed faces |
|---|---|---:|
| Interior only | 4 × 4 × 4 | 144 |
| x | Two 2 × 4 × 4 slabs | 192 |
| x and y, including xy | Two 8 × 2 × 4 slabs | 432 |
| Full halo | Two 8 × 8 × 2 slabs | 960 |

Each directional pair is reconstructed once per center. A face keeps the first
side's quadrature states until the second side is available, then writes its
integrated flux into the register. Neighboring stencils share primitive values
and evaluate some of the same intermediate PPM slopes. Physical boundaries,
coarse interpolation, and direct edge or corner packets can delay affected
stencils until the last stage. Flux correction and the conservative update use
the complete set of fluxes.

### Piecemeal hydro on Queen Bee

On December 3, 2026, Slurm job `1227644` ran the same 4,169-subgrid AMR
Sod case (3,648 leaves) with solver revision `e5853a8e5`. Both modes used
staged face exchange, one MPI rank and 32 pinned HPX workers per node. At each
node count the whole-block run went first, followed by the piecemeal run on
the same nodes. Only `piecemeal_hydro` changed. Each measurement averages the
two synchronized steps after five warmups and a regrid. All eight launches
finished in one two-minute allocation.

| Nodes | Whole block (s/step) | Piecemeal (s/step) | Time saved | Highest rank peak RSS, whole → piecemeal (GiB) |
|---:|---:|---:|---:|---:|
| 1 | 4.1793 | 2.1667 | 48.2% | 7.19 → 7.78 |
| 2 | 2.4494 | 1.3746 | 43.9% | 4.78 → 4.94 |
| 4 | 1.2014 | 0.7015 | 41.6% | 3.31 → 3.02 |
| 8 | 0.6227 | 0.3862 | 38.0% | 2.37 → 2.16 |

Both modes reported the same mesh, physical timesteps and CFL diagnostics
within every pair. The one-node run had zero MPI sends. Across 2, 4 and 8
nodes the measured whole-launch `MPI_Isend` payload totals differed by less
than 0.08% within each pair. The timing includes changes in local flux
computation and scheduling as well as overlap with halo exchange.

In a separate two-rank adaptive-CFL test, all six reported timestep sizes
agreed. The final owned and stored ghost fields matched bit-for-bit across a regrid. The phase
regression compares every flux register to its seed or the whole-block flux
after each halo arrival, including a uniform state with tied CFL speeds.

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
