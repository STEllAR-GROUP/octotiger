# Hydro boundary exchange and conservative AMR for WENO1–4

Implementation plan for Octo-Tiger's block-structured Cartesian octree. All hydro levels advance with one timestep. Each block receives cell averages and constructs both states for its boundary Riemann solves. The companion [reconstruction handoff](weno4.md) defines the 15-cell CWENO3, 33-cell CWENO4, frozen primitive differences, and face Gauss points.

## Runtime interface

| Option | Definition |
|---|---|
| `--reconstruct=legacy` | Default. Use the existing reconstruction, flux, quadrature, field widths, and AMR path. |
| `--reconstruct=weno1` | Constant conserved state in each cell, one midpoint HLLC flux per face. |
| `--reconstruct=weno2` | Componentwise two-argument minmod of primitive differences on each coordinate axis. Use the normal slope and one midpoint HLLC flux per face. Use all three slopes for prolongation. |
| `--reconstruct=weno3` | Total-degree quadratic CWENO on the center, six axial neighbors, and eight body diagonals. Four HLLC fluxes per face at the tensor Gauss points. |
| `--reconstruct=weno4` | Total-degree cubic CWENO on the surrounding 27 cells and six axial neighbors two cells away. Same four face points. |
| `--time_integrator=rk1,rk2,rk3,rk4` | Four independent choices. Forward Euler, SSPRK(2,2), SSPRK(3,3), and SSPRK(10,4), respectively. Default to `rk3` for compatibility with the current master build. |
| `--time_integrator=ssp_multistep` | Integrate the existing third-order multistep/RK3 hybrid from `codex/ssp_regrid_cfl` (local commit `16c5a2540`). Carry over its step acceptance, RK3 startup/fallback, restart history, regrid policy, and radiation fallback. Accept the branch's existing uppercase option spellings. |

Midpoint quadrature for WENO2 is a design choice. It suffices for second order and saves twelve edge strips when the trace limiter uses only its normal slope. If a future cell-wide limiter reads transverse slopes for that trace, include those dependencies too. If four Gauss points are requested for WENO2, the exact footprint changes as described below. The integrator and reconstruction can be selected independently. Expose the effective choices and any hybrid fallback in the run log.

## Exactly which same-level cells to exchange

Let the owned block be the integer cube of side N. For each of its faces, add the first exterior layer of cell centers opposite the owned face cells. For each flux, enumerate the cell averages read by each trace, take the union over the block's faces and interior fluxes, and remove owned cells. Each exterior face center only needs to reconstruct its trace on the face facing the block. Exterior edge and corner cells supply inputs to those reconstructions. Reconstructing six more faces about every ghost center would enlarge the footprint unnecessarily.

Depth 1 is the first cell outside a block. A face depth spans an entire owned tangential plane. An edge depth pair spans the owned interval in the third dimension. Corner triples specify individual cells. Face, edge, and corner classes are disjoint.

| Reconstruction | Depths per face | Depth pairs per edge | Depth triples per corner | Unique cells per block per active field | At N=8 |
|---|---|---|---|---:|---:|
| WENO1 | 1 | — | — | 6N² | 384 |
| WENO2, midpoint | 1, 2 | — | — | 12N² | 768 |
| CWENO3 | 1, 2 | (1,1), (1,2), (2,1) | (1,1,1) and permutations of (2,1,1) | 12N² + 36N + 32 | 1,088 |
| CWENO4 | 1, 2, 3 | Same as CWENO3 | Same as CWENO3 | 18N² + 36N + 32 | 1,472 |

For CWENO3 the exterior center's body diagonals reach one more cell in its face-normal direction. CWENO4's extra axial offsets add a third face plane. They cannot reach depth two in two exterior directions simultaneously. WENO2 with four Gauss points would add just (1,1) on each edge, or 12N more cells. A full three-deep box around an 8³ block contains 2,232 exterior cells.

These are hydro state requirements on an interior block. Physical boundary cells are generated locally. Same-locality transfers use direct access or copies. Derive the active field groups from the full reconstruction, EOS, HLLC, passive scalar, and auxiliary-field reads. In particular, a shared nonlinear weight or admissibility check can couple fields. Retain special legacy/energy-only masks on the paths where their field dependencies hold.

## Runtime halo width and existing code

Keep the physical hydro allocation, strides, and interior origin at `H_BW=3` initially. Select the **logical exchange footprint** at runtime. Cache ordered index spans by scheme, field group, block size, direction, and topology. Use the same spans for local copies, HPX pack/unpack, and accelerator gather/scatter. Negotiate the plan when creating or moving blocks. Reuse its ordering at every stage. This avoids transmitting cell indices per value. Dispatch the reconstruction once per block/kernel launch. Both kernels must use the allocation's pitch even when only one or two layers have been filled.

In the current tree, `H_BW` sets array extents, linear indices, shadow-grid pitches, and accelerator buffer shapes. A rectangular boundary of a single width per field/direction also overpacks the WENO3/4 edges and corners. Coarse donor scratch should be sized from the actual donor union, independently of the fine ghost allocation. If resident memory justifies a later change, specialize a hydro layout for allocated widths 1, 2, and 3 and dispatch at block construction. Audit device kernels, geometry, full-field serialization, and restart layout before enabling that optimization. The runtime integrator also reaches beyond the RK loop. Replace uses of compile-time stage counts in RK combinations, promise-ring indexing, and buffer lifetimes. A low-storage ten-stage update still needs ten distinct RHS exchange epochs.

Code entry points on the handoff baseline: [hydro dimensions](https://github.com/STEllAR-GROUP/octotiger/blob/e5f65c6e6f7034564ef3245d98e5d5dbaf0ffd74/octotiger/hydro_defs.hpp#L11-L34), [shadow dimensions](https://github.com/STEllAR-GROUP/octotiger/blob/e5f65c6e6f7034564ef3245d98e5d5dbaf0ffd74/octotiger/defs.hpp#L95-L112), [field widths](https://github.com/STEllAR-GROUP/octotiger/blob/e5f65c6e6f7034564ef3245d98e5d5dbaf0ffd74/src/grid.cpp#L75-L81), [rectangular geometry](https://github.com/STEllAR-GROUP/octotiger/blob/e5f65c6e6f7034564ef3245d98e5d5dbaf0ffd74/src/geometry.cpp#L134-L162), [local copy](https://github.com/STEllAR-GROUP/octotiger/blob/e5f65c6e6f7034564ef3245d98e5d5dbaf0ffd74/src/node_server.cpp#L232-L257), [packed exchange](https://github.com/STEllAR-GROUP/octotiger/blob/e5f65c6e6f7034564ef3245d98e5d5dbaf0ffd74/src/grid.cpp#L884-L930), [grid serialization](https://github.com/STEllAR-GROUP/octotiger/blob/e5f65c6e6f7034564ef3245d98e5d5dbaf0ffd74/octotiger/grid.hpp#L407-L418).

## Coarse–fine operations

**Fine to coarse.** Form the conserved volume average of each eight-child family at the source. Reuse stage-current restricted values already needed by the hierarchy. Send each required coarse average once per destination locality. On an 8³ fine block its tangential footprint is 4×4 coarse cells at a face, and four coarse cells along an edge. One touching fine block therefore supplies 16/32/32/48 coarse averages at a face for WENO1/2/3/4, 0/0/12/12 at an edge, or 0/0/4/4 at a corner. These counts cover the full trace mask. On a coarse face covered by four fine faces the fine flux is authoritative. Once wave-speed/CFL and auxiliary consumers use fine-side data or another validated bound, skip the discarded coarse HLLC solve and regenerate the donor union for the faces actually evaluated. Coarse cells still need donors for neighboring interior faces and for coarse-to-fine prolongation. Send only what remains after also accounting for parent shadows already needed by gravity or another consumer.

**Coarse to fine.** Resolve each requested fine cell to its parent coarse cell and child signs using floor division by two in global fine indices, including negative indices. Form one conservative reconstruction per donor parent from same-level coarse averages, including stage-current restriction wherever that level is covered by fine blocks. Use the very same polynomial for fine ghosts and newly refined interiors. Let Q denote the CWENO polynomial in frozen primitive differences and J the parent's conserved-to-primitive Jacobian. The conserved child mean is

$$
\bar U_s=\bar U_p+J_p^{-1}\langle Q_p\rangle_s,
\qquad \frac18\sum_{s\in\{-1,+1\}^3}\bar U_s=\bar U_p .
$$

For the handoff basis $1,t,t^2-1/12,t^3-t/4$, the averages over the left or right half interval are $1,s/4,0,-s/32$. Multiply those one-dimensional factors for each polynomial term. This integrates a child exactly and needs no face Gauss evaluations. For WENO2 take primitive values $W_i=W(\bar U_i)$ and use $(1/4)J_p^{-1}\sum_d s_d\,\mathrm{minmod}(W_p-W_{p-e_d},W_{p+e_d}-W_p)$ as the conserved departure. WENO1 replicates the parent. Reconstructing primitives and converting each resulting child through a nonlinear EOS would require a separate conservation correction.

When admissibility limiting is needed, scale all eight conserved departures by a common parent factor chosen to keep every child admissible, including when the receiver requests only one child. Respect the EOS and the code's density/species relationships. Preserve Octo-Tiger's orbital/intrinsic angular-momentum accounting at child coordinates. Define exactly which representation crosses the wire, apply each correction once, and test the restriction/prolongation identity with that representation. Use identical arithmetic and limiter decisions for the sender and receiver versions. [Restriction and flux averaging](https://github.com/STEllAR-GROUP/octotiger/blob/e5f65c6e6f7034564ef3245d98e5d5dbaf0ffd74/src/grid.cpp#L833-L880) · [Existing angular-momentum correction](https://github.com/STEllAR-GROUP/octotiger/blob/e5f65c6e6f7034564ef3245d98e5d5dbaf0ffd74/src/grid.cpp#L1154-L1204) · [Current coarse ghost packing](https://github.com/STEllAR-GROUP/octotiger/blob/e5f65c6e6f7034564ef3245d98e5d5dbaf0ffd74/src/node_server.cpp#L426-L452).

## Choosing the side that prolongs

At mesh setup, group the requested fine indices **by donor parent and receiving HPX locality**. Deduplicate across blocks and face/edge/corner requests on that locality. Record every coarse stencil input needed at the receiver and its actual owner or stage-current replica. Include cells available through normal same-level exchange, restriction, and physical boundary fills. A rebuild is required after regridding, migration, or a change of reconstruction/field contract. Stage data expire every RHS evaluation.

There are two baseline packet types. The sender can prolong and send only the requested child averages, or the receiver can request the missing coarse inputs once and prolong locally. For WENO1 the latter is just one parent average for all its requested children. With fixed routes and stage-ready donor stencils, select a minimum-byte mixture as follows.

1. Connect a source to each parent with capacity equal to the bytes for the sender-side result.
2. Connect that parent to each of its required coarse inputs with effectively infinite capacity.
3. Connect each distinct input to the sink with capacity equal to its incremental transfer bytes. A receiver-resident stage value costs zero.
4. Take a minimum cut. Parents on the source side prolong at the receiver. The cut pays once for each shared remote input. Parents on the sink side prolong at the sender. Coalesce the resulting spans into packets.

Use the cost on the actual communication route. A refined parent that relays data across another locality can incur a second transfer. If sender-side stencil acquisition is incremental, there are competing suppliers, or opening a parcel adds a decision-dependent wire cost, include those costs in the topology plan. A small binary optimization with a variable per transfer/packet and per choice can represent the shared costs. The simple cut is exact for the two stated packet types with fixed additive transfer costs. Compare measured serialized bytes, including actual field widths and parcel overhead, with the plan. Break equal-byte choices using cached polynomials, expected EOS work, and message count.

One further packet option is available when its field representation preserves the sibling relations. The eight child means have at most 1, 4, 7, or 8 independent sign modes for WENO1 through CWENO4 respectively. CWENO3 has no triple-sign term. A sender may transmit enough modes or independent child values to regenerate the requested subset when that saves bytes. Count mode records, any additional fields, and the reconstruction of dependent values. Enable only field groups for which the final corrected quantities obey the relation to the required precision. Treat the validated smaller encoding as a candidate cost when building the plan.

### Reproducible 8³ example

In fine-cell units place the receiving block at $[0,8)^3$, in the low octant of its refined parent $[0,16)^3$. Put coarse leaves across its three low faces, three low edges, and low corner. Use midpoint WENO2. The receiver has the 4³ coarse averages it can restrict from its own interior. Other coarse inputs can be delivered once from a stage-ready supplier. Same-level sibling exchanges are accounted for separately. Units below are distinct state vectors, before headers. A coarse face peer also owns cells tangentially beyond this particular fine block.

| Mode | Isolated face peer, children / missing coarse | Isolated edge peer | Isolated corner peer |
|---|---:|---:|---:|
| WENO1 | 64 / 16 | — | — |
| WENO2 | 128 / 48 | — | — |
| CWENO3 | 180 / 127 | 28 / 51 | 4 / 14 |
| CWENO4 | 244 / 220 | 28 / 81 | 4 / 32 |

| All seven coarse peers together | All requested fine values | All deduplicated coarse inputs | Minimum mixed payload |
|---|---:|---:|---:|
| WENO1 | 192 | 48 | 48 |
| WENO2 | 384 | 132 | 132 |
| CWENO3 | 628 | 347 | 347 |
| CWENO4 | 820 | 557 | 551 |

For CWENO4 the mixed plan sends 539 coarse inputs and 12 sender-prolonged children. The three sender-side donors each provide four children. In coarse indices relative to the fine block's low corner they are (−1,4,4), (4,−1,4), and (4,4,−1). Isolated edge and corner requests favor sending children. Once the face requests have paid for overlapping inputs, many of those same donors favor receiver-side prolongation. These counts specify a geometry regression test. Different block ownership, available stage replicas, physical boundaries, or packet formats can change the optimum.

## Stage ordering and conservation

1. Advance every hydro level to the same RK stage state. Tag exchanges with mesh generation, accepted-step/attempt identifier, and RHS-stage ordinal. Stage time alone collides during SSPRK3 and SSPRK(10,4).
2. Restrict stage states from fine to coarse, and make the required same-level values and physical extensions available to each donor. Resolve covered and missing cells through the hierarchy. Schedule coarse-to-fine fills from coarser to finer levels, including cases where a donor itself needs ghosts. Only use a donor stencil once its prerequisites are ready. Handle wall/AMR intersections with the physical boundary operator at the required level and RK stage time, including reflecting parity and rotating-frame outflow/energy handling. All hydro interpolation is spatial.
3. Reconstruct both traces at matching physical points with the same normal convention. For WENO3/4 average four HLLC fluxes on each fine face. At every coarse–fine interface, replace the coarse face flux with the area average of its four fine faces **before** assembling either level's stage update. This is 1/16 of the sum of the sixteen fine-point flux densities. Restrict the four fine-face averages on the sending side and communicate one flux vector per covered coarse face. Preserve the existing source, gravity, and radiation ordering and qualify their temporal accuracy separately.
4. Form the RHS and stage combination on each level using that common flux. The integrator's own stage weights then conserve the exchanged quantity. Regrid between completed common-time steps and rebuild the spatial plans. The hybrid must also apply its own history/restart rules.

The RK right-hand sides occur at $c=(0)$, $(0,1)$, $(0,1,1/2)$, or $(0,1,2,3,4,2,3,4,5,6)/6$ for RK1 through RK4, respectively. SSPRK(10,4) has $b_s=1/10$ and SSP coefficient 6. For the new stage driver, pass the physical evaluation time $t_n+c_s\Delta t$ to time-dependent boundaries and sources. Keep the default legacy + RK3 path's existing timing and final energy-only exchange cadence for reproducibility. Moving that path to stage-time source and boundary evaluations would be a separate, testable behavior change. Maintain a separate forward-Euler bound and account for source constraints when choosing the timestep. [SSPRK(10,4) tableau](https://ketch.github.io/numipedia/methods/SSPRK%2810%2C4%29.html) · [Current stage flux exchange](https://github.com/STEllAR-GROUP/octotiger/blob/e5f65c6e6f7034564ef3245d98e5d5dbaf0ffd74/src/node_server_actions_3.cpp#L626-L664) · [Fine flux restriction and replacement](https://github.com/STEllAR-GROUP/octotiger/blob/e5f65c6e6f7034564ef3245d98e5d5dbaf0ffd74/src/grid.cpp#L1079-L1129).

## Implementation sequence and acceptance tests

1. Agree with the reconstruction/HLLC work on each scheme's donor offsets, face points, trace orientation, required field groups, and a common routine for a conserved child average. Implement independent CLI choices with legacy + RK3 as the baseline. Confirm an existing input reproduces the baseline and legacy checkpoints load.
2. Generate the same-level masks from the trace reads. Test every oriented face, edge, and corner against independent enumeration and a dense reference. Poison unused ghost slots to expose accidental reads. Compare same-locality, remote HPX, and enabled CPU/device paths. Confirm the four exact N=8 counts above.
3. Implement and compare sender and receiver prolongation against a dense reference. Test constants, affine/quadratic/cubic data, including mixed terms, with known coarse-to-child volume integrals. Verify analytic polynomial moments separately from convergence of nonlinear CWENO weights. Test parent mean preservation, partial sibling requests, positivity, species sums, angular momentum, and refine/derefine cycles.
4. Add the per-topology transfer planner and verify the seven-peer example, donor ownership, deterministic span order, and actual bytes by packet type. Exercise repartitioning and cases in which edge/corner donors are coarser, finer, or physical. Verify level-balance assumptions for diagonal neighbors explicitly. Keep a dense reference fill for comparison in tests.
5. Couple synchronization to every integrator stage. Test periodic composite-grid conservation at each stage, a smooth wave crossing the refinement interface in both directions, time-dependent physical boundaries, and hybrid startup/restart, regrid, and step reduction. Report global errors and errors in the interface strip. A degree-correct child average alone does not establish the composite-grid convergence rate. Measure independent spatial and temporal refinement, then record on-wire bytes, parcel counts, and wall time separately.
