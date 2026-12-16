# Full-speed M1 with PD-ARS

The solver uses the two-stage update of [He, Wibking & Krumholz
(2024), equations 27–29](https://arxiv.org/html/2404.08247v1#S3.SS2)
with epsilon zero. Set `rad_pd_ars=on` (default), `rad_implicit=on` and
`clight_retard=1` for coupled transport at physical light speed.

## One radiation substep

Let T be the finite-volume transport operator, including coarse–fine flux
replacement. Let I(h,V) solve U = V + h S(U) for local matter–radiation
exchange. Starting from U at time t, a substep of duration h computes

```
Y    = I(h,   U + h T(U,t))
Unew = I(h/2, (U + Y + h T(Y,t+h))/2)
```

Both source solves act only on leaf cells. The first receives the full
transported moments. Only the radiation part of Y enters T. This allows
the gas to store its average with the initial state in place, with half
the predictor energy and momentum exchange. For a full predictor impulse
Δm, the average state's heat includes |Δm|²/(8ρ) in addition to the mean
of the endpoint heats. The tracer carries the accepted heat into the
next solve, avoiding subtraction of nearly equal cold and total energies.
The existing grey source solver freezes the opacity coefficients at the
input to each implicit solve and brackets the final radiation energy.
The gas receives the opposite radiation energy change and flux change
divided by c². The Marshak test holds its material at rest.

With negligible sources this becomes second-order SSPRK2. For pure
linear relaxation S(U) = −λU, the complete update has amplification
1/(1 + λh), so the method is generally first order for source evolution.
Hydro and gravity retain their separate update.

## Spatial diffusion

For a slowly moving optically thick medium the leading-order energy flux
is 4 E v / 3 − c ∇E / (3 χ_R). Here χ_R is the total transport extinction
in inverse length, including scattering. The implicit drag balances the
explicit pressure gradient at each stage. Keeping the full pressure flux
is essential to obtain the factor 1/3.

There is also a spatial error specific to this implementation. Near a
smooth maximum van Leer flattens the central cell. Even when F scales as
1/χ_R, a jump in reconstructed energy can leave an HLL viscosity term
of order c Δx. The spatial correction here is an addition to the PD-ARS
time integrator. He et al. use unmodified HLL.

For each face, set τ = min(χ_R,left, χ_R,right) Δx. For τ > 1 multiply
the HLL jump in radiation energy by w = 1/τ². Its residual viscosity
then vanishes relative to c/(3 χ_R) as τ increases. In the isotropic
part of the normal pressure flux, use the energy

    E_pressure = w E_trace + (1 − w) (E_left_cell + E_right_cell)/2

on each side. As τ grows, the pressure gradient driving the implicit
drag approaches the centered difference. Averaging the two limited
traces instead leaves a local error at a smooth extremum. For the
quadratic test below at τ = 10,000, the measured ratio D / (c / 3χ)
changes from 0.929551 to 0.999709. This spatial correction leaves the
M1 eigenvalues, anisotropic pressure and optically thin faces unchanged.

[Audit et al. (2002), below equation 52](https://arxiv.org/pdf/astro-ph/0206281#page=13)
also weight the centered pressure by 1 − ε², with ε the cell mean
free path divided by the cell width in the thick limit. They blend the
full HLLE pressure flux and modify the wave speeds. Here only the
isotropic term uses the blended energy. The two choices agree to leading
order when P approaches E/3.

Use w = 1 for τ ≤ 1 or if the brighter cell's flux magnitude exceeds c
times the fainter cell's energy. Apply the
same safeguard if |ΔE|/18 exceeds the fainter cell's energy. That is the
pressure impulse divided by c for an initially isotropic planar step
at CFL 1/3. This limits the correction to resolved profiles. The
receiving gas may otherwise lack the energy to absorb the impulse from
radiation pressure. On the remaining thick faces a receding beam can
still drain a much dimmer neighbor. In that case
the change from HLL is limited by half the maximum normal signal speed
times the donor cell energy, allowing the original upwind flux when it
already exceeds that budget. This is a local safeguard. It does not
constitute a cell-average realizability proof for PLM.

For variable opacity, the first boundary exchange of each substep carries
one additional optical depth per face cell. The fine block uses its own
cell width on both sides of the face. The second stage reuses the same
face weights. Uniform-opacity Marshak runs need no additional data.
Only the interior radiation moments are saved across stages.

## Timestep and controls

`rad_cfl` defaults to 0.2. Its accepted interval is (0, 1/3]. The
nominal unsplit 3D light-crossing bound follows the sum of the three
directional Courant numbers, as in [Wibking & Krumholz (2022)](https://academic.oup.com/mnras/article/512/1/1430/6530656).
The two stages have the SSPRK2 forward Euler timestep bound. The PD-ARS
subcycle count rounds up using the minimum cell width and a speed bound
of c + |Ω| L, where L is the box half-width. This is conservative
along the rotation axis. Increasing the CFL only changes a run if the
number of radiation substeps changes.

To reproduce the split integrator use `rad_pd_ars=off rad_cfl=0.2`.
That path retains the original boundary times, three explicit stages and
two implicit half steps per hydro step. The [Marshak profile](REFERENCE.md) now checks
the default PD-ARS integrator.

## Reproduce the numerical checks

Use a radiation-enabled CPU test build with eight cells per block edge.

```sh
cmake --build build --target radiation_tests boundary_exchange_test
ctest --test-dir build -V -R 'marshak[.]imex$'
ctest --test-dir build --output-on-failure -R 'boundary_exchange[.]|marshak[.]short$|cpu[.]radiation[.]'
```

The [IMEX test](imex.cpp) measures D from the change of combined
gas and radiation energy for a known quadratic profile. It checks both a
slope and a flattened maximum at optical depths 100 through one million.
Controls leave the HLL jump unchanged with PD-ARS and with the original
split SSPRK3. The moving-gas test checks diffusion along the gradient
and advection perpendicular to it. A uniform gas tests backward Euler
relaxation without transport. A separate initially zero flux
test checks the relaxation toward the diffusive flux after each stage.
A streaming beam with Eᵢ = 2ⁱ has a known semidiscrete eigenvalue.
Its local error checks the time order independently of spatial error. The exchange test checks gas heat, energy and impulse. The boundary
tests check face depths including a coarse–fine interface.
