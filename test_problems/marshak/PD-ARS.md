# Full-speed M1 with PD-ARS

The solver uses the two-stage update of [He, Wibking & Krumholz
(2024), equations 27–29](https://arxiv.org/html/2404.08247v1#S3.SS2)
with epsilon zero. Set `rad_implicit=on` and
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
The grey source solver freezes the opacity coefficients at the
input to each implicit solve and brackets the final radiation energy.
The gas receives the opposite radiation energy change and flux change
divided by c². The Marshak test holds its material at rest.

With negligible sources this becomes second-order SSPRK2. For pure
linear relaxation S(U) = −λU, the complete update has amplification
1/(1 + λh), so the method is generally first order for source evolution.
Hydro and gravity retain their separate update.

## Mixed-frame coupling through second order in v/c

The [shared source solve](../../octotiger/radiation/source_solve.hpp)
uses the mixed-frame terms in [He et al., equations 3 and 4](https://arxiv.org/pdf/2404.08247#page=2).
We set the energy mean equal to the Planck mean χ_P. Coherent scattering
contributes only to the comoving momentum extinction χ_F, as in
[Sądowski et al., equation 17](https://arxiv.org/pdf/1212.5050#page=3).
With q = F/c, β = v/c, g = β·q, and B = aᵣ T⁴, the lab-frame *radiation*
sources expanded through quadratic order are

    S_E/c = χ_P (B − E) (1 + β²/2) + (2 χ_P − χ_F) g
          + (χ_F − χ_P) (β² E + β·P·β)
    S_q/c = −χ_F (1 + β²/2) q + χ_F P·β
          + [χ_P B + (χ_F − χ_P) (E − 2 g)] β

For Levermore M1, W = (2 E + √(4 E² − 3 |q|²))/3 and
P = (W − E) I + qq/W. To preserve the cancellation in moving LTE, the
code factors the four-force before expanding the Lorentz factors. Set

    t = 1 − g/W
    D = (1 + β²) t (g − W β²)
    S_E/c = (1 + β²/2) [χ_P (B − E + g + D) − χ_F D]
    S_q/c = β S_E/c − (1 + β²/2) χ_F t (q − W β)

The products retain some higher-order terms. These are Newtonian gas
equations with mixed-frame radiation. In a uniform boosted blackbody,
q = W β and E − g = B, so both sources vanish even for unequal means.
The old energy source left a spurious 4 c B (χ_P − χ_F) β²/3 at leading
order in this state.

At each trial energy, momentum conservation gives the updated velocity.
The solve iterates the two scalar coefficients of q and β, then checks
the energy residual including the change in gas kinetic energy. As in the
original solve, backward Euler uses the endpoint velocity. Even for pure
scattering this can introduce a local heat error of order |Δm|²/(2ρ)
for a nonzero gas impulse Δm. The moving LTE test has zero impulse.

## Newton solve for the energy exchange

[He et al., section 3.3](https://arxiv.org/pdf/2404.08247#page=6) use
Newton iteration for the coupled matter and radiation energies. Here
conservation eliminates the gas variables. The scalar, SIMD and CUDA
kernels all apply Newton to a single radiation energy residual. The
Jacobian includes the response of the converged flux and velocity to
the trial energy. Each stage holds both opacity means fixed.

For the following equations divide E, q, B, W and thermal energy e by
ρc². Subscript 0 denotes the state entering this implicit stage, after
explicit transport. Primes denote derivatives with respect to the trial
E. Write kᵢ = c δt χᵢ, Γ = 1 + β²/2, K = k_F Γ t and A = KW + E − E₀.
The momentum equation and its derivative are

    (1 + K) q = q₀ + A β
    β = β₀ + q₀ − q
    (1 + K + A) q′ = (1 + K W′) β + K′ (W β − q).

Only two projections of q′ enter the energy derivative. Let u = β·q′
and x = q·q′/W. Then

    W′ = W (2 − x) / √(4E² − 3|q|²)
    g′ = u − Wx
    Γ′ = −u
    t′ = (g W′/W − g′)/W
    K′ = k_F (Γ t′ − u t)
    e′ = u − 1
    B′ = 4B e′/e  for positive heat.

Project the differentiated momentum equation onto β and q/W and solve
the resulting two linear equations for u and x. With D from the
mixed-frame equations above, the final derivative is

    D′ = (1 + β²) [t′ (g − Wβ²) + t (g′ − W′β² + 2Wu)] − 2u t (g − Wβ²)
    H = k_P (E − B − g − D) + k_F D
    R = E − E₀ + Γ H
    R′ = 1 − u H + Γ [k_P (1 − B′ − g′ − D′) + k_F D′].

Start at E₀ and take up to eight Newton steps. The solver tracks signed
bounds independently for each cell and defers the second endpoint
evaluation until needed. In nearly complete absorption, subtracting
the Newton correction can round a small positive root to zero. If
the lower bound is zero and the correction consumes practically all
of E, keep at least √ε E and re-evaluate. Here ε is double precision
machine epsilon. Unsafe steps, singular derivatives, probes outside
the streaming cone and exhausted Newton budgets switch to bisection.
The residual threshold is 10⁻⁹ times the smaller of
the incident heat and trial energy. If no representable number remains
between signed endpoints, accept the endpoint with smaller residual.

In thin gas with E ≫ ρ c², testing complete absorption can imply a
relativistic trial velocity even when the physical exchange is tiny.
The initial interval extends up to twice the initial residual, subject
to available energy and floating-point resolution. The scalar fallback
expands this interval as needed. SIMD and CUDA allow 16 momentum
iterations per trial and retry failed cells on the host. The scalar
solver allows 64 momentum iterations. The prescribed Marshak test has
a separate derivative for its linear emission law.

## Flux mean in the material source

For a fixed temperature and stationary gas let k = c Δt χ, r = B/E
and f = |F|/(c E) at stage entry. Backward Euler gives

    f_out = f (1 + k_P) / [(1 + k_F) (1 + r k_P)].

For cold gas with k_P > k_F this can exceed one even for a causal
input. Our grey model for stellar material sets

    χ_F = χ_s + max(χ_R,abs, f₀ χ_P max(0, 1 − B/J)).

Here χ_s is the scattering extinction and χ_R,abs is the absorbing part
of the Rosseland extinction. J and f₀ are the incoming energy and
reduced flux in the gas frame. With p = W − E, the M1 boost gives

    J + p = (W − g)² / [(1 − β²) W]
    f₀² = (J + p) (J − 3p) / J².

The solver freezes this flux mean at the start of each implicit stage.
For 0 ≤ r ≤ 1 in the stationary example, the denominator in f_out
is at least 1 + [r + f (1 − r)] k_P ≥ f (1 + k_P).
For r ≥ 1 emission alone suffices. Near thermal equilibrium or at low
reduced flux the drag returns to the Rosseland value. The transport
depth, trapped pressure estimate and prescribed benchmark opacities
are unchanged. [Vaytet et al., Appendix A](https://arxiv.org/pdf/1303.1385#page=16)
also use reduced flux to transition between opacity means. The specific
emission-dependent bound here is a modelling choice.

In moving gas with evolving temperature the stationary argument is
insufficient. If a candidate solution exceeds the cone by more than
a relative 10⁻¹², retry the cell from its original state with
χ_F = χ_s + χ_P. Stop if the new solution still violates the bound.
For off-cone trial energies only, evaluate the closure at the streaming
boundary. Neither trial evaluation nor acceptance rescales the solved
moments or applies a separate impulse to the gas.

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

## Conservative face correction

Both stages use the full substep h for the explicit Euler part. For
each face let U = (E,F), G be the physical normal flux at the cell
average including mesh motion, and H be the candidate shared HLL flux.
Define S = Δx/(3h), A = S U_L + G_L and B = S U_R − G_R. Keep H
if both A − 2H and B + 2H have nonnegative energy and |F| ≤ c E.
Otherwise form a shared flux from

    z = clamp(2 H_E, −B_E, A_E)
    θ = (A_E − z) / (A_E + B_E)
    2 H_new = A − θ (A + B).

For zero total energy use zero flux. The split keeps the original energy
transfer whenever it fits, and assigns both sides nonnegative multiples
of A + B. At the transport CFL bound S ≥ c + |v_grid,n|, A and B are
causal for causal inputs. The six contributions to a cell on a uniform
mesh sum to 6 S times its forward Euler update. The corrector averages
this update with the initial state. Each face transfer enters its two
neighbors with opposite signs. No gas impulse is involved.

This is a local construction motivated by
[convex limiting for M1](https://arxiv.org/abs/2509.07689). The argument
does not cover a coarse cell receiving several fine fluxes by reflux.
The correction can change pressure transport at a steep radiation front,
even on an optically thick mesh. Smooth diffusion is tested separately.

## Timestep and controls

For coupled hydro, retain the reconstructed gas face signal bound and
take the maximum with a cell-centered acoustic estimate on the same
leaf. Use the largest absolute grid-relative velocity component in each
cell plus

    sqrt(c_gas² + (4/9) E f_trap / ρ),   f_trap = exp(−2 / (3 χ_R Δx)).

Use zero trapped fraction at zero depth. The gas sound speed includes
the cold pressure derivative for the WD equation of state. For thermal
energy the gas signal uses the hydro primitive recovery threshold
`dual_energy_sw1`. The extinction uses the radiation source threshold
`dual_energy_sw2`. The hydro CFL reduction uses each leaf's own width. The radiation substep uses
the finest configured width and the full transport speed.

The thick-limit term follows [Skinner & Ostriker (2013), eq. 29](https://arxiv.org/pdf/1306.0010#page=7).
Their factor 1 − exp(−τ) scales linearly in the thin limit. If τ is
proportional to density, division by ρ can leave a finite contribution
even as ρ vanishes. We use the faster cutoff from [Rosdahl & Teyssier
(2015), eq. 50](https://arxiv.org/pdf/1411.6440#page=7) for this estimate.
This interpolation is a timestep heuristic. It does not split the
evolved radiation field or add pressure a second time to the hydro flux.

`rad_cfl` defaults to 0.2. Its accepted interval is (0, 1/3]. The
nominal unsplit 3D light-crossing bound follows the sum of the three
directional Courant numbers, as in [Wibking & Krumholz (2022)](https://academic.oup.com/mnras/article/512/1/1430/6530656).
The two stages have the SSPRK2 forward Euler timestep bound. The PD-ARS
subcycle count rounds up using the minimum cell width and a speed bound
of c + |Ω| L, where L is the box half-width. This is conservative
along the rotation axis. Increasing the CFL only changes a run if the
number of radiation substeps changes.

PD-ARS is the only radiation integrator. Remove `rad_pd_ars` from old
input files. Turning off `rad_implicit` disables material exchange and
leaves the two explicit transport stages. The [Marshak profile](REFERENCE.md)
checks the coupled solution.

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
A control leaves the HLL jump unchanged in PD-ARS. The moving-gas test checks diffusion along the gradient
and advection perpendicular to it. A uniform boosted blackbody at cell
optical depth 10⁵ checks both stages with absorption and scattering
dominated opacities at two speeds. The [implicit test](implicit.cpp)
also checks the four-force away from equilibrium using the full
pressure tensor for oblique flux and velocity. A uniform gas tests backward Euler
relaxation without transport. A separate initially zero flux
test checks the relaxation toward the diffusive flux after each stage.
A streaming beam with Eᵢ = 2ⁱ has a known semidiscrete eigenvalue.
Its local error checks the time order independently of spatial error. The exchange test checks gas heat, energy and impulse. The boundary
tests check face depths including a coarse–fine interface.
