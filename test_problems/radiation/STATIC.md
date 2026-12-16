# Static radiation tests

These cases hold the material at rest and evolve all four M1 moments at the physical light speed. The sphere tests also evolve the internal energy. The supplied uniform meshes use 32 cells per side when `INX=8`.

## Periodic Gaussian pulse

`gaussian_pulse.ini` uses dimensionless units with `c=1`, a box spanning [−1,1] on each axis, and pure scattering with extinction 5. The initial flux vanishes. The radiation energy is 1 plus the periodized function `0.01 exp(−r²/0.2²)`. The initializer integrates it over each cell using differences of error functions. A reflecting face implements the periodic continuation for this centered pulse because the energy and tangential fluxes are even and the normal flux is odd about every box face.

Check the volume integral of the excess energy against `0.01 π^(3/2) 0.2³` throughout the run. The integrated signed flux should vanish by symmetry. A linear telegraph solution is a small-amplitude reference for nonlinear M1.

## Heating and cooling spheres

These are Cartesian adaptations of [Ensman (1994), §§4.1–4.2, Figures 2–7](https://articles.adsabs.harvard.edu/pdf/1994ApJ...424..275E#page=5). The test uses the radius **2 × 10¹⁴ cm** shown in Figure 4. It agrees with the reported mass of 0.5 solar masses, absorption depth 0.024 during heating and diffusion time of 1.6 × 10⁷ s. The text on page 279 gives 10¹⁴ cm.

The sphere contains ionized hydrogen at 3 × 10⁻¹¹ g/cm³, γ = 5/3 and μ = 0.5. Its total extinction is 1.19 × 10⁻¹¹ cm⁻¹. The exterior has 10⁻¹⁰ times the density and extinction of the sphere. The box spans ±2.5 × 10¹⁴ cm. Opacities remain fixed, with scattering accounting for the balance after absorption.

| Config | Initial luminosity (erg/s) | Applied luminosity (erg/s) | Absorptive fraction | End time (s) |
| --- | ---: | ---: | ---: | ---: |
| `ensman_heating.ini` | 3.16 × 10³⁶ | 10³⁸ | 10⁻⁵ | 1.6 × 10⁵ |
| `ensman_cooling.ini` | 10³⁸ | 0 | 10⁻⁷ | 9.8 × 10⁵ |

For initial luminosity L, the envelope uses equation (9), `E(r) = E(R) + 3χL/(4πc) (1/r − 1/R)`, and outward radial flux `F(r) = L/(4πr²)`. The initial surface energy is `a·800⁴` for heating and `√3 F(R)/c` for cooling, using the gray surface relation in equation (12). The cooling case starts from the diffusion equilibrium approximation. Beyond R, F continues to decline as 1/r² and the excess E − F/c falls as 1/r⁴. The M1 closure and finite Cartesian boundaries can cause initial surface transients.

A uniform emitter of radius one cell width replaces the unresolved inner boundary. Its interior flux is linear in radius and its energy is quadratic. At the core edge both join the envelope continuously. Positive four-point Gauss–Legendre quadrature in each direction averages density, energy and flux over each cell. The initial gas temperature is `(E/a)^(1/4)` using the cell average.

Check that the eight cells touching the origin receive a total of 10³⁸ erg/s in heating and zero in cooling. The source enters the energy derivative at both explicit PD-ARS stages. Check combined gas and radiation energy against injected power and boundary losses. Verify `|F| ≤ c E` and compare radial luminosity `4πr² Fᵣ` and gas and radiation temperatures at matched times. The supplied end times sample early evolution. Later examples are 2 × 10⁷ s for heating and 3.2 × 10⁷ s for cooling.
