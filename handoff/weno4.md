# CWENO reconstruction for Octo-Tiger

## Selected scheme: 15-cell CWENO3 with four Gauss points per face

We reconstruct one quadratic per target cell from finite-volume data on a uniform Cartesian mesh. The 15 input cells are the target, its six face neighbors, and its eight corner neighbors. We evaluate the polynomial at 24 face-interior points and compute one shared flux per face. The fourth-order designs later in this handoff are separate alternatives.

### Primitive differences and point states

For target conserved average $\bar U_0$, let $W(U)$ be the conserved-to-primitive map, and freeze its Jacobian $J_0=(\partial W/\partial U)(\bar U_0)$ for the whole target stencil. Use

$$
D(r)=J_0(\bar U_r-\bar U_0)
$$

for **every slope, curvature, candidate polynomial, and smoothness indicator**. This linear map commutes with cell averaging. For Euler variables $U=(\rho,\mathbf m,E)$ with $E$ total energy density, the velocity difference is $(\delta\mathbf m-\mathbf v_0\,\delta\rho)/\rho_0$. For an ideal gas the pressure difference is $(\gamma-1)(\delta E-\mathbf v_0\cdot\delta\mathbf m+\tfrac12|\mathbf v_0|^2\delta\rho)$. Use the active EOS derivatives for a general pressure law.

After blending, convert the reconstructed difference back with the **same frozen inverse**: $U_q=\bar U_0+J_0^{-1}Q(\xi_q)$. Use an independent primitive set for this transformation. Obtain the physical point primitive state as $W_q=W(U_q)$ with the EOS. This preserves the target conserved average and avoids interpreting a linearized pressure increment as an absolute thermodynamic pressure.

### Quadratic and eight one-sided planes

Use target-centered coordinates $\xi_d=(x_d-x_{0,d})/h$ on $[-1/2,1/2]^3$. Write $D(r)$ for the primitive difference at integer cell offset $r$, with $D(0)=0$. All the following formulas apply componentwise. The optimal difference polynomial has zero target-cell mean:

$$
Q_{\rm opt}(\xi)=\sum_d [a_d\xi_d+b_d(\xi_d^2-1/12)]
 +\sum_{d\lt e} c_{de}\xi_d\xi_e .
$$

For coordinate unit vector $e_d$ and the eight sign triples $s\in\{-1,1\}^3$, the coefficients are

$$
a_d=\tfrac12[D(e_d)-D(-e_d)],\qquad
b_d=\tfrac12[D(e_d)+D(-e_d)],\qquad
c_{de}=\tfrac18\sum_s s_d s_e D(s).
$$

The axial pairs supply slopes and pure curvatures. Signed sums over corners isolate the mixed curvatures. For each octant use the one-sided plane $Q_s(\xi)=\sum_d s_d D(s_d e_d)\xi_d$. Its entire stencil is the target and three axial neighbors. Choose $d_c=1/2$ and $d_s=1/16$ and form the corrected central polynomial

$$
Q_c=2Q_{\rm opt}-\tfrac18\sum_s Q_s .
$$

Compute indicators on $Q_c$ and the eight planes. For one primitive component of a candidate with coefficients $(a,b,c)$ as above, use

$$
\beta=\sum_d a_d^2+\tfrac{13}{3}\sum_d b_d^2+\tfrac76\sum_{d\lt e}c_{de}^2.
$$

For hydro, divide each component's indicator by the square of its positive reference scale (density, velocity, pressure, etc.) and sum to get one dimensionless $\beta_k$ per candidate. Use the same field scales across candidates. For fixed $C,L>0$, use $\epsilon=C h/L$, $\alpha_k=d_k/(\epsilon+\beta_k)^2$, and $\omega_k=\alpha_k/\sum_j\alpha_j$. Apply the same nine weights to every component and all 24 points: $Q=\sum_k\omega_k Q_k$.

### Face quadrature and SSPRK3

Set $g=1/(2\sqrt3)$. On each $x$ face the four target-cell coordinates are $(\pm1/2,s g,t g)$ with the face sign fixed and $s,t\in\{-1,+1\}$ independent. Permute coordinates for the $y$ and $z$ faces. At these points $\xi_d^2-1/12$ vanishes in both tangential directions and equals $1/6$ in the normal direction. This simplifies evaluation of the quadratic.

At a shared face reconstruct the left and right traces at the **same physical point**. For example, the left cell uses $+1/2$ and the right cell uses $-1/2$ along $x$. Call the normal Riemann solver separately for each pair of point states. The area-averaged numerical flux is

$$
\overline F_f=\tfrac14\sum_{s,t=\pm1}\widehat F_{n_f}(U_{L,st},U_{R,st}).
$$

Use one consistent face normal and apply $|f|\overline F_f$ to the neighboring cells with opposite signs. Reconstruct and recompute the fluxes at each SSPRK3 stage. Two-point Gauss–Legendre quadrature is exact through degree three in each tangential coordinate. Third-order smooth evolution at fixed CFL also requires consistent source discretization and, on AMR grids, halo fill, time interpolation, and coarse–fine flux treatment of the required accuracy.

### Verification status

For the scalar field $u=\exp(0.7x-0.4y+1.1z)$, we used exact cell averages, the target centered at the origin, and $\epsilon=h$ in dimensionless units. The maximum absolute reconstruction error over all 24 Gauss points was:

| $h$ | Maximum error | Order |
|---|---:|---:|
| $1/128$ | $6.076\times10^{-8}$ | — |
| $1/256$ | $7.692\times10^{-9}$ | 2.982 |
| $1/512$ | $9.676\times10^{-10}$ | 2.991 |

This checks scalar point reconstruction. Hydro variable conversion, positivity near shocks, and full SSPRK3 flux evolution require their own tests.

## 33-cell CWENO4 with 2×2 Gauss–Legendre face fluxes

We reconstruct one total-degree cubic per target cell. The input is 33 conserved cell averages. The output is 24 point states, four in the interior of each face. We compute one set of nonlinear weights per target cell and reuse it at all 24 points.

### Stencil and primitive differences

On a uniform grid of width $h$, measure coordinates in cell widths about the target center. The stencil is $\{-1,0,1\}^3$ plus $\pm2e_x,\pm2e_y,\pm2e_z$. For each offset $r=(i,j,k)$ use the frozen primitive difference

```math
D(r)=J_0(\bar U_r-\bar U_0),\qquad
J_0=(\partial W/\partial U)(\bar U_0).
```

We use $D$ for every candidate coefficient and smoothness indicator, with the active EOS as in the CWENO3 section. Thus $D(0)=0$. Each cell uses its own $J_0$ when constructing its trace.

### Optimal cubic and octant candidates

Use $B_0(t)=1$, $B_1(t)=t$, $B_2(t)=t^2-1/12$, and $B_3(t)=t^3-t/4$. The average of $B_a$ on the cell at offset $i$ is $i^a$. For $m=(a,b,c)$ write $B_m=B_a(x)B_b(y)B_c(z)$. Fit an optimal polynomial $Q_{\rm opt}=\sum_{|m|\le3}A_m B_m$ with zero target mean. Set $A_{000}=0$ and use equal-weight constrained least squares:

```math
M_{r,m}=i^a j^b k^c,\qquad
(A_m)_{m\ne0}=M^+(D(r))_{r\ne0}.
```

The matrix has 32 rows and 19 independent columns. Its pseudoinverse can be computed once on the reference stencil. The six distance-two cells separate the pure cubic terms from the linear terms.

For each $s\in\{-1,+1\}^3$, fit a trilinear candidate $Q_s$ on the eight offsets $s\odot b=(s_xb_x,s_yb_y,s_zb_z)$ with $b\in\{0,1\}^3$. A trilinear's cell average equals its center value. With $f_0(t)=1-t$ and $f_1(t)=t$, the candidate is

```math
Q_s(\xi)=\sum_b D(s\odot b)\prod_{d=1}^3 f_{b_d}(s_d\xi_d).
```

Use $d_c=1/2$ and $d_s=1/16$. Construct the ninth candidate $Q_c=2Q_{\rm opt}-\tfrac18\sum_s Q_s$. This gives $d_cQ_c+\sum_s d_sQ_s=Q_{\rm opt}$ throughout the cell.

### Smoothness and blending

For each primitive component of each candidate, including the **corrected** $Q_c$, compute $\beta=\sum_{m\ne0}w_m A_m^2$. These weights integrate the squared reference-cell derivatives through total degree three, counting each derivative multi-index once.

| Mode $m$ up to axis permutation | 100 | 200 | 110 | 300 | 210 | 111 |
|---|---:|---:|---:|---:|---:|---:|
| $w_m$ | 1 | 13/3 | 7/6 | 781/20 | 47/10 | 61/48 |

Divide each component indicator by its squared reference scale and sum across components. Use the same positive scales for all candidates in a cell. With the resulting dimensionless $\beta_k$ and fixed $C,L>0$, the blend is

```math
\epsilon=C h/L,\qquad
\alpha_k=\frac{d_k}{(\epsilon+\beta_k)^2},\qquad
\omega_k=\frac{\alpha_k}{\sum_j\alpha_j},\qquad
Q=\sum_k\omega_k Q_k .
```

Every candidate has zero target mean. At a quadrature point $q$, recover $U_q=\bar U_0+J_0^{-1}Q(q)$ and obtain physical primitives from $W(U_q)$. In smooth regions the cubic fit has pointwise error $O(h^4)$. The weights differ from their linear values by $O(h^2)$, sufficient to retain fourth order with the second-order octant candidates.

### Four fluxes per face

Let $g=1/(2\sqrt3)$. On an $x$ face evaluate $Q$ at $(n,r g,t g)$ for fixed $n=\pm1/2$ and independent signs $r,t=\pm1$. Cycle the axes for the other four faces. The following basis values are important for a cubic:

| Coordinate $v$ | $B_2(v)$ | $B_3(v)$ |
|---|---:|---:|
| Normal, $v=\pm1/2$ | $1/6$ | $0$ |
| Tangential, $v=\pm g$ | $0$ | $-v/6$ |

**Keep the tangential pure cubics.** For the blended coefficients $A_m$, the four $x$-face values share four quantities:

```math
\begin{aligned}
M &= n A_{100}+A_{200}/6,\\
Y &= g[A_{010}+n A_{110}+(A_{210}-A_{030})/6],\\
Z &= g[A_{001}+n A_{101}+(A_{201}-A_{003})/6],\\
H &= g^2[A_{011}+n A_{111}],\\
Q(n,r g,t g)&=M+rY+tZ+rtH .
\end{aligned}
```

At a shared face, use one physical normal $n_f$ and pair the two traces at identical physical points. For example, at the right $x$ face the normal coordinates are $+1/2$ for the left cell and $-1/2$ for the right cell. Perform four Riemann solves and average the **fluxes**:

```math
\overline F_f=\tfrac14\sum_{r,t=\pm1}\widehat F_{n_f}(U_{L,rt},U_{R,rt}).
```

Apply $|f|\overline F_f$ to the neighboring cells with opposite signs. Although $M$ is the exact face mean of the difference polynomial, a nonlinear hydro flux requires the four point-state pairs. On a uniform mesh this quadrature gives fourth-order accuracy for a smooth face-averaged flux. Reconstruct and recompute the fluxes at every time stage. For fourth order in space and time at fixed CFL, pair with a fourth-order integrator such as classical RK4 and discretize sources and AMR coupling to the required accuracy. SSPRK3 retains the fourth-order spatial reconstruction and gives third-order time accuracy.

### Gauss-point verification

We used exact cell averages of $e^s$ and $e^s-s$, with $s=0.7x-0.4y+1.1z$, target centered at the origin, and dimensionless $\epsilon=h$. The second field has a stationary point there. Each error is the maximum absolute error over the **24 face Gauss points**.

| $h$ | Error for $e^s$ | Order | Error for $e^s-s$ | Order |
|---|---:|---:|---:|---:|
| $1/64$ | $3.0922\times10^{-8}$ | — | $6.1180\times10^{-9}$ | — |
| $1/128$ | $1.9746\times10^{-9}$ | 3.969 | $4.0217\times10^{-10}$ | 3.927 |
| $1/256$ | $1.2475\times10^{-10}$ | 3.985 | $2.5751\times10^{-11}$ | 3.965 |

We also checked the semidiscrete flux divergence using $u=e^s$ advected at constant velocity $(1,1/2,1/4)$. We reconstructed the upwind trace for each face node, averaged the four fluxes, and differenced opposing faces. The exact cell-average divergence is $0.775\bar u$. At $h=1/32,1/64,1/128$, the absolute errors were $3.617\times10^{-7}$, $2.336\times10^{-8}$, and $1.486\times10^{-9}$, giving orders 3.952 and 3.975. These tests cover scalar reconstruction and the spatial flux operator. Full time-dependent hydro, EOS admissibility near shocks, and AMR interfaces still require verification.

The original 64-cell tensor-cubic alternative, its coefficient rows, and the earlier face-center, edge-center, and vertex measurements are recorded in the [previous handoff](https://github.com/STEllAR-GROUP/octotiger/blob/db865668e02e891bb89560bf62e99eb0c5691d5c/handoff/weno4.md#fourth-order-reconstruction-alternatives). For the polynomial correction and nonlinear weights, see [Cravero et al.](https://doi.org/10.1090/mcom/3273).
