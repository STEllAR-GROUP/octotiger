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
 +\sum_{d<e} c_{de}\xi_d\xi_e .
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
\beta=\sum_d a_d^2+\tfrac{13}{3}\sum_d b_d^2+\tfrac76\sum_{d<e}c_{de}^2.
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

## Fourth-order reconstruction alternatives

We want one polynomial per finite-volume cell that returns 26 point states on a
uniform Cartesian mesh: six face centers, twelve edge centers, and eight vertices.
All 26 evaluations share the same nonlinear weights. The input is a stencil of
cell averages. Each output is the trace from the target cell.

| Design | Optimal polynomial | Stencil geometry | Evidence |
|---|---|---|---|
| Original four-by-four-by-four proposal | Tensor cubic, 64 coefficients | 64 cells centered around a vertex | Exact 1D evaluation rows below |
| Derived 33-cell version | Total-degree cubic, 20 coefficients | Symmetric about the target cell | Exact rank and coefficient checks, smooth nonlinear convergence |

The **33-cell version** is the design we worked out for treating every direction
equally. Both versions use the same eight trilinear fallback candidates. This
note specifies the reconstruction independently of the Riemann solver, face-flux
quadrature, and time integrator.

### Optimal polynomial from cell averages

Use coordinates $(x,y,z)$ in cell widths from the target-cell center, so the
reference cell is $[-1/2,1/2]^3$. Write $U_r$ for the average at integer offset
$r=(i,j,k)$. Use the 1D basis

$$
B_0(t)=1,\quad B_1(t)=t,\quad B_2(t)=t^2-1/12,\quad B_3(t)=t^3-t/4.
$$

The average of $B_n$ on the cell at offset $i$ is $i^n$, taking $i^0=1$.
For a multi-index $m=(a,b,c)$, write $B_m=B_a(x)B_b(y)B_c(z)$ and
$r^m=i^a j^b k^c$. Then $P_{\rm opt}=\sum_m A_m B_m$ has average
$\sum_m A_m r^m$ at offset $r$. Every candidate has $A_{000}=U_0$.

**64-cell tensor cubic.** Use $r\in\{-1,0,1,2\}^3$ and $0\le a,b,c\le3$.
Match all averages exactly. The block extends two cells toward the positive
axes and one toward the negative axes. The 1D rows below evaluate the optimal
polynomial directly from averages on offsets $(-1,0,1,2)$ in that order.

| Target coordinate | Row |
|---|---|
| $-1/2$ | $(3,13,-5,1)/12$ |
| $0$ | $(-1,26,-1,0)/24$ |
| $+1/2$ | $(-1,7,7,-1)/12$ |

Take the outer product of the three coordinate rows for each desired point.
For example, the positive $x$ face center uses the $+1/2,0,0$ rows.

**33-cell total-degree cubic.** Use the central $3^3$ block plus the six axial
offsets $\pm2e_x,\pm2e_y,\pm2e_z$, and keep $a+b+c\le3$. Set $A_{000}=U_0$.
The following specifies every coefficient and is a reference implementation
against which to check an optimized kernel. Form the constant matrix
$M_{r,m}=r^m$ for the 32 noncentral rows and 19 nonconstant modes. Compute its
pseudoinverse once (e.g., by QR), then apply

$$
A_{m\ne0}=M^+\,(U_r-U_0)_{r\ne0}.
$$

This is equal-weight least squares with the target average imposed exactly.
The inner cube alone gives rank 17 for the full 20-mode matrix because $i^3=i$
at $i=-1,0,1$, and likewise for $j,k$. The axial pairs resolve those three
degeneracies and give rank 20. The stencil and fit respect reflections and axis
permutations. The evaluation points form $\{-1/2,0,1/2\}^3$ with the origin
removed. Pure $B_3$ modes vanish at all these points, but contribute to the
smoothness indicator.

### Octants and nonlinear weights

For each sign triple $s\in\{-1,1\}^3$, take the eight cells with offsets
$(s_x b_x,s_y b_y,s_z b_z)$ for $b\in\{0,1\}^3$. Their trilinear interpolant
$P_s$ matches all eight averages because a trilinear's average equals its
center value. Explicitly, set $t_d=s_d x_d$, $f_0(t)=1-t$, $f_1(t)=t$, and use

$$
P_s(x)=\sum_{b\in\{0,1\}^3}U_{(s_x b_x,s_y b_y,s_z b_z)}
\prod_{d=1}^3 f_{b_d}(t_d).
$$

Choose linear weights $d_c=1/2$ and $d_s=1/16$. Construct the ninth candidate
$P_c=2P_{\rm opt}-(1/8)\sum_s P_s$. Thus $\sum_k d_kP_k=P_{\rm opt}$ as a
polynomial identity. Compute $\beta_c$ **on the corrected $P_c$**. For
nondimensional data on cubic cells of width $h$, take $\epsilon=C h/L$ for
fixed positive $C$ and reference length $L$. Blend coefficient by coefficient:

$$
\alpha_k=\frac{d_k}{(\epsilon+\beta_k)^2},\qquad
\omega_k=\frac{\alpha_k}{\sum_j\alpha_j},\qquad
P=\sum_k\omega_k P_k.
$$

**Indicator for the 33-cell design.** Sum the reference-cell integrals of
$(\partial^\nu P_k)^2$ for $1\le |\nu|\le3$, counting each multi-index once.
In the basis above this is diagonal, $\beta_k=\sum_{m\ne0}w_m A_{k,m}^2$.
Include each distinct permutation of each mode.

| Mode class | 100 | 200 | 110 | 300 | 210 | 111 |
|---|---:|---:|---:|---:|---:|---:|
| $w_m$ | 1 | 13/3 | 7/6 | 781/20 | 47/10 | 61/48 |

The octants use only classes 100, 110, and 111. The 64-cell tensor cubic
contains additional modes, such as $x^2y^2$. A direct extension for review is
to sum the derivative integrals over $0\le\nu_x,\nu_y,\nu_z\le3$ excluding
the zero multi-index. That version requires its own indicator calculation.

### Hydro variables and verification

Our proposed hydro treatment fits conserved averages. For each candidate, apply
the target cell's frozen primitive Jacobian $J_0=(\partial W/\partial U)_0$
to $P_k^U-\bar U_0$ when computing indicators. Scale density, velocity, and
pressure differences by fixed positive reference values shared by the candidates,
sum their dimensionless indicators, and use the resulting weights for all
conserved fields. Convert the final point states to primitives with the EOS.
In general $W(\bar U)$ differs from the primitive cell average by $O(h^2)$.
The hydro weighting and choice of field scales still need flow tests.

For the 33-cell design, the optimal fit reproduces total-degree cubics exactly.
In smooth data the candidate indicators share their leading $h^2|\nabla u|^2$
term. With $\epsilon\propto h$, their $O(h^3)$ differences give
$\omega_k-d_k=O(h^2)$. Each candidate differs from the optimal polynomial by
$O(h^2)$, so the nonlinear correction to it is $O(h^4)$.

We checked scalar reconstruction using exact averages, $s=0.7x-0.4y+1.1z$,
$C=L=1$, and the target centered at the origin. Entries are orders of the
maximum absolute error in each class upon refinement from $h=1/128$ to $1/256$.

| Field | Faces | Edges | Vertices |
|---|---:|---:|---:|
| $e^s$ | 3.985 | 3.982 | 3.982 |
| $e^s-s$ (stationary at origin) | 3.922 | 3.950 | 3.963 |

These measurements cover the 33-cell scalar reconstruction. Open review
questions include shock and contact behavior, positivity of the reconstructed
hydro states, and construction of same-resolution stencil averages at AMR
interfaces. Fourth-order accuracy of a full hydro update also depends on the face-flux
quadrature and time integrator.

Background on the polynomial correction and nonlinear blend:
[Cravero et al., *CWENO: Uniformly accurate reconstructions for balance laws*](https://doi.org/10.1090/mcom/3273).
