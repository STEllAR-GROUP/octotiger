# Fourth-order CWENO reconstruction for Octo-Tiger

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

## Optimal polynomial from cell averages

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

## Octants and nonlinear weights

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

## Hydro variables and verification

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
