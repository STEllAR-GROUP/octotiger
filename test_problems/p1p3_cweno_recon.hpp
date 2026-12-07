#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include "p1p3_cweno_primitive.hpp"
#include "p1p3_cweno_lift.hpp"

inline V eval(const Poly& p, double x, double y) {
    const double xx = 0.5 * (3.0 * x * x - 1.0);
    const double yy = 0.5 * (3.0 * y * y - 1.0);
    const double xxx = x * (5.0 * x * x - 3.0) * 0.5;
    const double yyy = y * (5.0 * y * y - 3.0) * 0.5;
    V value;
    for (int v = 0; v < 4; ++v) {
        const auto& c = p.c;
        value[v] = c[0][v] + x * c[1][v] + y * c[2][v] + xx * c[3][v]
            + x * y * c[4][v] + yy * c[5][v] + xxx * c[6][v]
            + xx * y * c[7][v] + x * yy * c[8][v] + yyy * c[9][v];
    }
    return value;
}

// Mean sum of squared reference-coordinate partial derivatives with total
// derivative orders 1, 2 and 3. Each multi-index has unit weight. Orthogonality
// gives this closed form on [-1,1]^2, including the P1-P3 cross terms.
inline double cweno_indicator(const Poly& p, int v) {
    const auto sq = [](double x) { return x * x; };
    const auto& c = p.c;
    return sq(c[1][v] + c[6][v]) + sq(c[2][v] + c[9][v])
        + 12.0 * (sq(c[3][v]) + sq(c[5][v])) + (5.0 / 3.0) * sq(c[4][v])
        + 305.0 * (sq(c[6][v]) + sq(c[9][v]))
        + (81.0 / 5.0) * (sq(c[7][v]) + sq(c[8][v]));
}

inline bool use_quadrant_candidates = false;

template<class Get>
Poly reconstruct(Get cell, int i, int j, double h, bool nonlinear, double& central) {
    const auto& u = cell(i, j);
    const auto& w = cell(i - 1, j);
    const auto& e = cell(i + 1, j);
    const auto& s = cell(i, j - 1);
    const auto& n = cell(i, j + 1);
    // Convert cell integrals before differencing. The auxiliary curvatures
    // enter only the local chain rule for primitive first moments.
    V cxx,cxy,cyy;
    for (int v = 0; v < 4; ++v) {
        cxx[v]=(e.a[v]-2*u.a[v]+w.a[v])/12;
        cxy[v]=(e.by[v]-w.by[v]+n.bx[v]-s.bx[v])/8;
        cyy[v]=(n.a[v]-2*u.a[v]+s.a[v])/12;
    }
    Poly p;
    p.c[0]=prim_mean4(u);
    p.c[1]=prim_first4(u,cxx,cxy,cyy,0);
    p.c[2]=prim_first4(u,cxx,cxy,cyy,1);
    const V wm=prim_mean4(w), em=prim_mean4(e), sm=prim_mean4(s), nm=prim_mean4(n);
    const V eb=prim_differential(e.a,e.by), wb=prim_differential(w.a,w.by);
    const V nb=prim_differential(n.a,n.bx), sb=prim_differential(s.a,s.bx);
    // Use the same order of donor and central slopes in second differences.
    const V ubx=prim_differential(u.a,u.bx), uby=prim_differential(u.a,u.by);
    for (int v = 0; v < 4; ++v) {
        p.c[3][v]=(em[v]-2*p.c[0][v]+wm[v])/12;
        p.c[4][v]=(eb[v]-wb[v]+nb[v]-sb[v])/8;
        p.c[5][v]=(nm[v]-2*p.c[0][v]+sm[v])/12;
        p.c[6][v]=(em[v]-wm[v]-4*p.c[1][v])/44;
        p.c[7][v]=(eb[v]-2*uby[v]+wb[v])/12;
        p.c[8][v]=(nb[v]-2*ubx[v]+sb[v])/12;
        p.c[9][v]=(nm[v]-sm[v]-4*p.c[2][v])/44;
    }
    constexpr double d0 = 0.8, ds = 0.05;
    central = d0;
    if (!nonlinear) return lift_primitive(p,u.a,u.bx,u.by);

    // Side candidates take finite primitive differences from means alone.
    const V uw=prim_of(u.a), ww=prim_of(w.a), ew=prim_of(e.a);
    const V sw=prim_of(s.a), nw=prim_of(n.a);
    std::array<V, 4> bx, by;
    if (use_quadrant_candidates) {
        // Each quadrant uses the two face neighbors meeting at that corner.
        for (int v = 0; v < 4; ++v) {
            bx[0][v] = bx[2][v] = (uw[v] - ww[v]) / 2.0;
            bx[1][v] = bx[3][v] = (ew[v] - uw[v]) / 2.0;
            by[0][v] = by[1][v] = (uw[v] - sw[v]) / 2.0;
            by[2][v] = by[3][v] = (nw[v] - uw[v]) / 2.0;
        }
    } else {
        const V top_left=prim_of(cell(i-1,j+1).a), top_right=prim_of(cell(i+1,j+1).a);
        const V bottom_left=prim_of(cell(i-1,j-1).a), bottom_right=prim_of(cell(i+1,j-1).a);
        // Cardinal order N, S, E, W.
        for (int v = 0; v < 4; ++v) {
            bx[0][v] = (top_right[v] - top_left[v]) / 4.0;
            by[0][v] = (nw[v] - uw[v]) / 2.0;
            bx[1][v] = (bottom_right[v] - bottom_left[v]) / 4.0;
            by[1][v] = (uw[v] - sw[v]) / 2.0;
            bx[2][v] = (ew[v] - uw[v]) / 2.0;
            by[2][v] = (top_right[v] - bottom_right[v]) / 4.0;
            bx[3][v] = (uw[v] - ww[v]) / 2.0;
            by[3][v] = (top_left[v] - bottom_left[v]) / 4.0;
        }
    }
    for (int v = 0; v < 4; ++v) {
        for (int k = 0; k < 4; ++k) {
            p.c[1][v] -= ds * bx[k][v];
            p.c[2][v] -= ds * by[k][v];
        }
    }
    for (int m = 1; m < 10; ++m)
        for (double& coeff : p.c[m]) coeff /= d0;

    const double sound=std::sqrt(gamma_gas*uw[3]/uw[0]);
    const V scale{uw[0],sound,sound,uw[3]};
    std::array<double, 5> weights{};
    for (int v = 0; v < 4; ++v) {
        const double inv = 1.0 / (scale[v] * scale[v]);
        weights[0] += inv * cweno_indicator(p, v);
        for (int k = 0; k < 4; ++k)
            weights[k + 1] += inv * (bx[k][v] * bx[k][v] + by[k][v] * by[k][v]);
    }
    const auto extrema = std::minmax_element(weights.begin(), weights.end());
    const double tau = *extrema.second - *extrema.first;
    double total = 0.0;
    for (int k = 0; k < 5; ++k) {
        const double ratio = tau / (weights[k] + h * h);
        weights[k] = (k == 0 ? d0 : ds) * (1.0 + ratio * ratio);
        total += weights[k];
    }
    for (double& weight : weights) weight /= total;
    central = weights[0];
    // The optimal branch carries the evolved U moment. Each affine candidate
    // contributes its primitive slope through dU/dV at the target mean.
    V side_x{},side_y{};
    const double optimal_fraction=central/d0;
    // The affine candidates pass through V(A_i) so their intercept also
    // depends only on averages. The smooth optimal carries the mean of V.
    for (int v=0;v<4;++v)
        p.c[0][v]=uw[v]+optimal_fraction*(p.c[0][v]-uw[v]);
    for (int k=0;k<4;++k) {
        const double factor=weights[k+1]-optimal_fraction*ds;
        for (int v=0;v<4;++v) {
            side_x[v]+=factor*bx[k][v];
            side_y[v]+=factor*by[k][v];
        }
    }
    V bx_cons=cons_differential(u.a,side_x), by_cons=cons_differential(u.a,side_y);
    for (int v=0;v<4;++v) {
        bx_cons[v]+=optimal_fraction*u.bx[v];
        by_cons[v]+=optimal_fraction*u.by[v];
    }
    for (int m = 1; m < 10; ++m)
        for (double& coeff : p.c[m]) coeff *= central;
    for (int v = 0; v < 4; ++v) {
        for (int k = 0; k < 4; ++k) {
            p.c[1][v] += weights[k + 1] * bx[k][v];
            p.c[2][v] += weights[k + 1] * by[k][v];
        }
    }
    return lift_primitive(p,u.a,bx_cons,by_cons);
}
