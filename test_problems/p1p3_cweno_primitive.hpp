#pragma once

#include <cmath>
#include <stdexcept>

namespace primitive_detail {

// All divisions use the conserved cell mean, never a reconstructed state.
struct Origin {
    double rho, inv_rho, vx, vy, kinetic;

    explicit Origin(const V& a) : rho(a[0]) {
        if (!(rho > 0.0 && std::isfinite(rho)))
            throw std::runtime_error("inadmissible density in primitive conversion");
        inv_rho = 1.0 / rho;
        vx = a[1] * inv_rho;
        vy = a[2] * inv_rho;
        kinetic = 0.5 * (vx * vx + vy * vy);
    }

    V value(const V& a) const {
        return {rho, vx, vy, (gamma_gas - 1.0) * (a[3] - rho * kinetic)};
    }

    V differential(const V& b) const {
        return {b[0], (b[1] - vx * b[0]) * inv_rho, (b[2] - vy * b[0]) * inv_rho,
            (gamma_gas - 1.0) * (b[3] - vx * b[1] - vy * b[2] + kinetic * b[0])};
    }
};

inline double velocity_dot(const V& a, const V& b) {
    return a[1] * b[1] + a[2] * b[2];
}

} // namespace primitive_detail

inline V prim_of(const V& a) {
    return primitive_detail::Origin(a).value(a);
}

// K(A) b and J(A) dw, where K=dW/dU and J=dU/dW at the same conserved mean.
inline V prim_differential(const V& a, const V& b) {
    return primitive_detail::Origin(a).differential(b);
}

inline V cons_differential(const V& a, const V& dw) {
    const primitive_detail::Origin o(a);
    return {dw[0], o.rho * dw[1] + o.vx * dw[0], o.rho * dw[2] + o.vy * dw[0],
        dw[3] / (gamma_gas - 1.0) + a[1] * dw[1] + a[2] * dw[2] + o.kinetic * dw[0]};
}

// The average of W(U) through O(h^3) is W(A) + sum_d H[Bd,Bd]/6.
inline V prim_mean4(const Cell& c) {
    const primitive_detail::Origin o(c.a);
    const V bx = o.differential(c.bx), by = o.differential(c.by);
    V mean = o.value(c.a);
    for (int k = 1; k <= 2; ++k)
        mean[k] -= o.inv_rho * (bx[0] * bx[k] + by[0] * by[k]) / 3.0;
    mean[3] -= (gamma_gas - 1.0) * o.rho / 6.0
        * (primitive_detail::velocity_dot(bx, bx) + primitive_detail::velocity_dot(by, by));
    return mean;
}

inline V prim_first4(const Cell& c, const V& cxx, const V& cxy, const V& cyy, int axis) {
    const primitive_detail::Origin o(c.a);
    // b is the normal P1 mode, t the transverse mode, q the normal P2 mode
    // and m the mixed P1 x P1 mode. Each is expressed through K at the mean.
    const V b = o.differential(axis == 0 ? c.bx : c.by);
    const V t = o.differential(axis == 0 ? c.by : c.bx);
    const V q = o.differential(axis == 0 ? cxx : cyy);
    const V m = o.differential(cxy);
    const double rb = b[0] * o.inv_rho, rt = t[0] * o.inv_rho;
    const double rq = q[0] * o.inv_rho, rm = m[0] * o.inv_rho;
    V first = b;
    // Project the Taylor expansion onto 3 xi_axis. Its Hessian contributions
    // are 2H[b,q]/5 + H[t,m]/3, and its third derivative contributions are
    // T[b,b,b]/10 + T[b,t,t]/6 (b,t,q,m as conserved arguments here).
    for (int k = 1; k <= 2; ++k) {
        first[k] += -0.4 * (rb * q[k] + rq * b[k]) - (rt * m[k] + rm * t[k]) / 3.0
            + 0.6 * rb * rb * b[k] + (2.0 * rb * rt * t[k] + rt * rt * b[k]) / 3.0;
    }
    using primitive_detail::velocity_dot;
    first[3] += (gamma_gas - 1.0) * o.rho * (-0.4 * velocity_dot(b,q)
        - velocity_dot(t,m) / 3.0 + 0.3 * rb * velocity_dot(b,b)
        + (rb * velocity_dot(t,t) + 2.0 * rt * velocity_dot(b,t)) / 6.0);
    return first;
}
