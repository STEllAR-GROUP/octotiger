// Exact ideal-gas Riemann sampler adapted from Dominic C. Marcello's MathLib.
// https://github.com/dmarce1/mathlib/blob/4bbad342cd6c5d8a223c4f17c4b950663de1f50b/include/mathlib/riemann/exact.hpp
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace unitiger_riemann {

struct exact_sample {
    long double rho, velocity, pressure;
    bool left;
};

// Sample at xi=0 in the frame of the face. The contact selects the donor
// of all transverse velocities. Wide intermediates keep extreme input
// scalings representable when the approximate flux has overflowed.
inline exact_sample sample_exact(double rho_l, double relative_velocity_l, double pressure_l,
        double rho_r, double relative_velocity_r, double pressure_r, double gamma) {
    using real = long double;
    const real g = gamma, gm = g - 1, gp = g + 1;
    struct gas {
        real rho, u, p, c;
    };
    const auto make_gas = [g](real rho, real u, real p) {
        if (!(std::isfinite(rho) && rho > 0 && std::isfinite(u) && std::isfinite(p) && p > 0)) {
            throw std::domain_error("Exact Riemann solver requires positive finite density and pressure and finite velocity");
        }
        return gas{rho, u, p, std::sqrt(g * p / rho)};
    };
    if (!(std::isfinite(g) && gm > 0)) {
        throw std::domain_error("Exact Riemann solver requires gamma greater than one");
    }
    const gas l = make_gas(rho_l, relative_velocity_l, pressure_l);
    const gas r = make_gas(rho_r, relative_velocity_r, pressure_r);
    const real alpha = gm / (2*g);
    const auto upstream = [](const gas& side, bool left) {
        return exact_sample{side.rho, side.u, side.p, left};
    };
    // In a self-similar fan sampled at xi=0, the velocity is sonic.
    const auto fan = [&](const gas& side, bool left) {
        const real direction = left ? 1 : -1;
        const real c = (2*side.c + direction * gm * side.u) / gp;
        const real ratio = c / side.c;
        return exact_sample{side.rho * std::pow(ratio, 2/gm), direction*c,
            side.p * std::pow(ratio, 1/alpha), left};
    };
    const real du = r.u - l.u;
    const real rare_numerator = l.c + r.c - gm*du/2;
    if (rare_numerator <= 0) {
        if (l.u - l.c >= 0) return upstream(l, true);
        if (l.u + 2*l.c/gm > 0) return fan(l, true);
        if (r.u - 2*r.c/gm >= 0) return {0, 0, 0, true};
        if (r.u + r.c > 0) return fan(r, false);
        return upstream(r, false);
    }

    // Toro's monotone pressure function and its derivative on each side.
    const auto wave = [&](const gas& side, real p) -> std::pair<real, real> {
        if (p > side.p) {
            const real b = (gm/gp)*side.p;
            const real gain = std::sqrt(2 / (gp * side.rho * (p + b)));
            return {(p - side.p)*gain, gain*(1 - (p - side.p)/(2*(p + b)))};
        }
        const real log_power = alpha * std::log(p / side.p);
        return {2*side.c/gm * std::expm1(log_power), side.c/(g*p) * std::exp(log_power)};
    };
    real lo = std::min(l.p, r.p);
    real p;
    if (wave(l, lo).first + wave(r, lo).first + du >= 0) {
        // Both waves are rarefactions, so their pressure equation is explicit.
        const real den = l.c*std::pow(lo/l.p, alpha) + r.c*std::pow(lo/r.p, alpha);
        p = lo*std::pow(rare_numerator/den, 1/alpha);
    } else {
        real hi = std::max(l.p, r.p);
        if (wave(l, hi).first + wave(r, hi).first + du < 0) {
            // For p >= 2*max(pL,pR), either shock contributes at least
            // sqrt(p/(3*(gamma+1)*rho)). This brackets even strong collisions.
            hi = std::max(2*hi, 4*gp*std::min(l.rho, r.rho)*du*du);
        }
        p = std::sqrt(lo)*std::sqrt(hi);
        const real tol = 8*std::numeric_limits<real>::epsilon();
        for (int i = 0; ; ++i) {
            const auto left = wave(l, p), right = wave(r, p);
            const real residual = left.first + right.first + du;
            if (std::abs(residual) <= tol*(std::abs(left.first) + std::abs(right.first) + std::abs(du))) break;
            if (i == 100) throw std::runtime_error("Exact Riemann pressure iteration failed");
            if (residual < 0) lo = p;
            else hi = p;
            const real trial = p - residual/(left.second + right.second);
            // Geometric bisection also works across many decades of pressure.
            const real next = trial > lo && trial < hi ? trial : std::sqrt(lo)*std::sqrt(hi);
            if (std::abs(next-p) <= tol*p) break;
            p = next;
        }
    }
    if (!(std::isfinite(p) && p > 0)) {
        throw std::runtime_error("Exact Riemann star pressure is unrepresentable");
    }
    // Both side formulas agree at the root. Choose the smaller roundoff
    // scale, including sensitivity to the last bit of the star pressure.
    const auto fl = wave(l, p), fr = wave(r, p);
    const real scale_l = std::abs(l.u) + std::abs(fl.first) + p*fl.second;
    const real scale_r = std::abs(r.u) + std::abs(fr.first) + p*fr.second;
    const real contact = scale_l <= scale_r ? l.u - fl.first : r.u + fr.first;
    const bool left = contact >= 0;
    const gas& side = left ? l : r;
    const real direction = left ? 1 : -1;
    const real ratio = p/side.p;
    if (p > side.p) {
        const real shock = side.u - direction*side.c*std::sqrt((gp*ratio + gm)/(2*g));
        if (direction*shock >= 0) return upstream(side, left);
        return {side.rho * (gp*ratio + gm)/(gm*ratio + gp), contact, p, left};
    }
    if (direction*side.u >= side.c) return upstream(side, left);
    if (direction*contact >= side.c*std::pow(ratio, alpha)) return fan(side, left);
    return {side.rho*std::pow(ratio, 1/g), contact, p, left};
}

} // namespace unitiger_riemann
