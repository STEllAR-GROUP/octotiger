#pragma once

#include <algorithm>
#include <cmath>

#include "octotiger/unitiger/dg4_basis.hpp"

namespace unitiger_dg4 {

// Conserved ordering: density, three momenta, total energy. In primitive
// variables the last four entries are the three velocities and gas pressure.
inline double pressure(State const &u, double gamma) {
    double const kinetic = 0.5 * (u[1] * u[1] + u[2] * u[2] + u[3] * u[3]) / u[0];
    return (gamma - 1.) * (u[4] - kinetic);
}

inline bool admissible(State const &u, double gamma) {
    if (!(u[0] > 0. && std::isfinite(u[0]))) {
        return false;
    }
    double const p = pressure(u, gamma);
    return p > 0. && std::isfinite(p);
}

inline State primitive(State const &u, double gamma) {
    return {u[0], u[1] / u[0], u[2] / u[0], u[3] / u[0], pressure(u, gamma)};
}

inline State conserved(State const &w, double gamma) {
    double const kinetic = 0.5 * w[0] * (w[1] * w[1] + w[2] * w[2] + w[3] * w[3]);
    return {w[0], w[0] * w[1], w[0] * w[2], w[0] * w[3], w[4] / (gamma - 1.) + kinetic};
}

inline double minmod_theta(double left, double centered, double right) {
    constexpr double theta = 4. / 3.;
    if (left > 0. && centered > 0. && right > 0.) {
        return std::min({theta * left, centered, theta * right});
    }
    if (left < 0. && centered < 0. && right < 0.) {
        return std::max({theta * left, centered, theta * right});
    }
    return 0.;
}

inline State flux(State const &u, int axis, double gamma) {
    double const velocity = u[1 + axis] / u[0];
    double const p = pressure(u, gamma);
    State f{u[1 + axis], velocity * u[1], velocity * u[2], velocity * u[3], velocity * (u[4] + p)};
    f[1 + axis] += p;
    return f;
}

// Stationary-face ideal-gas specialization of the contact and star-state
// construction used in hanawa_and_mullen's riemann_hllc_cuda.hpp.
inline State hllc(State const &left, State const &right, int axis, double gamma) {
    int const normal = axis + 1;
    double const vl = left[normal] / left[0];
    double const vr = right[normal] / right[0];
    double const pl = pressure(left, gamma);
    double const pr = pressure(right, gamma);
    double const cl = std::sqrt(gamma * pl / left[0]);
    double const cr = std::sqrt(gamma * pr / right[0]);
    double const sl = std::min(vl - cl, vr - cr);
    double const sr = std::max(vl + cl, vr + cr);
    if (sl >= 0.) {
        return flux(left, axis, gamma);
    }
    if (sr <= 0.) {
        return flux(right, axis, gamma);
    }
    double const ql = left[0] * (sl - vl);
    double const qr = right[0] * (sr - vr);
    double const contact = (pr - pl + ql * vl - qr * vr) / (ql - qr);
    auto const &u = contact >= 0. ? left : right;
    double const v = contact >= 0. ? vl : vr;
    double const wave = contact >= 0. ? sl : sr;
    double const p = contact >= 0. ? pl : pr;
    double const q = contact >= 0. ? ql : qr;
    double const star_p = p + q * (contact - v);
    if (sl < contact && contact < sr && star_p > 0.) {
        double const density = q / (wave - contact);
        double const energy = ((wave - v) * u[4] - p * v + star_p * contact) / (wave - contact);
        State star{density, density * (u[1] / u[0]), density * (u[2] / u[0]),
            density * (u[3] / u[0]), energy};
        star[normal] = density * contact;
        if (admissible(star, gamma)) {
            State f{density * contact, star[1] * contact, star[2] * contact, star[3] * contact,
                contact * (energy + star_p)};
            f[normal] += star_p;
            return f;
        }
    }
    // Degenerate or nonphysical HLLC star state: use the same outer waves.
    auto const fl = flux(left, axis, gamma);
    auto const fr = flux(right, axis, gamma);
    State result{};
    for (size_t field = 0; field < result.size(); ++field) {
        result[field] =
            (sr * fl[field] - sl * fr[field] + sl * sr * (right[field] - left[field])) / (sr - sl);
    }
    return result;
}

}    // namespace unitiger_dg4
