// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#include "octotiger/radiation/m1.hpp"
#include "octotiger/unitiger/safe_real.hpp"
#include "octotiger/unitiger/util.hpp"

namespace octotiger::radiation {

using moments = std::array<double, 4>;

inline double reduced_flux_squared(const moments& q) {
    return q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
}

// q contains E and F/(cE). Return the positive frozen-Eddington signal speed
// in the lab frame and the conservative flux relative to the moving face.
inline double m1_physical_flux(const moments& q, int dim, double c, double chat,
        double mesh_speed, moments& state, moments& flux) {
    const double energy = std::max(q[0], 0.0);
    double f2 = reduced_flux_squared(q);
    // AMR interpolation or roundoff can give even a donor cell |f| > 1.
    const double scale = f2 > 1.0 ? 1.0 / std::sqrt(f2) : 1.0;
    const auto D = m1_eddington(std::min(f2, 1.0));
    const double fn = scale * q[1 + dim];
    const double directed = D.directed * fn;
    const double cE = c * energy;
    state[0] = energy;
    flux[0] = (chat * fn - mesh_speed) * energy;
    for (int d = 0; d < 3; ++d) {
        const double f = scale * q[1 + d];
        const double Dnd = directed * f + (d == dim ? D.isotropic : 0.0);
        state[1 + d] = cE * f;
        flux[1 + d] = cE * (chat * Dnd - mesh_speed * f);
    }
    // Quokka floors transverse signal speeds even for a perfectly collimated beam.
    return chat * std::max(0.1, std::sqrt(D.isotropic + directed * fn));
}

inline moments m1_hll_flux(const moments& left, const moments& right, int dim,
        double c, double chat, double mesh_speed) {
    moments ul, ur, fl, fr;
    const double sl = -m1_physical_flux(left, dim, c, chat, mesh_speed, ul, fl) - mesh_speed;
    if (sl >= 0.0) {
        return fl;
    }
    const double sr = m1_physical_flux(right, dim, c, chat, mesh_speed, ur, fr) - mesh_speed;
    if (sr <= 0.0) {
        return fr;
    }
    const double inverse_width = 1.0 / (sr - sl);
    const double wl = sr * inverse_width;
    const double wr = -sl * inverse_width;
    const double jump = sl * wl;
    moments result;
    for (int n = 0; n < 4; ++n) {
        result[n] = wl * fl[n] + wr * fr[n] + jump * (ur[n] - ul[n]);
    }
    return result;
}

// Fourth-order interpolation of cell averages to the face between b and c.
inline moments ppm_face(const moments& a, const moments& b, const moments& c, const moments& d) {
    moments face;
    for (int n = 0; n < 4; ++n) {
        face[n] = 0.5 * (b[n] + c[n]) + ((b[n] - a[n]) + (c[n] - d[n])) / 12.0;
    }
    return face;
}

// Quokka's monotone PPM (Wibking & Krumholz 2022), including the MC linear
// profile where the interpolated parabola has an extremum inside the cell.
inline void limit_ppm_edges(const moments& prev, const moments& cell, const moments& next,
        moments& lower, moments& upper) {
    for (int n = 0; n < 4; ++n) {
        const double q = cell[n];
        const auto bounds = std::minmax({prev[n], q, next[n]});
        lower[n] = std::clamp(lower[n], bounds.first, bounds.second);
        upper[n] = std::clamp(upper[n], bounds.first, bounds.second);
        const double dl = q - lower[n], dr = upper[n] - q;
        if (dl * dr <= 0.0) {
            const double half_slope = 0.5 * minmod_theta(next[n] - q, q - prev[n], 2.0);
            lower[n] = q - half_slope;
            upper[n] = q + half_slope;
        } else if (std::abs(dl) >= 2.0 * std::abs(dr)) {
            lower[n] = q - 2.0 * dr;
        } else if (std::abs(dr) >= 2.0 * std::abs(dl)) {
            upper[n] = q + 2.0 * dl;
        }
    }
}

} // namespace octotiger::radiation
