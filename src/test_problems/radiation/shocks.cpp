// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/test_problems/radiation/shocks.hpp"
#include "octotiger/grid.hpp"
#include "octotiger/physcon.hpp"

#include <algorithm>
#include <cmath>

namespace {
// Planar wall-frame adaptation of Ensman (1994), sections 5.1 and 5.2.
// https://doi.org/10.1086/173889. All quantities are in CGS.
constexpr double density = 7.78e-10;
constexpr double mu = 0.5;

struct shock_state {
    double vx, internal, energy;

    double hydro(int f) const {
        switch (f) {
        case rho_i:
        case spc_i: return density;
        case sx_i: return density * vx;
        case egas_i: return internal + 0.5 * density * vx * vx;
        case tau_i: return std::pow(internal, 1. / grid::get_fgamma());
        default: return 0.;
        }
    }

    double radiation(int f) const {
        if (f == rad_grid::er_i) return energy;
        if (f == rad_grid::fx_i) return (4. / 3.) * vx * energy;
        return 0.;
    }
};

shock_state cell(double temperature, double half_change) {
    const auto& pc = physcon();
    const double vx = opts().problem == SUBCRITICAL_SHOCK ? -6.e5 : -2.e6;
    const double internal = density * pc.kb * temperature / (mu * pc.mh * (grid::get_fgamma() - 1.));
    // Exact cell average of T^4 for a linear ramp with endpoints T +/- d.
    const double t2 = temperature * temperature, d2 = half_change * half_change;
    const double mean_t4 = t2 * t2 + 2. * t2 * d2 + d2 * d2 / 5.;
    return {vx, internal, (4. * pc.sigma / pc.c) * mean_t4};
}

template<bool radiation>
void boundary(std::vector<std::vector<real>>& U, geo::face face) {
    constexpr int width = radiation ? RAD_BW : H_BW;
    constexpr int n = INX + 2 * width, plane = n * n;
    constexpr int odd = radiation ? rad_grid::fx_i : sx_i;
    if (face == geo::FXP) {
        // Fixed upstream reservoir. Fill every x plane without allocating
        // an initialization vector on each radiation substep.
        const auto upstream = cell(10., 0.);
        for (int f = 0; f < int(U.size()); ++f) {
            const double value = radiation ? upstream.radiation(f) : upstream.hydro(f);
            std::fill_n(U[f].data() + (n - width) * plane, width * plane, value);
        }
    } else if (face == geo::FXM) {
        for (int f = 0; f < int(U.size()); ++f) {
            for (int k = 0; k < width; ++k) {
                const auto* src = U[f].data() + (2 * width - 1 - k) * plane;
                auto* dst = U[f].data() + k * plane;
                if (f == odd) {
                    for (int j = 0; j < plane; ++j) dst[j] = -src[j];
                } else {
                    std::copy_n(src, plane, dst);
                }
            }
        }
    } else {
        // Transverse faces extrapolate the nearest interior plane, with
        // no sign clipping of momentum or radiation flux.
        const bool lower = face.get_side() == geo::MINUS;
        const int src = lower ? width : n - width - 1, dst = lower ? 0 : n - width;
        if (face.get_dimension() == geo::YDIM) {
            for (auto& field : U) {
                for (int i = 0; i < n; ++i) {
                    auto* p = field.data() + i * plane;
                    for (int k = 0; k < width; ++k)
                        std::copy_n(p + src * n, n, p + (dst + k) * n);
                }
            }
        } else {
            for (auto& field : U)
                for (int i = 0; i < plane; ++i)
                    std::fill_n(field.data() + i * n + dst, width, field[i * n + src]);
        }
    }
}
} // namespace

std::vector<double> radiation_shock_init(double x, double, double, double dx) {
    const double half_length = opts().xscale;
    const double gradient = 37.5 / half_length;
    // Interior cells span 85 K at the wall to 10 K at the inlet.
    // The grid constructor also samples ghost cells outside the box.
    const auto state = x <= -half_length ? cell(85., 0.) : x >= half_length ? cell(10., 0.) :
        cell(47.5 - gradient * x, 0.5 * gradient * dx);
    const int fields = opts().n_fields;
    std::vector<double> u;
    u.reserve(fields + NRF);
    for (int f = 0; f < fields; ++f) u.push_back(state.hydro(f));
    for (int f = 0; f < NRF; ++f) u.push_back(state.radiation(f));
    return u;
}

void radiation_shock_hydro_boundary(std::vector<std::vector<real>>& U, geo::face face) {
    boundary<false>(U, face);
}

void radiation_shock_rad_boundary(std::vector<std::vector<real>>& U, geo::face face) {
    boundary<true>(U, face);
}
