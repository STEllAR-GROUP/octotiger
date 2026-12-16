// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/test_problems/radiation/static.hpp"
#include "octotiger/grid.hpp"
#include "octotiger/options.hpp"
#include "octotiger/physcon.hpp"
#include "octotiger/radiation/cpu_kernel.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace {
using namespace radiation_static;
constexpr double pi = 3.14159265358979323846;
using moments = std::array<double, NRF>;

// Exact one-dimensional cell average of the periodized Gaussian.
// More distant images have equal (saturated) endpoint erf values.
double gaussian_average(double x, double dx) {
    const double xc = std::remainder(x, gaussian_length);
    double sum = 0.;
    for (int image = -1; image <= 1; ++image) {
        const double center = xc + image * gaussian_length;
        sum += std::erf((center + .5 * dx) / gaussian_width)
             - std::erf((center - .5 * dx) / gaussian_width);
    }
    return .5 * std::sqrt(pi) * gaussian_width / dx * sum;
}

// Positive tensor-product quadrature averages E and F together, so the
// cell average remains realizable. The finite core has radius dx and
// intersects just the eight source cells, with equal power in each.
struct sphere_cell {
    double rho;
    moments rad;
};

sphere_cell sphere_average(double x, double y, double z, double dx, double c, double ar, bool heating) {
    const double power = (heating ? initial_luminosity : luminosity) / (4. * pi);
    const double edge = power / (c * sphere_radius * sphere_radius);
    const double t2 = initial_surface_temperature * initial_surface_temperature;
    const double surface = heating ? ar * t2 * t2 : std::sqrt(3.) * edge;
    const double coefficient = 3. * sphere_chi * power / c;
    const double inv_core = 1. / dx;
    const double inv_core3 = inv_core * inv_core * inv_core;
    // Four-point Gauss-Legendre nodes and weights on [-1/2, 1/2].
    constexpr double node[] = {-.4305681557970263, -.1699905217924281, .1699905217924281, .4305681557970263};
    constexpr double weight[] = {.1739274225687269, .3260725774312731, .3260725774312731, .1739274225687269};
    sphere_cell result{0., {0., 0., 0., 0.}};
    for (int i = 0; i < 4; ++i) {
        const double a = x + dx * node[i];
        for (int j = 0; j < 4; ++j) {
            const double b = y + dx * node[j];
            for (int k = 0; k < 4; ++k) {
                const double d = z + dx * node[k];
                const double w = weight[i] * weight[j] * weight[k];
                const double r2 = a * a + b * b + d * d;
                const double r = std::sqrt(r2);
                const double inv = 1. / std::max(r, dx);
                const double flux = w * power * inv * inv * inv;
                result.rad[rad_grid::fx_i] += flux * a;
                result.rad[rad_grid::fy_i] += flux * b;
                result.rad[rad_grid::fz_i] += flux * d;
                if (r <= sphere_radius) {
                    // Equation (9) matched to a uniformly emitting core,
                    // with F proportional to r and continuous at its edge.
                    const double potential = r < dx ? 1.5 * inv_core - .5 * r2 * inv_core3 : inv;
                    result.rad[rad_grid::er_i] += w * (surface + coefficient * (potential - 1. / sphere_radius));
                    result.rho += w * sphere_density;
                } else {
                    // Continue L/(4 pi r^2) through the transparent exterior.
                    // Match the surface E and approach F/(cE) = 1 at large r.
                    const double s2 = (sphere_radius * sphere_radius) / r2;
                    result.rad[rad_grid::er_i] += w * s2 * (edge + (surface - edge) * s2);
                    result.rho += w * exterior_density;
                }
            }
        }
    }
    return result;
}
} // namespace

std::vector<double> radiation_static_init(double x, double y, double z, double dx) {
    using namespace radiation_static;
    const auto& options = opts();
    const double gamma = grid::get_fgamma();
    double rho, heat;
    moments rad;
    if (options.problem == RADIATION_GAUSSIAN_PULSE) {
        rho = heat = 1.;
        const double pulse = gaussian_amplitude * gaussian_average(x, dx) *
            gaussian_average(y, dx) * gaussian_average(z, dx);
        rad = {gaussian_background + pulse, 0., 0., 0.};
    } else {
        const auto& pc = physcon();
        const double ar = 4. * pc.sigma / pc.c;
        const auto cell = sphere_average(x, y, z, dx, pc.c, ar, options.problem == ENSMAN_HEATING);
        rho = cell.rho;
        rad = cell.rad;
        // Start in cellwise thermal equilibrium, including at the interface.
        const double temperature = std::sqrt(std::sqrt(rad[rad_grid::er_i] / ar));
        constexpr double mu = .5;
        heat = rho * pc.kb * temperature / (mu * pc.mh * (gamma - 1.));
    }

    // Only the first species carries mass. All momenta are initially zero.
    std::vector<double> state;
    state.reserve(options.n_fields + NRF);
    for (int f = 0; f < options.n_fields; ++f) {
        if (f == rho_i || f == spc_i) state.push_back(rho);
        else if (f == egas_i) state.push_back(heat);
        else if (f == tau_i) state.push_back(std::pow(heat, 1. / gamma));
        else state.push_back(0.);
    }
    state.insert(state.end(), rad.begin(), rad.end());
    return state;
}

namespace radiation_static {
// A centered periodic pulse is even under reflection in each box face,
// apart from the normal flux, which is odd. Mirror whole ghost layers.
void reflect(std::vector<std::vector<real>>& u, geo::face face) {
    constexpr int stride[] = {RAD_NX * RAD_NX, RAD_NX, 1};
    const int axis = face.get_dimension();
    const int normal = stride[axis];
    const int row = axis == 0 ? RAD_NX : RAD_NX * RAD_NX;
    const int col = axis == 2 ? RAD_NX : 1;
    const bool lower = face.get_side() == geo::MINUS;
    for (int f = 0; f < NRF; ++f) {
        const double sign = f == rad_grid::fx_i + axis ? -1. : 1.;
        for (int k = 0; k < RAD_BW; ++k) {
            const int src = lower ? RAD_BW + k : RAD_BW + INX - 1 - k;
            const int dst = lower ? RAD_BW - 1 - k : RAD_BW + INX + k;
            for (int i = 0; i < RAD_NX; ++i) {
                for (int j = 0; j < RAD_NX; ++j) {
                    const int base = i * row + j * col;
                    u[f][base + dst * normal] = sign * u[f][base + src * normal];
                }
            }
        }
    }
}

// Static material has no kinetic work. Scattering damps F exactly in a
// backward Euler stage and absorption conserves E + gas internal energy.
void exchange(std::vector<std::vector<real>>& u, const std::vector<real>& rho,
    std::vector<real>& gas, std::vector<real>& tau, double dt, bool predictor) {
    const bool pulse = opts().problem == RADIATION_GAUSSIAN_PULSE;
    const auto& pc = physcon();
    const double gamma = grid::get_fgamma();
    const double ar = 4. * pc.sigma / pc.c;
    const double to_temperature = .5 * (gamma - 1.) * pc.mh / pc.kb;
    const double fraction = absorption_fraction(opts().problem);
    const double length = pc.c * dt;
    const double scatter = 1. / (1. + length * gaussian_chi);
    for (int i = 0; i < INX; ++i)
        for (int j = 0; j < INX; ++j)
            for (int k = 0; k < INX; ++k) {
                const int r = rindex(i + RAD_BW, j + RAD_BW, k + RAD_BW);
                double factor = scatter;
                if (!pulse) {
                    const int h = hindex(i + H_BW, j + H_BW, k + H_BW);
                    const double depth = length * sphere_extinction(rho[h]);
                    factor = 1. / (1. + depth);
                    const double kp = depth * fraction;
                    const double e0 = u[rad_grid::er_i][r], heat = gas[h];
                    const double inv_cv = to_temperature / rho[h];
                    double e;
                    auto residual = [&](double trial) {
                        e = trial;
                        const double change = e - e0;
                        const double t = (heat - change) * inv_cv;
                        const double t2 = t * t;
                        return change + kp * (e - ar * t2 * t2);
                    };
                    octotiger::radiation::detail::solve_energy_exchange(heat, e0, heat, residual);
                    gas[h] -= (predictor ? .5 : 1.) * (e - e0);
                    u[rad_grid::er_i][r] = e;
                    tau[h] = std::pow(gas[h], 1. / gamma);
                }
                for (int f = rad_grid::fx_i; f <= rad_grid::fz_i; ++f)
                    u[f][r] *= factor;
            }
}
} // namespace radiation_static
