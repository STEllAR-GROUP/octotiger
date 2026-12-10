#pragma once

#include <array>
#include <cstdint>
#include <limits>

#include "octotiger/unitiger/dg4_basis.hpp"
#include "octotiger/unitiger/dg4_euler.hpp"

namespace unitiger_dg4 {
namespace predictor_detail {

    // A product of ordinary Taylor series has one term for each componentwise
    // split of a multi-index. Across all four-dimensional cubics there are 165.
    struct ProductTerm
    {
        std::uint8_t left, right;
    };

    struct FluxDerivative
    {
        int mode;
        int begin, end;
        std::array<int, 3> power, target;
        int time;
    };

    struct DerivativePlan
    {
        std::array<ProductTerm, 165> terms{};
        std::array<FluxDerivative, 34> steps{};
    };

    inline constexpr auto derivative_plan = [] {
        DerivativePlan plan{};
        int term = 0;
        int step = 0;
        // Evaluate all spatial derivatives at a given time order before advancing
        // that order. The velocity quotient also needs increasing spatial degree.
        for (int t = 0; t < 3; ++t) {
            for (int degree = 0; degree <= 3 - t; ++degree) {
                for (int z = 0; z <= degree; ++z) {
                    for (int y = 0; y <= degree - z; ++y) {
                        int const x = degree - z - y;
                        auto &s = plan.steps[step++];
                        s.mode = index(x, y, z, t);
                        s.time = t;
                        s.power = {x, y, z};
                        s.target = {x ? index(x - 1, y, z, t + 1) : -1,
                            y ? index(x, y - 1, z, t + 1) : -1, z ? index(x, y, z - 1, t + 1) : -1};
                        s.begin = term;
                        for (int l = 0; l <= t; ++l) {
                            for (int k = 0; k <= z; ++k) {
                                for (int j = 0; j <= y; ++j) {
                                    for (int i = 0; i <= x; ++i) {
                                        plan.terms[term++] = {
                                            static_cast<std::uint8_t>(index(i, j, k, l)),
                                            static_cast<std::uint8_t>(
                                                index(x - i, y - j, z - k, t - l))};
                                    }
                                }
                            }
                        }
                        s.end = term;
                    }
                }
            }
        }
        return plan;
    }();

    inline SpaceTime spatial_taylor(Modal const &modal) {
        SpaceTime q{};
        // A total-degree cubic has at most one Legendre factor of degree 2 or 3.
        for (int m = 0; m < 20; ++m) {
            auto a = exponents(m);
            double leading = 1.0;
            for (int d = 0; d < 3; ++d) {
                if (a[d] >= 2) {
                    leading = a[d] == 2 ? 1.5 : 2.5;
                    double const lower = 1.0 - leading;
                    a[d] -= 2;
                    auto &entry = q[index(a[0], a[1], a[2])];
                    for (int f = 0; f < 5; ++f) {
                        entry[f] += lower * modal[m][f];
                    }
                    break;
                }
            }
            for (int f = 0; f < 5; ++f) {
                q[m][f] += leading * modal[m][f];
            }
        }
        return q;
    }

    inline SpaceTime spacetime_legendre(Modal const &modal, SpaceTime &q) {
        // At positive time order, only the first time layer can have a spatial
        // quadratic. Convert x² = (1 + 2 P2(x))/3 before changing the time basis.
        for (int d = 0; d < 3; ++d) {
            auto &quadratic = q[index(d == 0 ? 2 : 0, d == 1 ? 2 : 0, d == 2 ? 2 : 0, 1)];
            auto &constant = q[index(0, 0, 0, 1)];
            for (int f = 0; f < 5; ++f) {
                double const third = quadratic[f] / 3.0;
                constant[f] += third;
                quadratic[f] = 2.0 * third;
            }
        }
        // s^t, s = (1 + tau)/2, expressed in P_j(tau) on [-1,1].
        constexpr double time_basis[4][4] = {{1.0, 0.0, 0.0, 0.0}, {0.5, 0.5, 0.0, 0.0},
            {1.0 / 3.0, 0.5, 1.0 / 6.0, 0.0}, {0.25, 0.45, 0.25, 0.05}};
        SpaceTime result{};
        for (int m = 0; m < 20; ++m) {
            result[m] = modal[m];
        }
        for (int m = 20; m < 35; ++m) {
            auto const a = exponents(m);
            for (int t = 0; t <= a[3]; ++t) {
                auto &out = result[index(a[0], a[1], a[2], t)];
                double const factor = time_basis[a[3]][t];
                for (int f = 0; f < 5; ++f) {
                    out[f] += factor * q[m][f];
                }
            }
        }
        return result;
    }

}    // namespace predictor_detail

// Cauchy–Kowalevski local Euler predictor on reference coordinates [-1,1]^3.
// Its input is at the start of the step, and its output time coordinate is
// tau in [-1,1]. The internal ordinary Taylor variable is s = (t-t_n)/dt.
inline SpaceTime predict(Modal const &modal, double dt_over_dx, double gamma) {
    using namespace predictor_detail;
    auto q = spatial_taylor(modal);
    auto const &center = q[0];
    if (!admissible(center, gamma)) {
        // The caller rejects this predictor and reconstructs from cell means.
        q[0].fill(std::numeric_limits<double>::quiet_NaN());
        return q;
    }
    double const inv_rho = 1.0 / center[0];
    std::array<std::array<double, 3>, 35> velocity{};
    std::array<double, 35> energy_plus_pressure{};
    std::array<double, 3> const time_scale = {
        -2.0 * dt_over_dx, -dt_over_dx, -2.0 * dt_over_dx / 3.0};
    for (auto const &s : derivative_plan.steps) {
        auto const &state = q[s.mode];
        auto &v = velocity[s.mode];
        for (int d = 0; d < 3; ++d) {
            v[d] = state[1 + d];
        }
        // Divide m by rho coefficient by coefficient; the first split is
        // rho[0] * v[mode], the single unknown in this quotient.
        for (int j = s.begin + 1; j < s.end; ++j) {
            auto const pair = derivative_plan.terms[j];
            for (int d = 0; d < 3; ++d) {
                v[d] -= q[pair.left][0] * velocity[pair.right][d];
            }
        }
        for (double &value : v) {
            value *= inv_rho;
        }
        std::array<double, 3> diagonal{};
        for (int j = s.begin; j < s.end; ++j) {
            auto const pair = derivative_plan.terms[j];
            for (int d = 0; d < 3; ++d) {
                diagonal[d] += q[pair.left][1 + d] * velocity[pair.right][d];
            }
        }
        double const p =
            (gamma - 1.0) * (state[4] - 0.5 * (diagonal[0] + diagonal[1] + diagonal[2]));
        energy_plus_pressure[s.mode] = state[4] + p;
        for (int d = 0; d < 3; ++d) {
            if (s.power[d] == 0) {
                continue;
            }
            // Coefficient of the d-flux, followed by its contribution to
            // q_(a-e_d,t+1) = -(2 dt/dx) a_d F_(a,t)/(t+1).
            int const b = (d + 1) % 3;
            int const c = (d + 2) % 3;
            State flux{};
            flux[0] = state[1 + d];
            flux[1 + d] = diagonal[d] + p;
            for (int j = s.begin; j < s.end; ++j) {
                auto const pair = derivative_plan.terms[j];
                double const normal_velocity = velocity[pair.right][d];
                flux[1 + b] += q[pair.left][1 + b] * normal_velocity;
                flux[1 + c] += q[pair.left][1 + c] * normal_velocity;
                flux[4] += energy_plus_pressure[pair.left] * normal_velocity;
            }
            auto &target = q[s.target[d]];
            double const scale = time_scale[s.time] * s.power[d];
            for (int f = 0; f < 5; ++f) {
                target[f] += scale * flux[f];
            }
        }
    }
    return spacetime_legendre(modal, q);
}

}    // namespace unitiger_dg4
