// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/radiation/m1.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace octotiger::radiation::detail {
using source_vector = std::array<double, 3>;

inline double source_dot(const source_vector& a, const source_vector& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

struct grey_source_state {
    double radiation, thermal, energy_exchange;
    source_vector flux, flux_exchange;
};

// An energy mean larger than the flux mean can absorb energy faster than
// momentum. Project the flux onto the M1 cone and return the lost momentum
// to the gas, accounting for the recoil in its thermal energy.
inline void enforce_source_causality(grey_source_state& state, const source_vector& beta) {
    const double q2 = source_dot(state.flux, state.flux);
    if (q2 <= state.radiation * state.radiation) {
        return;
    }
    constexpr double margin = 1.0 - 8.0 * std::numeric_limits<double>::epsilon();
    const double norm = std::sqrt(q2);
    const double parallel_velocity = source_dot(beta, state.flux) / norm;
    double recoil = norm - margin * state.radiation;
    state.thermal -= recoil * (parallel_velocity + 0.5 * recoil);
    if (state.thermal < 0.0) {
        // A very cold gas can exhaust its heat paying for recoil. Reduce E
        // and |q| together until the returned energy pays the kinetic cost.
        const double slope = 1.0 - margin * (parallel_velocity + recoil);
        const double disc = slope * slope + 2.0 * margin * margin * state.thermal;
        if (!(slope > 0.0 && disc >= 0.0)) {
            throw std::runtime_error("Inadmissible Quokka gas recoil");
        }
        const double refund = -2.0 * state.thermal / (slope + std::sqrt(disc));
        if (refund > state.radiation) {
            throw std::runtime_error("Quokka recoil exceeds available energy");
        }
        state.radiation -= refund;
        state.energy_exchange -= refund;
        state.thermal = 0.0;
        recoil += margin * refund;
    }
    const double scale = margin * state.radiation / norm;
    for (int d = 0; d < 3; ++d) {
        state.flux_exchange[d] -= recoil * (state.flux[d] / norm);
        state.flux[d] *= scale;
    }
}

// He, Wibking & Krumholz (2024), eqs. 3-4 and 30-33. In these units gas
// energy is divided by rho*c^2, radiation by rho*c*c_hat, velocity by c,
// and physical radiation flux by rho*c^2*c_hat. Each corresponding gas and
// radiation exchange is then equal and opposite. The material callback gives
// the Planck/energy and flux optical depths c_hat*dt*chi at the NEW temperature.
// Both material laws in opacities.hpp have B = equilibrium_ratio * thermal.
template<class Opacity>
grey_source_state grey_source_step(double E0, double thermal0, const source_vector& q0,
    const source_vector& beta0, double equilibrium_ratio, Opacity opacity) {
    constexpr double tol = 1.0e-13;
    grey_source_state state{E0, thermal0, 0.0, q0, {}};
    if (E0 == 0.0 && thermal0 == 0.0 && source_dot(q0, q0) == 0.0) {
        return state;
    }
    source_vector beta = beta0;
    for (int outer = 0; outer < 80; ++outer) {
        source_vector f;
        const double flux_norm = std::sqrt(source_dot(state.flux, state.flux));
        const double flux_scale = std::max(state.radiation, flux_norm);
        for (int d = 0; d < 3; ++d) {
            f[d] = flux_scale > 0.0 ? state.flux[d] / flux_scale : 0.0;
        }
        const double f2 = source_dot(f, f);
        const auto D = m1_eddington(std::min(f2, 1.0));
        const double b2 = source_dot(beta, beta), bf = source_dot(beta, f);
        const double bDb = D.isotropic * b2 + D.directed * bf * bf;
        const double boost = 1.0 + 0.5 * b2;
        const double bq0 = source_dot(beta, q0);
        // K0-K = (beta0 + beta).(q-q0)/2, free of kinetic-energy cancellation.
        double available = thermal0;
        for (int d = 0; d < 3; ++d) {
            available += 0.5 * (beta0[d] + beta[d]) * state.flux_exchange[d];
        }
        const double total = E0 + available;
        if (!(total > 0.0)) {
            throw std::runtime_error("Quokka source has no positive thermal/radiation energy");
        }

        double lo = 0.0, hi = total;
        double thermal = state.thermal > 0.0 ? std::min(state.thermal, hi) : 0.5 * hi;
        double p, r, s, bq, E, next_thermal, exchange;
        double last_thermal = 0.0, last_error = 0.0;
        for (int inner = 0; ; ++inner) {
            const auto depth = opacity(thermal);
            if (depth[0] == 0.0 && depth[1] == 0.0 && outer == 0 && inner == 0) {
                return state;
            }
            // p and r are the Planck and Rosseland optical steps. Scale
            // both sides of the stage equations by s before eliminating q.
            s = 1.0 / std::max({1.0, depth[0], depth[1]});
            p = s * depth[0];
            r = s * depth[1];
            // Eliminate beta.q from the energy residual using beta dotted with
            // the implicit flux equation. This couples scattering work even at
            // large optical depth. s scales the identity in each equation.
            const double parallel = s + r * boost + 2.0 * (r - p) * b2;
            const double weight = (2.0 * p - r) / parallel;
            const double one_plus_weight = (s + 0.5 * r * b2 + 2.0 * p + 2.0 * (r - p) * b2) / parallel;
            const double emission = p * (boost + weight * b2) * equilibrium_ratio;
            const double absorption = p * (boost + bDb) - one_plus_weight * ((r - p) * b2 + r * bDb);
            const double work = s * weight * bq0;
            const double den = s + absorption + emission;
            // Solve E + e = total and the energy exchange equation together.
            // Evaluate E, e and the exchange separately to retain increments
            // that would be lost by subtracting nearly equal energies.
            E = (s * E0 + work + emission * total) / den;
            next_thermal = (s * available - work + absorption * total) / den;
            exchange = (emission * available + work - absorption * E0) / den;
            const double error = next_thermal - thermal;
            // Cancellation between scattering work and absorbed energy can
            // leave a residual even at the closest representable thermal state.
            const bool bracket_resolved = hi - lo <= 4.0 * std::numeric_limits<double>::epsilon() * thermal;
            if (next_thermal >= 0.0 && E >= 0.0 && (std::abs(error) <= tol * thermal || bracket_resolved)) {
                bq = (s * bq0 + p * equilibrium_ratio * next_thermal * b2 +
                      E * ((r - p) * b2 + r * bDb)) / parallel;
                break;
            }
            if (inner >= 90 || !std::isfinite(error)) {
                throw std::runtime_error("Quokka source energy iteration failed");
            }
            if (error > 0.0) {
                lo = thermal;
            } else {
                hi = thermal;
            }
            // A frozen-opacity step is exact at constant opacity. Use the
            // secant slope for temperature-dependent material, keeping the
            // trial thermal energy inside the physical bracket.
            double trial = next_thermal;
            if (inner && error != last_error) {
                trial = thermal - error * (thermal - last_thermal) / (error - last_error);
            }
            last_thermal = thermal;
            last_error = error;
            thermal = trial > lo && trial < hi ? trial : 0.5 * (lo + hi);
        }

        // Solve the three flux equations together with momentum conservation.
        // D = a I + b f f^T gives a diagonal plus rank-one system. Keeping
        // the gas recoil implicit also handles radiation-dominated inertia.
        const double drag = r * boost;
        const double iso = p * equilibrium_ratio * next_thermal + (r - p) * (E - 2.0 * bq) + r * E * D.isotropic;
        const double anis = r * E * D.directed;
        const double den = s + drag + iso;
        source_vector base;
        for (int d = 0; d < 3; ++d) {
            base[d] = (s * beta0[d] + drag * (beta0[d] + q0[d])) / den;
        }
        const double projection = anis * source_dot(f, base) / (den + anis * f2);
        bool converged = std::abs(E - state.radiation) <= tol * std::max(E, state.radiation) &&
            std::abs(next_thermal - state.thermal) <= tol * std::max(next_thermal, state.thermal);
        for (int d = 0; d < 3; ++d) {
            const double correction = f[d] * projection;
            const double q = (s * q0[d] + iso * (beta0[d] + q0[d])) / den + correction;
            converged = converged && std::abs(q - state.flux[d]) <= tol * std::max(E, flux_norm);
            beta[d] = base[d] - correction;
            state.flux[d] = q;
            state.flux_exchange[d] = (iso * beta0[d] - drag * q0[d]) / den + correction;
        }
        state.radiation = E;
        state.thermal = next_thermal;
        state.energy_exchange = exchange;
        if (converged) {
            enforce_source_causality(state, beta);
            return state;
        }
    }
    throw std::runtime_error("Quokka implicit four-force iteration failed to converge");
}
} // namespace octotiger::radiation::detail
