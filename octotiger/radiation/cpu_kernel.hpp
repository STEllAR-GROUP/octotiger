//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#if !defined(RADIATION_CPU_KERNEL_HPP_)
#define RADIATION_CPU_KERNEL_HPP_

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "octotiger/defs.hpp"
#include "octotiger/options.hpp"
#include "octotiger/physcon.hpp"
#include "octotiger/radiation/implicit.hpp"
#include "octotiger/radiation/opacities.hpp"
#include "octotiger/real.hpp"
#include "octotiger/roe.hpp"
#include "octotiger/safe_math.hpp"
#include "octotiger/space_vector.hpp"
#include "octotiger/stellar_eos/helmholtz_composition.hpp"
#include "octotiger/stellar_eos/helmholtz_eos.hpp"

namespace octotiger { namespace radiation {
    namespace detail {
        template <typename F>
        void abort_if_solver_not_converged(real const eg_t0, real E0,
            F const test, real const E, real const eg_t)
        {
            // Bisection root finding method
            // Indices of max, mid, and min
            real de_max = eg_t0;
            real de_mid = 0.0;
            real de_min = -E0;
            // Values of max, mid, and min
            real f_min = test(de_min);
            real f_mid = test(de_mid);
            // Max iterations
            constexpr std::size_t MAX_ITERATIONS = 50;
            // Errors
            real const error_tolerance = 1.0e-9;

            for (std::size_t i = 0; i < MAX_ITERATIONS; ++i)
            {
                // Root solver has converged if error is smaller that error tolerance
                real const error =
                    std::max(std::abs(f_mid), std::abs(f_min)) / (E + eg_t);
                if (error < error_tolerance)
                {
                    return;
                }

                // If signs don't match, continue search in the lower half
                if ((f_min < 0.0) != (f_mid < 0.0))
                {
                    de_max = de_mid;
                    de_mid = 0.5 * (de_min + de_max);
                    f_mid = test(de_mid);
                }
                // Continue search in the upper half
                else
                {
                    de_min = de_mid;
                    de_mid = 0.5 * (de_min + de_max);
                    f_min = f_mid;
                    f_mid = test(de_mid);
                }
            }
            // Error is not smaller that error tolerance after performed iterations. Abort.
            printf("Implicit radiation solver failed to converge\n");
            abort();
        }    // abort_if_solver_not_converged

        inline bool prescribed_radiation_problem()
        {
            auto const problem = opts().problem;
            return problem == MARSHAK || problem == RADIATION_TEST ||
                problem == RADIATION_DIFFUSION || problem == RADIATION_COUPLING;
        }

        inline std::pair<real, real> helmholtz_opacities(helm_eos &eos, real rho, real energy,
            real abar, real zbar, real X, real Z)
        {
            if (prescribed_radiation_problem()) {
                return {kappa_p(rho, energy, abar, X, Z), kappa_R(rho, energy, abar, X, Z)};
            }
            real const temperature = eos.T_from_energy(rho, energy, abar, zbar);
            real const densityCGS = rho * opts().code_to_g / std::pow(opts().code_to_cm, 3);
            return {eos.kappa_p(densityCGS, temperature, X, Z),
                eos.kappa_R(densityCGS, temperature, X, Z)};
        }

        inline real helmholtz_emission(helm_eos &eos, real rho, real energy, real abar, real zbar)
        {
            if (opts().problem == MARSHAK) {
                return B_p(rho, energy, abar);
            }
            return eos.B_p(rho, eos.T_from_energy(rho, energy, abar, zbar));
        }

        std::pair<real, space_vector> implicit_radiation_step(real E0, real& e0,
            space_vector F0, space_vector u0, real rho, real mmw, real X,
            real Z, real dt)
        {
            real const c = physcon().c;
            real kp = kappa_p(rho, e0, mmw, X, Z);
            real kr = kappa_R(rho, e0, mmw, X, Z);
            real const rhoc2 = rho * c * c;

            E0 /= rhoc2;
            F0 = F0 / (rhoc2 * c);
            e0 /= rhoc2;
            u0 = u0 / c;
            kp *= dt * c;
            kr *= dt * c;

            auto const B = [rho, mmw, c, rhoc2](real e) {
                return (4.0 * M_PI / c) * B_p(rho, e * rhoc2, mmw) / rhoc2;
            };

            real E = E0;
            auto eg_t =
                e0 + 0.5 * (u0[0] * u0[0] + u0[1] * u0[1] + u0[2] * u0[2]);
            space_vector F = F0;
            space_vector u = u0;
            real ei;
            real const eg_t0 = eg_t;

            real u2_0 = 0.0;
            real F2_0 = 0.0;
            for (int d = 0; d < NDIM; d++)
            {
                u2_0 += u[d] * u[d];
                F2_0 += F[d] * F[d];
            }
            // printf( "%e %e\n", (double) u2_0, (double) (F2_0/E/E));
            auto const test = [&](real de) {
                E = E0 + de;
                real u2 = 0.0;
                real udotF = 0.0;
                for (int d = 0; d < NDIM; d++)
                {
                    real const num =
                        F0[d] + (4.0 / 3.0) * kr * E * (u0[d] + F0[d]);
                    real const den = 1.0 + kr * (1.0 + (4.0 / 3.0) * E);
                    real const deninv = 1.0 / den;
                    F[d] = num * deninv;
                    u[d] = u0[d] + F0[d] - F[d];
                    u2 += u[d] * u[d];
                    udotF += F[d] * u[d];
                }
                ei = std::max(eg_t0 - E + E0 - 0.5 * u2, real(0.0));
                real const b = B(ei);
                real f = E - E0;
                f += (kp * (E - b) + (kr - 2.0 * kp) * udotF);
                eg_t = eg_t0 + E0 - E;
                return f;
            };

            abort_if_solver_not_converged(eg_t0, E0, test, E, eg_t);

            ei = eg_t - 0.5 * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
            e0 = ei * rhoc2;
            real const dtinv = 1.0 / dt;

            return std::make_pair(
                real((E - E0) * dtinv * rhoc2), ((F - F0) * dtinv * rhoc2 * c));
        }    // implicit_radiation_step

        // Returns energy transferred to radiation, in code units. The final radiation
        // energy and flux are retained directly, even when absorption removes almost all of either.
        inline real implicit_helmholtz_step(helm_eos &eos, real &radiation, real &gas,
            space_vector &flux, space_vector const &velocity, real rho, real abar, real zbar,
            real X, real Z, real dt)
        {
            real const c = physcon().c;
            real const rhoC2 = rho * c * c;
            auto const opacity = helmholtz_opacities(eos, rho, gas, abar, zbar, X, Z);
            real const kp = opacity.first * (c * dt);
            real const kr = opacity.second * (c * dt);
            real const drag = kr / (1.0 + kr);
            real const gas0 = gas;
            space_vector const flux0 = flux;
            struct Trial {
                real energy;    // New radiation energy density.
                real transfer;  // Energy density transferred from gas to radiation.
            };
            // Bisect both coordinates to retain precision near complete absorption and near equilibrium.
            auto const residual = [&](Trial point) {
                real kineticChange = 0.0, work = 0.0;
                real const streaming = (4.0 / 3.0) * drag * point.energy;
                for (int d = 0; d < NDIM; ++d) {
                    flux[d] = (flux0[d] / (1.0 + kr) +
                        streaming * (velocity[d] + flux0[d] / rhoC2)) / (1.0 + streaming / rhoC2);
                    real const dv = (flux0[d] - flux[d]) / rhoC2;
                    kineticChange += 0.5 * rho * dv * (2.0 * velocity[d] + dv);
                    work += (velocity[d] + dv) * flux[d] / (c * c);
                }
                gas = gas0 - point.transfer - kineticChange;
                if (gas < 0.0) {
                    return -gas;
                }
                real const blackbody = (4.0 * M_PI / c) * helmholtz_emission(eos, rho, gas, abar, zbar);
                real const imbalance = point.transfer / (1.0 + kp) +
                    (kp / (1.0 + kp)) * (point.energy - blackbody - 2.0 * work) +
                    (kr / (1.0 + kp)) * work;
                if (!std::isfinite(imbalance)) {
                    throw std::runtime_error("Nonfinite Helmholtz radiation source residual");
                }
                // At the EOS temperature floor the blackbody can demand more energy
                // than the gas contains. Constrain emission to exhaust the available gas.
                return std::max(imbalance, -gas);
            };
            Trial const initial{radiation, 0.0};
            real const initialResidual = residual(initial);
            if (initialResidual == 0.0) {
                return 0.0;
            }
            Trial lower = initial, upper = initial;
            bool lowerOutsideTable = false;
            if (initialResidual > 0.0) {
                lower = {0.0, -radiation};
                try {
                    if (residual(lower) >= 0.0) {
                        throw std::runtime_error("Helmholtz absorption leaves no positive radiation energy");
                    }
                } catch (std::out_of_range const &) {
                    // Fully absorbing the radiation may exceed Tmax even if the solution is in the table.
                    lowerOutsideTable = true;
                }
            } else {
                real available = gas0;
                for (int d = 0; d < NDIM; ++d) {
                    available += 0.5 * rho * velocity[d] * velocity[d];
                }
                upper = {radiation + available, available};
                real const upperResidual = residual(upper);
                if (upperResidual == 0.0) {
                    radiation = upper.energy;
                    return upper.transfer;
                }
                if (!(upperResidual > 0.0)) {
                    throw std::runtime_error("Failed to bracket Helmholtz radiation emission");
                }
            }
            for (;;) {
                Trial const middle{lower.energy + 0.5 * (upper.energy - lower.energy),
                    lower.transfer + 0.5 * (upper.transfer - lower.transfer)};
                bool const adjacent = (middle.energy == lower.energy && middle.transfer == lower.transfer) ||
                    (middle.energy == upper.energy && middle.transfer == upper.transfer);
                real value;
                try {
                    value = residual(middle);
                } catch (std::out_of_range const &) {
                    if (adjacent) {
                        throw;
                    }
                    lower = middle;
                    lowerOutsideTable = true;
                    continue;
                }
                real const tolerance = 1.0e-10 * std::min(middle.energy,
                    std::max(gas0, std::abs(middle.transfer)));
                if (value == 0.0 || (gas >= 0.0 && std::abs(value) <= tolerance)) {
                    radiation = middle.energy;
                    return middle.transfer;
                }
                if (adjacent) {
                    if (lowerOutsideTable && value > 0.0) {
                        throw std::out_of_range("Helmholtz radiation exchange exceeds the upper EOS table boundary");
                    }
                    Trial const accepted = gas < 0.0 ? lower : middle;
                    residual(accepted);
                    radiation = accepted.energy;
                    return accepted.transfer;
                }
                if (value < 0.0) {
                    lower = middle;
                    lowerOutsideTable = false;
                } else {
                    upper = middle;
                }
            }
        }
    }        // namespace detail

    template <integer er_i, integer fx_i, integer fy_i, integer fz_i>
    void radiation_cpu_kernel(integer const d,
        std::vector<real> const& rho,
        std::vector<real>& sx,
        std::vector<real>& sy,
        std::vector<real>& sz,
        std::vector<real>& egas,
        std::vector<real>& tau,
        real const fgamma,
        std::vector<std::vector<real>>& U,
        std::vector<real> const& mmw,
        std::vector<real> const& X_spc,
        std::vector<real> const& Z_spc,
        real dt,
        real const clightinv, std::vector<real> const *zbar = nullptr)
    {
        helm_eos *const eos = zbar ? &get_helmholtz_eos() : nullptr;
        for (integer i = RAD_BW; i != RAD_NX - RAD_BW; ++i)
        {
            for (integer j = RAD_BW; j != RAD_NX - RAD_BW; ++j)
            {
                for (integer k = RAD_BW; k != RAD_NX - RAD_BW; ++k)
                {
                    integer const iiih = hindex(i + d, j + d, k + d);
                    integer const iiir = rindex(i, j, k);
                    real const den = rho[iiih];
                    real const deninv = INVERSE(den);
                    real vx = sx[iiih] * deninv;
                    real vy = sy[iiih] * deninv;
                    real vz = sz[iiih] * deninv;

                    // Compute e0 from dual energy formalism
                    real e0;
                    if (eos) {
                        real const kinetic = 0.5 * den * (vx * vx + vy * vy + vz * vz);
                        e0 = helmholtz_internal_energy(egas[iiih], kinetic, tau[iiih], fgamma, de_switch2);
                    } else {
                        e0 = egas[iiih] - 0.5 * vx * vx * den - 0.5 * vy * vy * den - 0.5 * vz * vz * den;
                        if (opts().eos == WD) {
                            e0 -= ztwd_energy(den);
                        }
                        if (e0 < egas[iiih] * de_switch2) {
                            e0 = std::pow(tau[iiih], fgamma);
                        }
                    }
                    real E0 = U[er_i][iiir];
                    space_vector F0;
                    space_vector u0;
                    F0[0] = U[fx_i][iiir];
                    F0[1] = U[fy_i][iiir];
                    F0[2] = U[fz_i][iiir];
                    u0[0] = vx;
                    u0[1] = vy;
                    u0[2] = vz;
                    real E1 = E0;
                    space_vector F1 = F0;
                    space_vector u1 = u0;
                    real e1 = e0;

                    if (eos) {
                        auto const transfer = detail::implicit_helmholtz_step(*eos, E1, e1, F1,
                            u1, den, mmw[iiir], (*zbar)[iiir], X_spc[iiir], Z_spc[iiir], dt);
                        U[er_i][iiir] = E1;
                        U[fx_i][iiir] = F1[0];
                        U[fy_i][iiir] = F1[1];
                        U[fz_i][iiir] = F1[2];
                        egas[iiih] -= transfer;
                        sx[iiih] += (F0[0] - F1[0]) * clightinv * clightinv;
                        sy[iiih] += (F0[1] - F1[1]) * clightinv * clightinv;
                        sz[iiih] += (F0[2] - F1[2]) * clightinv * clightinv;
                    } else {
                        auto const ddt = detail::implicit_radiation_step(E1, e1, F1,
                            u1, den, mmw[iiir], X_spc[iiir], Z_spc[iiir], dt);
                        real const dE_dt = ddt.first;
                        real const dFx_dt = ddt.second[0];
                        real const dFy_dt = ddt.second[1];
                        real const dFz_dt = ddt.second[2];

                        // Accumulate derivatives
                        U[er_i][iiir] += dE_dt * dt;
                        U[fx_i][iiir] += dFx_dt * dt;
                        U[fy_i][iiir] += dFy_dt * dt;
                        U[fz_i][iiir] += dFz_dt * dt;

                        egas[iiih] -= dE_dt * dt;
                        sx[iiih] -= dFx_dt * dt * clightinv * clightinv;
                        sy[iiih] -= dFy_dt * dt * clightinv * clightinv;
                        sz[iiih] -= dFz_dt * dt * clightinv * clightinv;
                    }

                    // Find tau with dual energy formalism
                    real e = egas[iiih]                         //
                        - 0.5 * sx[iiih] * sx[iiih] * deninv    //
                        - 0.5 * sy[iiih] * sy[iiih] * deninv    //
                        - 0.5 * sz[iiih] * sz[iiih] * deninv;
                    if (opts().eos == WD)
                    {
                        e -= ztwd_energy(den);
                    }
                    if (e < de_switch1 * egas[iiih])
                    {
                        e = e1;
                    }
                    e = std::max(e, 0.0);
                    tau[iiih] = std::pow(e, INVERSE(fgamma));
                    if (U[er_i][iiir] <= 0.0)
                    {
                        printf("2231242!!! %e %e %e \n", E0, U[er_i][iiir],
                            U[er_i][iiir] - E0);
                        abort();
                    }
                    // Frozen in case of Marshak
                    if (opts().problem == MARSHAK)
                    {
                        egas[iiih] = e;
                        sx[iiih] = 0.0;
                        sy[iiih] = 0.0;
                        sz[iiih] = 0.0;
                    }
                }
            }
        }
    }    // radiation_cpu_kernel
}}       // namespace octotiger::radiation

#endif    // RADIATION_CPU_KERNEL_HPP_
