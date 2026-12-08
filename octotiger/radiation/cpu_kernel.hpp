//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#if !defined(RADIATION_CPU_KERNEL_HPP_)
#define RADIATION_CPU_KERNEL_HPP_

#include "octotiger/defs.hpp"
#include "octotiger/options.hpp"
#include "octotiger/physcon.hpp"
#include "octotiger/radiation/implicit.hpp"
#include "octotiger/radiation/opacities.hpp"
#include "octotiger/real.hpp"
#include "octotiger/roe.hpp"
#include "octotiger/safe_math.hpp"
#include "octotiger/space_vector.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

namespace octotiger { namespace radiation {
    namespace detail {
        template <typename F>
        real solve_energy_change(real const eg_t0, real E0, F const& test)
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
                    std::max(std::abs(f_mid), std::abs(f_min)) / (E0 + eg_t0);
                if (f_mid == 0.0 || error < error_tolerance)
                {
                    return de_mid;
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
        }

        std::pair<real, space_vector> implicit_radiation_step(real E0, real& e0,
            space_vector F0, space_vector u0, real rho, real mmw, real X,
            real Z, real dt, real transport_c)
        {
            real const c = physcon().c;
            real kp = kappa_p(rho, e0, mmw, X, Z);
            real kr = kappa_R(rho, e0, mmw, X, Z);
            real const rhoc2 = rho * c * c;

            // In these units the conserved source sums are E_g + E and u + F:
            // physical gas energy is scaled by rho*c^2, radiation by rho*c*c_hat.
            real const rad_energy_scale = rho * c * transport_c;
            E0 /= rad_energy_scale;
            F0 = F0 / (rad_energy_scale * c);
            e0 /= rhoc2;
            u0 = u0 / c;
            kp *= dt * transport_c;
            kr *= dt * transport_c;

            auto const B = [rho, mmw, c, rhoc2, rad_energy_scale](real e) {
                return (4.0 * M_PI / c) * B_p(rho, e * rhoc2, mmw) / rad_energy_scale;
            };

            real const eg_t0 =
                e0 + 0.5 * (u0[0] * u0[0] + u0[1] * u0[1] + u0[2] * u0[2]);
            space_vector dF;
            real ei;
            auto const test = [&](real de) {
                real const E = E0 + de;
                real const enthalpy = (4.0 / 3.0) * E;
                real const drag = kr / (1.0 + kr * (1.0 + enthalpy));
                real udotF = 0.0;
                ei = e0 - de;
                for (int d = 0; d < NDIM; d++)
                {
                    dF[d] = drag * (enthalpy * u0[d] - F0[d]);
                    real const u = u0[d] - dF[d];
                    udotF += (F0[d] + dF[d]) * u;
                    ei += dF[d] * (u0[d] - 0.5 * dF[d]);
                }
                return de + kp * (E - B(std::max(ei, real(0.0)))) +
                    (kr - 2.0 * kp) * udotF;
            };

            real const de = solve_energy_change(eg_t0, E0, test);
            e0 = ei * rhoc2;
            real const energy_rate_scale = rad_energy_scale / dt;

            return std::make_pair(de * energy_rate_scale, dF * (energy_rate_scale * c));
        }    // implicit_radiation_step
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
        real const clightinv, bool predictor = false)
    {
        real const c = physcon().c;
        real const transport_c = INVERSE(clightinv);
        real const gas_energy_weight = c * clightinv;
        real const gas_momentum_weight = clightinv / c;
        bool const stationary_material = opts().problem == MARSHAK;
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
                    real const mx0 = sx[iiih], my0 = sy[iiih], mz0 = sz[iiih];
                    real const vx = mx0 * deninv, vy = my0 * deninv, vz = mz0 * deninv;

                    // Compute e0 from dual energy formalism
                    real const gas0 = egas[iiih];
                    real e0 = gas0         //
                        - 0.5 * vx * vx * den    //
                        - 0.5 * vy * vy * den    //
                        - 0.5 * vz * vz * den;
                    if (opts().eos == WD)
                    {
                        e0 -= ztwd_energy(den);
                    }
                    if (e0 < egas[iiih] * de_switch2)
                    {
                        e0 = std::pow(tau[iiih], fgamma);
                    }
                    real E0 = U[er_i][iiir];
                    if (stationary_material)
                    {
                        // At v = 0 the Marshak backward-Euler equations are linear:
                        // E_eq = e, and each flux component damps independently.
                        real const optical_step = MARSHAK_OPAC * dt;
                        real const relaxation = optical_step / (1.0 + (c + transport_c) * optical_step);
                        real const exchange = relaxation * (E0 - e0);
                        U[er_i][iiir] = E0 - transport_c * exchange;
                        real const damping = 1.0 / (1.0 + transport_c * optical_step);
                        U[fx_i][iiir] *= damping;
                        U[fy_i][iiir] *= damping;
                        U[fz_i][iiir] *= damping;
                        sx[iiih] = sy[iiih] = sz[iiih] = 0.0;
                        egas[iiih] = e0 + (predictor ? 0.5 : 1.0) * c * exchange;
                        tau[iiih] = std::pow(std::max(egas[iiih], 0.0), INVERSE(fgamma));
                        continue;
                    }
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

                    auto const ddt = detail::implicit_radiation_step(E1, e1, F1,
                        u1, den, mmw[iiir], X_spc[iiir], Z_spc[iiir], dt, transport_c);
                    real const dE_dt = ddt.first;
                    real const dFx_dt = ddt.second[0];
                    real const dFy_dt = ddt.second[1];
                    real const dFz_dt = ddt.second[2];

                    // Accumulate derivatives
                    U[er_i][iiir] += dE_dt * dt;
                    U[fx_i][iiir] += dFx_dt * dt;
                    U[fy_i][iiir] += dFy_dt * dt;
                    U[fz_i][iiir] += dFz_dt * dt;

                    egas[iiih] -= dE_dt * dt * gas_energy_weight;
                    sx[iiih] -= dFx_dt * dt * gas_momentum_weight;
                    sy[iiih] -= dFy_dt * dt * gas_momentum_weight;
                    sz[iiih] -= dFz_dt * dt * gas_momentum_weight;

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
                    if (U[er_i][iiir] <= 0.0)
                    {
                        printf("2231242!!! %e %e %e \n", E0, U[er_i][iiir],
                            dE_dt * dt);
                        abort();
                    }
                    if (predictor)
                    {
                        // Transport reads only radiation. Keep the corrector's mean gas
                        // state in place while radiation retains its full predictor.
                        egas[iiih] = 0.5 * (gas0 + egas[iiih]);
                        real const dvx = (sx[iiih] - mx0) * deninv;
                        real const dvy = (sy[iiih] - my0) * deninv;
                        real const dvz = (sz[iiih] - mz0) * deninv;
                        sx[iiih] = 0.5 * (mx0 + sx[iiih]);
                        sy[iiih] = 0.5 * (my0 + sy[iiih]);
                        sz[iiih] = 0.5 * (mz0 + sz[iiih]);
                        // Internal energy of the conservative mean includes velocity variance.
                        e = 0.5 * (e0 + e) + 0.125 * den * (dvx * dvx + dvy * dvy + dvz * dvz);
                    }
                    tau[iiih] = std::pow(std::max(e, 0.0), INVERSE(fgamma));
                }
            }
        }
    }    // radiation_cpu_kernel
}}       // namespace octotiger::radiation

#endif    // RADIATION_CPU_KERNEL_HPP_
