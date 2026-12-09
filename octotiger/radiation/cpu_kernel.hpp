//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#if !defined(RADIATION_CPU_KERNEL_HPP_)
#define RADIATION_CPU_KERNEL_HPP_

#include "octotiger/defs.hpp"
#include "octotiger/options.hpp"
#include "octotiger/physcon.hpp"
#include "octotiger/radiation/grey_source.hpp"
#include "octotiger/radiation/opacities.hpp"
#include "octotiger/real.hpp"
#include "octotiger/roe.hpp"
#include "octotiger/safe_math.hpp"

#include <array>
#include <cmath>
#include <vector>

namespace octotiger { namespace radiation {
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
        if (dt == 0.0) return;
        real const c = physcon().c;
        real const transport_c = INVERSE(clightinv);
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
                    const real cold = opts().eos == WD ? ztwd_energy(den) : 0.0;
                    e0 -= cold;
                    const bool use_tracer = e0 < gas0 * de_switch2;
                    if (use_tracer)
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
                    // Use conserved source sums in normalized units. Solve directly for
                    // the final moments so that stiff damping retains a small residual flux.
                    const real gas_scale = den * c * c;
                    const real rad_scale = den * c * transport_c;
                    const real flux_scale = c * rad_scale;
                    const detail::source_vector q0{U[fx_i][iiir] / flux_scale,
                        U[fy_i][iiir] / flux_scale, U[fz_i][iiir] / flux_scale};
                    const detail::source_vector beta0{vx / c, vy / c, vz / c};
                    // The branch's non-Marshak law has T^4 = e/rho, hence
                    // (4 pi B/c)/rad_scale = eq_ratio * (e/gas_scale).
                    const real eq_ratio = (4.0 * M_PI / transport_c) * dB_p_de(den, e0, mmw[iiir]);
                    const real length = transport_c * dt;
                    const auto opacity = [&](real thermal) {
                        auto depth = grey_opacities(den, thermal * gas_scale, mmw[iiir], X_spc[iiir], Z_spc[iiir]);
                        depth[0] *= length;
                        depth[1] *= length;
                        return depth;
                    };
                    const auto result = detail::grey_source_step(E0 / rad_scale, e0 / gas_scale,
                        q0, beta0, eq_ratio, opacity);
                    U[er_i][iiir] = result.radiation * rad_scale;
                    U[fx_i][iiir] = result.flux[0] * flux_scale;
                    U[fy_i][iiir] = result.flux[1] * flux_scale;
                    U[fz_i][iiir] = result.flux[2] * flux_scale;

                    sx[iiih] -= result.flux_exchange[0] * (den * c);
                    sy[iiih] -= result.flux_exchange[1] * (den * c);
                    sz[iiih] -= result.flux_exchange[2] * (den * c);

                    const real kinetic = 0.5 * deninv * (sx[iiih] * sx[iiih] +
                        sy[iiih] * sy[iiih] + sz[iiih] * sz[iiih]);
                    const real gas_exchange = result.energy_exchange * gas_scale;
                    const real thermal = result.thermal * gas_scale;
                    // Resolve a small residual gas energy after strong emission.
                    // A tracer-selected gas keeps the conservative total's offset.
                    egas[iiih] = !use_tracer && gas_exchange > 0.5 * gas0 ?
                        thermal + kinetic + cold : gas0 - gas_exchange;
                    real e = egas[iiih] - kinetic - cold;
                    if (e <= de_switch1 * egas[iiih]) e = thermal;
                    e = std::max(e, 0.0);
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
