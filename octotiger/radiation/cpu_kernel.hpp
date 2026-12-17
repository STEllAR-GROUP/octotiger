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

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

namespace octotiger { namespace radiation {
    namespace detail {
        // Evaluating the residual also updates the trial gas and radiation
        // state. On return the most recent evaluation must be the accepted one.
        template <typename F>
        void solve_energy_exchange(real gas, real radiation, F const& residual)
        {
            const real tolerance = 1.0e-9 * (gas + radiation);
            auto evaluate = [&](real de) {
                const real f = residual(de);
                if (!std::isfinite(f)) {
                    std::fprintf(stderr, "Non-finite implicit radiation residual at dE=%e\n", de);
                    std::abort();
                }
                return f;
            };

            // At equilibrium zero exchange is already the solution, even
            // when the opacity makes the endpoint residuals arbitrarily large.
            const real initial = evaluate(0);
            if (std::abs(initial) <= tolerance) {
                return;
            }

            real lo = initial > 0 ? -radiation : 0;
            real hi = initial > 0 ? 0 : gas;
            real flo = initial > 0 ? evaluate(lo) : initial;
            real fhi = initial > 0 ? initial : evaluate(hi);
            if (flo == 0 || fhi == 0) {
                return;
            }
            if (flo > 0 || fhi < 0) {
                std::fprintf(stderr, "Unbracketed implicit radiation root, f(%e)=%e, f(%e)=%e\n",
                    lo, flo, hi, fhi);
                std::abort();
            }

            for (;;) {
                const real mid = lo + 0.5 * (hi - lo);
                if (mid == lo || mid == hi) {
                    // In stiff cells the residual can jump over the tolerance
                    // between adjacent floating-point values. Keep the better one.
                    evaluate(-flo < fhi ? lo : hi);
                    return;
                }
                const real f = evaluate(mid);
                if (std::abs(f) <= tolerance) {
                    return;
                }
                if (f < 0) {
                    lo = mid;
                    flo = f;
                } else {
                    hi = mid;
                    fhi = f;
                }
            }
        }

        inline std::pair<real, space_vector> implicit_radiation_step(real E0, real& e0,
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

            const real eg_t0 =
                e0 + 0.5 * (u0[0] * u0[0] + u0[1] * u0[1] + u0[2] * u0[2]);
            real E, ei;
            space_vector F;
            auto const residual = [&](real de) {
                E = E0 + de;
                real u2 = 0.0;
                real udotF = 0.0;
                const real drag = (4.0 / 3.0) * kr * E;
                const real deninv = 1.0 / (1.0 + kr + drag);
                for (int d = 0; d < NDIM; d++)
                {
                    F[d] = (F0[d] + drag * (u0[d] + F0[d])) * deninv;
                    const real u = u0[d] + (F0[d] - F[d]);
                    u2 += u * u;
                    udotF += F[d] * u;
                }
                ei = eg_t0 - de - 0.5 * u2;
                const real b = B(std::max(ei, real(0.0)));
                return de + (kp * (E - b) + (kr - 2.0 * kp) * udotF);
            };

            solve_energy_exchange(eg_t0, E0, residual);
            e0 = ei * rhoc2;
            real const dtinv = 1.0 / dt;

            return std::make_pair(
                real((E - E0) * dtinv * rhoc2), ((F - F0) * dtinv * rhoc2 * c));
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
        real const clightinv)
    {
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
                    real e0 = egas[iiih]         //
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
                            dE_dt * dt);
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
