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
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>
#include <vector>

namespace octotiger { namespace radiation {
    namespace detail {
        inline real raw_thermal_energy(real den, real vx, real vy, real vz, real gas)
        {
            real heat = gas - 0.5 * vx * vx * den - 0.5 * vy * vy * den - 0.5 * vz * vz * den;
            if (opts().eos == WD) {
                heat -= ztwd_energy(den);
            }
            return heat;
        }

        inline real thermal_energy(real den, real vx, real vy, real vz,
            real gas, real tracer, real fgamma, bool use_tracer)
        {
            if (use_tracer) {
                return std::pow(tracer, fgamma);
            }
            const real heat = raw_thermal_energy(den, vx, vy, vz, gas);
            return heat < gas * de_switch2 ? std::pow(tracer, fgamma) : heat;
        }

        // Evaluating the residual also updates the trial gas and radiation
        // state. On return the most recent evaluation must be the accepted one.
        template <typename F>
        void solve_energy_exchange(real gas, real radiation, real heat, F const& residual)
        {
            constexpr real tolerance = 1.0e-9;
            auto evaluate = [&](real energy) {
                const real f = residual(energy);
                if (!std::isfinite(f)) {
                    std::fprintf(stderr, "Non-finite implicit radiation residual at E=%e\n", energy);
                    std::abort();
                }
                return f;
            };

            // At equilibrium zero exchange is already the solution, even
            // when the opacity makes the endpoint residuals arbitrarily large.
            const real initial = evaluate(radiation);
            if (std::abs(initial) <= tolerance * std::min(heat, radiation)) {
                return;
            }

            // Bracket final E directly. In cold absorbing cells E can be many
            // orders of magnitude smaller than both E0 and the kinetic energy.
            real lo = initial > 0 ? 0 : radiation;
            real hi = initial > 0 ? radiation : radiation + gas;
            real flo = initial > 0 ? evaluate(lo) : initial;
            real fhi = initial > 0 ? initial : evaluate(hi);
            // A trial absorbing the entire beam can require more kinetic
            // energy than is available in very dilute gas. The recoil makes
            // the residual nonmonotone there. Move toward the incident
            // state until we bracket the small, continuous exchange.
            while (flo > 0 && initial > 0) {
                const real next = lo + 0.5 * (hi - lo);
                if (next == lo || next == hi) {
                    break;
                }
                lo = next;
                flo = evaluate(lo);
            }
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
                if (std::abs(f) <= tolerance * std::min(heat, mid)) {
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

        inline void warn_limited(real flux_scale, real rho, real E) {
            if (flux_scale < 1.0) {
                static std::atomic<unsigned long long> limited{0};
                const auto n = limited.fetch_add(1, std::memory_order_relaxed) + 1;
                if ((n & (n - 1)) == 0) {
                    std::fprintf(stderr, "M1 source limited %llu times locally, latest flux scale=%e rho=%e E=%e\n",
                        n, flux_scale, rho, E);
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
            real flux_scale;
            auto const residual = [&](real energy) {
                E = energy;
                const real de = E - E0;
                real work = 0.0;
                real udotF = 0.0;
                const real drag = (4.0 / 3.0) * kr * E;
                const real deninv = 1.0 / (1.0 + kr + drag);
                real flux2 = 0.0;
                for (int d = 0; d < NDIM; d++) {
                    F[d] = (F0[d] + drag * (u0[d] + F0[d])) * deninv;
                    flux2 += F[d] * F[d];
                }
                // Unequal means can absorb energy faster than flux. Enforce
                // |F| <= c E in the solve so the gas receives the momentum
                // and the same recoil work enters the energy residual.
                flux_scale = 1.0;
                real recoil = 0.0;
                if (flux2 > E * E) {
                    constexpr real margin = 1.0 - 8.0 * std::numeric_limits<real>::epsilon();
                    flux_scale = margin * E / std::sqrt(flux2);
                    // TODO: Review whether the limiter impulse should be elastic.
                    // Radiation supplies its kinetic work here. See the open
                    // physics review in test_problems/dwd_m1/README.md.
                    for (int d = 0; d < NDIM; ++d) {
                        const real before = u0[d] + (F0[d] - F[d]);
                        const real kick = (1.0 - flux_scale) * F[d];
                        recoil += kick * (before + 0.5 * kick);
                        F[d] *= flux_scale;
                    }
                }
                for (int d = 0; d < NDIM; d++) {
                    const real du = F0[d] - F[d];
                    const real u = u0[d] + du;
                    work += du * (u0[d] + 0.5 * du);
                    udotF += F[d] * u;
                }
                // Difference kinetic energies before adding the small thermal term.
                ei = e0 - (de + work);
                const real b = B(std::max(ei, real(0.0)));
                return (de + recoil) + (kp * (E - b) + (kr - 2.0 * kp) * udotF);
            };

            solve_energy_exchange(eg_t0, E0, e0, residual);
            warn_limited(flux_scale, rho, E * rhoc2);
            e0 = ei * rhoc2;
            // Return the accepted moments. Reconstructing them from rates
            // would lose the same small positive remainder on writeback.
            return std::make_pair(E * rhoc2, F * (rhoc2 * c));
        }    // implicit_radiation_step

        inline void write_source(real& egas, real& tau, real& sx, real& sy, real& sz,
            real& energy, real& fx, real& fy, real& fz, real den, real deninv, real e0,
            real heat, real E, const space_vector& F, real dt, real fgamma, real clightinv,
            bool predictor)
        {
            if (!(E > 0 && heat > 0 && std::isfinite(E) && std::isfinite(heat)))
            {
                std::fprintf(stderr, "Invalid implicit radiation state rho=%e e=%e -> %e "
                    "E=%e -> %e v=(%e,%e,%e) dt=%e\n", den, e0, heat, energy, E, sx * deninv, sy * deninv, sz * deninv, dt);
                std::abort();
            }
            // PD-ARS needs the full predictor moments for transport, but
            // only the mean of old and predicted gas for the second solve.
            // Form that mean in place, without saving another gas state.
            const real weight = predictor ? 0.5 : 1.0;
            const real mx = weight * (fx - F[0]) * clightinv * clightinv;
            const real my = weight * (fy - F[1]) * clightinv * clightinv;
            const real mz = weight * (fz - F[2]) * clightinv * clightinv;
            egas -= weight * (E - energy);
            energy = E;
            fx = F[0];
            fy = F[1];
            fz = F[2];
            sx += mx;
            sy += my;
            sz += mz;
            if (predictor) {
                heat = 0.5 * (e0 + heat);
                if (opts().problem != MARSHAK) {
                    // Mean kinetic energy minus kinetic energy of mean momentum.
                    heat += 0.5 * deninv * (mx * mx + my * my + mz * mz);
                }
            }
            tau = std::pow(heat, INVERSE(fgamma));
            // Frozen in case of Marshak
            if (opts().problem == MARSHAK)
            {
                egas = heat;
                sx = 0.0;
                sy = 0.0;
                sz = 0.0;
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
        real const clightinv, bool predictor = false, bool use_tracer = false)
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

                    const real e0 = detail::thermal_energy(
                        den, vx, vy, vz, egas[iiih], tau[iiih], fgamma, use_tracer);
                    real E0 = U[er_i][iiir];
                    space_vector F0;
                    space_vector u0;
                    F0[0] = U[fx_i][iiir];
                    F0[1] = U[fy_i][iiir];
                    F0[2] = U[fz_i][iiir];
                    u0[0] = vx;
                    u0[1] = vy;
                    u0[2] = vz;
                    real heat = e0;
                    auto const [E, F] = detail::implicit_radiation_step(
                        E0, heat, F0, u0, den, mmw[iiir], X_spc[iiir], Z_spc[iiir], dt);
                    detail::write_source(egas[iiih], tau[iiih], sx[iiih], sy[iiih], sz[iiih],
                        U[er_i][iiir], U[fx_i][iiir], U[fy_i][iiir], U[fz_i][iiir],
                        den, deninv, e0, heat, E, F, dt, fgamma, clightinv, predictor);
                }
            }
        }
    }    // radiation_cpu_kernel
}}       // namespace octotiger::radiation

#endif    // RADIATION_CPU_KERNEL_HPP_
