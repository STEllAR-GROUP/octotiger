// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/radiation/source_batch.hpp"
#include "octotiger/radiation/cpu_kernel.hpp"
#include "octotiger/common_kernel/kokkos_simd.hpp"
#include "octotiger/radiation/source_solve.hpp"

#include <stdexcept>

namespace octotiger::radiation {
namespace source {
constexpr int width = host_simd_t::size();
constexpr int cells = INX * INX * INX;

static void solve_simd(double* data, constants pc) {
    constexpr auto alignment = SIMD_NAMESPACE::element_aligned_tag{};
    host_simd_t a[inputs];
    for (int f = 0; f < inputs; ++f) a[f].copy_from(data + f * width, alignment);
    a[heat] /= a[rhoc2];
    trial<host_simd_t> y;
    solve(a, pc, y).copy_to(data, alignment);
    for (int d = 0; d < 3; ++d) y.F[d].copy_to(data + (new_fx + d) * width, alignment);
    y.internal.copy_to(data + new_heat * width, alignment);
    y.limiter.copy_to(data + scale * width, alignment);
}

// Traverse interior cells in storage order without copying any ghosts.
static inline auto indices(int index, integer offset) {
    const int i = RAD_BW + index / (INX * INX);
    const int j = RAD_BW + index / INX % INX;
    const int k = RAD_BW + index % INX;
    return std::make_pair(rindex(i, j, k), hindex(i + offset, j + offset, k + offset));
}
} // namespace source

void source_batch(std::array<integer, 4> fields, integer offset, const std::vector<real>& rho,
    std::vector<real>& sx, std::vector<real>& sy, std::vector<real>& sz,
    std::vector<real>& egas, std::vector<real>& tau, real fgamma,
    std::vector<std::vector<real>>& U, const std::vector<real>& mmw,
    const std::vector<real>& X, const std::vector<real>& Z, real dt, real clightinv,
    bool predictor, bool use_tracer) {
    using namespace source;
    const auto& con = physcon();
    const double c = con.c;
    const bool marshak = opts().problem == MARSHAK;
    const constants pc{4. * M_PI / c, marshak ? c / 4. / M_PI : con.sigma / M_PI, marshak};
    const double to_temp = (grid::get_fgamma() - 1.) * con.mh / con.kb;
    auto& E = U[fields[0]];
    auto& Fx = U[fields[1]];
    auto& Fy = U[fields[2]];
    auto& Fz = U[fields[3]];

    // SIMD needs one register packet at a time. CUDA packs the entire
    // block directly into the transport kernel's reusable pinned slab.
    alignas(64) double packet[inputs * width];
#ifndef NDEBUG
    std::fill_n(packet, inputs * width, std::numeric_limits<double>::signaling_NaN());
#endif
#ifdef OCTOTIGER_HAVE_RADIATION_CUDA
    const bool gpu = opts().rad_kernel == "cuda";
    const auto cuda = gpu ? prepare_cuda() : cuda_packet{};
    const int n = gpu ? cells : width;
    double* data = gpu ? cuda.host : packet;
#else
    if (opts().rad_kernel == "cuda") throw std::runtime_error("M1 CUDA source kernel unavailable");
    constexpr int n = width;
    double* data = packet;
#endif
    for (int start = 0; start < cells; start += n) {
        const int count = std::min(n, cells - start);
        for (int l = 0; l < count; ++l) {
            const auto [r,h] = indices(start + l, offset);
            const double den = rho[h], inv = INVERSE(den), rc2 = den * c * c;
            const double x = sx[h] * inv, y = sy[h] * inv, z = sz[h] * inv;
            const double e = detail::thermal_energy(den, x, y, z, egas[h], tau[h], fgamma, use_tracer);
            auto* a = data + l;
            a[energy*n] = E[r] / rc2;
            a[fx*n] = Fx[r] / (rc2 * c);
            a[fy*n] = Fy[r] / (rc2 * c);
            a[fz*n] = Fz[r] / (rc2 * c);
            a[vx*n] = x / c;
            a[vy*n] = y / c;
            a[vz*n] = z / c;
            a[heat*n] = e;
            a[kp*n] = kappa_p(den, e, mmw[r], X[r], Z[r]) * (dt * c);
            a[kr*n] = kappa_R(den, e, mmw[r], X[r], Z[r]) * (dt * c);
            a[density*n] = den;
            a[rhoc2*n] = rc2;
            a[temp*n] = to_temp * mmw[r];
        }
#ifdef OCTOTIGER_HAVE_RADIATION_CUDA
        if (gpu) solve_cuda(cuda, pc);
        else
#endif
        {
            if constexpr (cells % width != 0) {
                for (int f = 0; f < inputs; ++f)
                    std::fill_n(data + f * n + count, n - count, data[f * n]);
            }
            solve_simd(data, pc);
        }
        for (int l = 0; l < count; ++l) {
            const auto [r,h] = indices(start + l, offset);
            const auto* a = data + l;
            const double den = rho[h], inv = INVERSE(den), rc2 = a[rhoc2*n];
            const double e0 = a[heat*n];
            double energy_out = a[new_energy*n] * rc2;
            double heat_out = a[new_heat*n] * rc2;
            space_vector F;
            if (energy_out > 0. && heat_out > 0.) {
                for (int d = 0; d < 3; ++d) F[d] = a[(new_fx+d)*n] * (rc2 * c);
                detail::warn_limited(a[scale*n], den, energy_out);
            } else {
                space_vector v, F0;
                v[0] = sx[h] * inv;
                v[1] = sy[h] * inv;
                v[2] = sz[h] * inv;
                F0[0] = Fx[r];
                F0[1] = Fy[r];
                F0[2] = Fz[r];
                heat_out = e0;
                const auto retry = detail::implicit_radiation_step(E[r], heat_out, F0, v,
                    den, mmw[r], X[r], Z[r], dt);
                energy_out = retry.first;
                F = retry.second;
            }
            detail::write_source(egas[h], tau[h], sx[h], sy[h], sz[h], E[r], Fx[r], Fy[r], Fz[r],
                den, inv, e0, heat_out, energy_out, F, dt, fgamma, clightinv, predictor);
        }
    }
}
} // namespace octotiger::radiation
