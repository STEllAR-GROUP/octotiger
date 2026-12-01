// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/cweno3.hpp"
#include "octotiger/unitiger/hydro_impl/reconstruct.hpp"
#include "octotiger/unitiger/reconstruction_scheme.hpp"
#include "octotiger/unitiger/riemann_flux.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

namespace unitiger_reconstruction {

template<int D>
struct stage_capture {
    hydro::recon_type<D> gauss;
    const hydro::recon_type<D>* traces = nullptr;
};

namespace detail {

// Positive face traces wait until the next cell in that direction is reached.
// In xyz scan order this requires one yz plane, one z line, and one face.
template<int D, int N>
constexpr std::array<int,D+1> slab_offsets() {
    std::array<int,D+1> offset{};
    int size = 1;
    for (int d = D-1; d >= 0; --d) {
        offset[d] = offset[D];
        offset[D] += size;
        size *= N;
    }
    return offset;
}

template<int D, int N, class Physics, class Flux, class Solve>
timestep_t weno_flux(const hydro::state_type& u, Flux& flux, const hydro::x_type& x,
        double omega, stage_capture<D>* capture, Solve solve) {
    using geo = cell_geometry<D,N>;
    constexpr int points = 1 << (D-1);
    constexpr auto offsets = slab_offsets<D,N>();
    constexpr auto strides = [] {
        std::array<int,D> result;
        for (int d = 0; d < D; ++d) result[d] = geo::H_DN[d];
        return result;
    }();
    const double dx = x[0][geo::H_DNX] - x[0][0];
    const int nf = static_cast<int>(u.size());
    const int face_size = points*nf;
    const auto count = (offsets[D] + 2*D)*face_size;
    std::unique_ptr<double[]> storage(new double[count]);
#ifndef NDEBUG
    std::fill_n(storage.get(), count, std::numeric_limits<double>::signaling_NaN());
#endif
    double* cell_traces = storage.get() + offsets[D]*face_size;

    if (capture) {
        // face order matches geo.get_indexes() for each normal. Store only
        // traces actually submitted to the Riemann solver, without padding.
        constexpr int faces = (N+1) * (D == 3 ? N*N : D == 2 ? N : 1);
        capture->gauss.resize(nf);
        for (auto& field : capture->gauss) {
            field.resize(2*D*points);
            for (auto& trace : field) {
                trace.clear();
                trace.reserve(faces);
            }
        }
        capture->traces = &capture->gauss;
    }

    std::vector<double> left, right, point_flux(nf);
    left.reserve(nf);
    right.reserve(nf);
    timestep_t timestep{};
    const auto store_cell = [&](int axis, int side, int q, int f, double value) {
        cell_traces[((2*axis+side)*points+q)*nf+f] = value;
    };

    for (int i = -1; i <= N; ++i) {
        for (int j = D > 1 ? -1 : 0; j <= (D > 1 ? N : 0); ++j) {
            for (int k = D > 2 ? -1 : 0; k <= (D > 2 ? N : 0); ++k) {
                const int position[] = {i, j, k};
                const auto ghost = [=](int v) { return v < 0 || v == N; };
                if (ghost(i) + ghost(j) + ghost(k) > 1) continue;
                const int ghost_normal = ghost(i) ? 0 : ghost(j) ? 1 : ghost(k) ? 2 : -1;
                int cell = 0;
                for (int d = 0; d < D; ++d) cell += (position[d]+geo::H_BW)*strides[d];
                unitiger_weno::reconstruct_cell<D,Physics>(u, cell, strides, dx, store_cell);

                for (int dim = 0; dim < D; ++dim) {
                    if (ghost_normal >= 0 && dim != ghost_normal) continue;
                    int slot = 0;
                    for (int t = dim+1; t < D; ++t) slot = slot*N + position[t];
                    double* waiting = storage.get() + (offsets[dim]+slot)*face_size;
                    if (position[dim] >= 0) {
                        const double* lower = cell_traces + 2*dim*face_size;
                        for (int q = 0; q < points; ++q) {
                            left.assign(waiting+q*nf, waiting+(q+1)*nf);
                            right.assign(lower+q*nf, lower+(q+1)*nf);
                            std::array<double,D> point, grid_velocity{};
                            for (int d = 0; d < D; ++d)
                                point[d] = x[d][cell] + dx*unitiger_weno::gauss_coordinate<D>(dim,0,q,d);
                            if constexpr (D >= 2) {
                                grid_velocity[0] = -omega*point[1];
                                grid_velocity[1] = omega*point[0];
                            }
                            double am, ap;
                            solve(left, right, dim, point, grid_velocity, point_flux, am, ap);
                            const double speed = std::max(-am, ap);
                            if (speed > timestep.a) {
                                timestep.a = speed;
                                timestep.dim = dim;
                                timestep.x = point[0];
                                if constexpr (D > 1) timestep.y = point[1];
                                if constexpr (D > 2) timestep.z = point[2];
                                timestep.ul = left;
                                timestep.ur = right;
                            }
                            for (int f = 0; f < nf; ++f) {
                                const double weighted = point_flux[f] / points;
                                if (q == 0) flux[dim][f][cell] = weighted;
                                else flux[dim][f][cell] += weighted;
                            }
                            if (capture) {
                                const int trace = 2*(dim*points+q);
                                for (int f = 0; f < nf; ++f) {
                                    capture->gauss[f][trace].push_back(left[f]);
                                    capture->gauss[f][trace+1].push_back(right[f]);
                                }
                            }
                        }
                    }
                    if (position[dim] < N) {
                        std::copy_n(cell_traces + (2*dim+1)*face_size, face_size, waiting);
                    }
                }
            }
        }
    }
    return timestep;
}

} // namespace detail

template<int D, int N, class Physics, class Flux>
timestep_t stage_flux(scheme reconstruction, unitiger_riemann::solver riemann,
        hydro_computer<D,N,Physics>& computer, const hydro::state_type& u, Flux& f,
        hydro::x_type& x, double omega, unitiger_riemann::fallback_counts* counts = nullptr,
        stage_capture<D>* capture = nullptr) {
    if (reconstruction == scheme::legacy) {
        const auto& q = computer.reconstruct(u, x, omega);
        if (capture) capture->traces = &q;
        return unitiger_riemann::flux(riemann, computer, u, q, f, x, omega, counts);
    }
    if (riemann == unitiger_riemann::solver::legacy) {
        auto solve = [](auto&... args) { hydro::legacy_face_flux<N,Physics>(args...); };
        return detail::weno_flux<D,N,Physics>(u, f, x, omega, capture, solve);
    }
    auto solve = [counts](auto&... args) { unitiger_riemann::hllc_point<D,Physics>(args..., counts); };
    return detail::weno_flux<D,N,Physics>(u, f, x, omega, capture, solve);
}

} // namespace unitiger_reconstruction
