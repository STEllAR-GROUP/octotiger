// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/cweno3.hpp"
#include "octotiger/unitiger/hydro_impl/reconstruct.hpp"
#include "octotiger/unitiger/reconstruction_scheme.hpp"
#include "octotiger/unitiger/riemann_flux.hpp"
#include "octotiger/unitiger/riemann_hllc_simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <type_traits>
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

// Each field occupies four consecutive lanes in the trace slabs and flux scratch.
template<class Flux, class Solve>
void integrate_face4(const double* left, const double* right, int nf, int dim, int cell,
        const hydro::x_type& x, double dx, double omega, double* point_flux,
        Flux& flux, timestep_t& timestep, Solve& solve) {
    unitiger_weno::detail::scratch<std::array<double,4>,3> point;
    unitiger_weno::detail::scratch<double,4> face_speed, speed;
    for (int d = 0; d < 3; ++d) {
        for (int q = 0; q < 4; ++q) {
            point[d][q] = x[d][cell] + dx*unitiger_weno::gauss_coordinate<3>(dim,0,q,d);
        }
    }
    for (int q = 0; q < 4; ++q)
        face_speed[q] = dim == 0 ? -omega*point[1][q] : dim == 1 ? omega*point[0][q] : 0.0;
    solve(left, right, nf, dim, point, face_speed, point_flux, speed);
    for (int f = 0; f < nf; ++f) {
        const double* v = point_flux + 4*f;
        flux[dim][f][cell] = 0.25*v[0] + 0.25*v[1] + 0.25*v[2] + 0.25*v[3];
    }
    // Keep the first maximizing Gauss point, as in the pointwise scan.
    const int q = std::max_element(speed.begin(),speed.end()) - speed.begin();
    if (speed[q] > timestep.a) {
        timestep.a = speed[q];
        timestep.dim = dim;
        timestep.x = point[0][q];
        timestep.y = point[1][q];
        timestep.z = point[2][q];
        timestep.ul.clear();
        timestep.ur.clear();
        timestep.ul.reserve(nf);
        timestep.ur.reserve(nf);
        for (int f = 0; f < nf; ++f) {
            timestep.ul.push_back(left[4*f+q]);
            timestep.ur.push_back(right[4*f+q]);
        }
    }
}

template<int D, int N, class Physics, bool face4 = false, class Flux, class Solve>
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
    static_assert(!face4 || points == 4);
    const auto trace_index = [nf](int q, int f) {
        if constexpr (face4) return 4*f+q;
        else return q*nf+f;
    };
    const auto count = (offsets[D] + 2*D + (face4 ? 1 : 0))*face_size;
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

    std::vector<double> left, right, point_flux;
    if constexpr (!face4) {
        left.reserve(nf);
        right.reserve(nf);
        point_flux.resize(nf);
    }
    timestep_t timestep{};
    const auto store_cell = [&](int axis, int side, int q, int f, double value) {
        cell_traces[(2*axis+side)*face_size+trace_index(q,f)] = value;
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
                        if constexpr (face4) {
                            double* batch_flux = cell_traces + 2*D*face_size;
                            integrate_face4(waiting, lower, nf, dim, cell, x, dx, omega,
                                batch_flux, flux, timestep, solve);
                        } else {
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
                            }
                        }
                        if (capture) {
                            for (int q = 0; q < points; ++q) {
                                const int trace = 2*(dim*points+q);
                                for (int f = 0; f < nf; ++f) {
                                    const int idx = trace_index(q,f);
                                    capture->gauss[f][trace].push_back(waiting[idx]);
                                    capture->gauss[f][trace+1].push_back(lower[idx]);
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
    if constexpr (D == 3 && std::is_same_v<Physics, physics<3>>) {
        auto solve = [counts](auto&... args) { unitiger_riemann::hllc_face4(args..., counts); };
        return detail::weno_flux<D,N,Physics,true>(u, f, x, omega, capture, solve);
    } else {
        auto solve = [counts](auto&... args) { unitiger_riemann::hllc_point<D,Physics>(args..., counts); };
        return detail::weno_flux<D,N,Physics>(u, f, x, omega, capture, solve);
    }
}

} // namespace unitiger_reconstruction
