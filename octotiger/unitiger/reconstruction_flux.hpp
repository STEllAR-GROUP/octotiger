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

template<int D, int N, int points>
void prepare_capture(stage_capture<D>& capture, int nf) {
    // face order matches geo.get_indexes() for each normal. Store only
    // traces actually submitted to the Riemann solver, without padding.
    constexpr int faces = (N+1) * (D == 3 ? N*N : D == 2 ? N : 1);
    capture.gauss.resize(nf);
    for (auto& field : capture.gauss) {
        field.resize(2*D*points);
        for (auto& trace : field) {
            trace.clear();
            trace.reserve(faces);
        }
    }
    capture.traces = &capture.gauss;
}

// All pointwise solvers see the same rotating frame and reduce CFL bounds
// at the position where their left and right states were sampled.
template<int D, class Solve, class Output>
void solve_point(const std::vector<double>& left, const std::vector<double>& right,
        int dim, std::array<double,D>& point, double omega, Output& output,
        Solve& solve, timestep_t& timestep) {
    std::array<double,D> grid_velocity{};
    if constexpr (D >= 2) {
        grid_velocity[0] = -omega*point[1];
        grid_velocity[1] = omega*point[0];
    }
    double am, ap;
    solve(left, right, dim, point, grid_velocity, output, am, ap);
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
}

// Give the scalar Riemann solver direct access to the field entries of
// one face. A one-point quadrature needs no intermediate flux vector.
template<class Flux>
struct face_output {
    Flux& flux;
    int dim, cell;
    std::size_t fields;
    std::size_t size() const { return fields; }
    double& operator[](std::size_t field) const { return flux[dim][field][cell]; }
};

// Componentwise limiting can overshoot the kinetic
// energy or break sum(rho_s) = rho. Recover an inadmissible face from its
// own mean, which may itself rely on the dual-energy entropy tracer.
template<int D, class Physics>
void protect_linear_trace(std::vector<double>& trace, const hydro::state_type& u, int cell) {
    const double rho = trace[Physics::rho_i], energy = trace[Physics::egas_i];
    const double inv_rho = 1.0/rho;
    double kinetic = 0.0;
    for (int d = 0; d < D; ++d) {
        const double m = trace[Physics::sx_i+d];
        kinetic += (0.5*m)*(m*inv_rho);
    }
    const double internal = energy-kinetic;
    if (!(rho > 0.0 && std::isfinite(internal) && internal > 0.0 &&
          (internal > Physics::de_switch_1*energy || trace[Physics::tau_i] > 0.0))) {
        for (std::size_t f = 0; f < trace.size(); ++f) trace[f] = u[f][cell];
    }
    double species_mass = 0.0;
    for (std::size_t f = Physics::spc_i; f < trace.size(); ++f) species_mass += trace[f];
    if (species_mass > 0.0 && species_mass != trace[Physics::rho_i]) {
        const double scale = trace[Physics::rho_i]/species_mass;
        for (std::size_t f = Physics::spc_i; f < trace.size(); ++f) trace[f] *= scale;
    }
}

// Limit momentum and energy differences in the center cell's rest frame.
// There a pure contact is a density jump with zero momentum and energy jumps.
// Transforming the limited differences back keeps that contact in pressure
// and velocity equilibrium even when its advected density has steep slopes.
template<int D, class Physics>
void linear_trace(std::vector<double>& trace, const hydro::state_type& u, int cell,
        int stride, double offset) {
    static_assert(Physics::rho_i == 0 && Physics::egas_i == 1);
    const auto increment = [offset](double backward, double forward) {
        return offset*minmod_theta(backward, forward, 4.0/3.0);
    };
    const auto limited_scalar = [&](int f) {
        const auto& field = u[f];
        return field[cell] + increment(field[cell]-field[cell-stride], field[cell+stride]-field[cell]);
    };

    const auto& rho = u[Physics::rho_i];
    const double dr_back = rho[cell]-rho[cell-stride], dr_fwd = rho[cell+stride]-rho[cell];
    const double face_rho = rho[cell] + increment(dr_back, dr_fwd);
    const double dr_face = face_rho-rho[cell];
    const double inv_rho = 1.0/rho[cell];
    const auto& energy = u[Physics::egas_i];
    double de_back = energy[cell]-energy[cell-stride], de_fwd = energy[cell+stride]-energy[cell];
    double face_energy = energy[cell], speed_squared = 0.0;
    unitiger_weno::detail::scratch<double,D> face_momentum;
    for (int d = 0; d < D; ++d) {
        const auto& m = u[Physics::sx_i+d];
        const double v = m[cell]*inv_rho;
        const double dm_back = m[cell]-m[cell-stride], dm_fwd = m[cell+stride]-m[cell];
        const double dm_rest = increment(dm_back-v*dr_back, dm_fwd-v*dr_fwd);
        face_momentum[d] = m[cell] + dm_rest + v*dr_face;
        de_back -= v*dm_back;
        de_fwd -= v*dm_fwd;
        speed_squared += v*v;
        face_energy += v*dm_rest;
    }
    const double specific_kinetic = 0.5*speed_squared;
    face_energy += specific_kinetic*dr_face +
        increment(de_back+specific_kinetic*dr_back, de_fwd+specific_kinetic*dr_fwd);

    trace.clear();
    trace.push_back(face_rho);
    trace.push_back(face_energy);
    for (int f = 2; f < Physics::sx_i; ++f) trace.push_back(limited_scalar(f));
    for (double m : face_momentum) trace.push_back(m);
    for (int f = Physics::sx_i+D; f < static_cast<int>(u.size()); ++f)
        trace.push_back(limited_scalar(f));
    protect_linear_trace<D,Physics>(trace, u, cell);
}

template<bool linear, int D, int N, class Physics, class Flux, class Solve>
timestep_t midpoint_flux(const cell_geometry<D,N>& geo, const hydro::state_type& u,
        Flux& flux, const hydro::x_type& x, double omega, stage_capture<D>* capture, Solve solve) {
    static_assert(cell_geometry<D,N>::H_BW >= (linear ? 2 : 1));
    const int nf = static_cast<int>(u.size());
    const double half_dx = 0.5*(x[0][geo.H_DNX] - x[0][0]);
    if (capture) prepare_capture<D,N,1>(*capture, nf);
    std::vector<double> left, right;
    left.reserve(nf);
    right.reserve(nf);
    timestep_t timestep{};
    for (int dim = 0; dim < D; ++dim) {
        const int stride = geo.H_DN[dim];
        const auto& faces = geo.get_indexes(geo.H_BW, geo.face_pts()[dim][0]);
        for (const int cell : faces) {
            if constexpr (linear) {
                linear_trace<D,Physics>(left, u, cell-stride, stride, 0.5);
                linear_trace<D,Physics>(right, u, cell, stride, -0.5);
            } else {
                left.clear();
                right.clear();
                for (const auto& field : u) {
                    left.push_back(field[cell-stride]);
                    right.push_back(field[cell]);
                }
            }
            std::array<double,D> point;
            for (int d = 0; d < D; ++d) point[d] = x[d][cell];
            point[dim] -= half_dx;
            face_output<Flux> output{flux, dim, cell, u.size()};
            solve_point<D>(left, right, dim, point, omega, output, solve, timestep);
            if (capture) {
                for (int f = 0; f < nf; ++f) {
                    capture->gauss[f][2*dim].push_back(left[f]);
                    capture->gauss[f][2*dim+1].push_back(right[f]);
                }
            }
        }
    }
    return timestep;
}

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

    if (capture) prepare_capture<D,N,points>(*capture, nf);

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
                                std::array<double,D> point;
                                for (int d = 0; d < D; ++d)
                                    point[d] = x[d][cell] + dx*unitiger_weno::gauss_coordinate<D>(dim,0,q,d);
                                solve_point<D>(left, right, dim, point, omega, point_flux, solve, timestep);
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
    auto legacy = [](auto&... args) { hydro::legacy_face_flux<N,Physics>(args...); };
    auto hllc = [counts](auto&... args) { unitiger_riemann::hllc_point<D,Physics>(args..., counts); };
    if (reconstruction == scheme::weno1 || reconstruction == scheme::weno2) {
        const auto midpoint = [&](auto solve) {
            if (reconstruction == scheme::weno1)
                return detail::midpoint_flux<false,D,N,Physics>(computer, u, f, x, omega, capture, solve);
            return detail::midpoint_flux<true,D,N,Physics>(computer, u, f, x, omega, capture, solve);
        };
        return riemann == unitiger_riemann::solver::legacy ? midpoint(legacy) : midpoint(hllc);
    }
    if (riemann == unitiger_riemann::solver::legacy)
        return detail::weno_flux<D,N,Physics>(u, f, x, omega, capture, legacy);
    if constexpr (D == 3 && std::is_same_v<Physics, physics<3>>) {
        auto solve = [counts](auto&... args) { unitiger_riemann::hllc_face4(args..., counts); };
        return detail::weno_flux<D,N,Physics,true>(u, f, x, omega, capture, solve);
    } else {
        return detail::weno_flux<D,N,Physics>(u, f, x, omega, capture, hllc);
    }
}

} // namespace unitiger_reconstruction
