// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/unitiger/mms_solver.hpp"
#include "octotiger/unitiger/convergence_report.hpp"
#include "octotiger/unitiger/mms_profile.hpp"
#include "octotiger/unitiger/unitiger.hpp"
#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/reconstruction_flux.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <type_traits>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

namespace unitiger_mms {
namespace {

using phys = physics<3>;
constexpr int dimensions = 3;
constexpr int fields = 15;

template<class T>
std::unique_ptr<T[]> allocate_fields(std::size_t count) {
    std::unique_ptr<T[]> result(new T[count]);
#ifndef NDEBUG
    for (std::size_t i = 0; i < count; ++i) {
        if constexpr (std::is_array_v<T>) {
            std::fill_n(result[i], std::extent_v<T>, std::numeric_limits<double>::signaling_NaN());
        } else {
            result[i] = std::numeric_limits<double>::signaling_NaN();
        }
    }
#endif
    return result;
}

// Fill faces in x, then y, then z. Each pass supplies the edge/corner data
// needed by the next, and every ghost value comes from this RK stage.
template<int N>
void fill_periodic(hydro::state_type& u) {
    using geo = cell_geometry<3, N>;
    constexpr int b = geo::H_BW, h = geo::H_NX, end = b + N;
    for (auto& field : u) {
        for (int i = 0; i < b; ++i) {
            for (int j = b; j < end; ++j) {
                std::copy_n(&field[geo::to_index(N+i,j,b)], N, &field[geo::to_index(i,j,b)]);
                std::copy_n(&field[geo::to_index(b+i,j,b)], N, &field[geo::to_index(end+i,j,b)]);
            }
        }
        for (int i = 0; i < h; ++i) {
            for (int j = 0; j < b; ++j) {
                std::copy_n(&field[geo::to_index(i,N+j,b)], N, &field[geo::to_index(i,j,b)]);
                std::copy_n(&field[geo::to_index(i,b+j,b)], N, &field[geo::to_index(i,end+j,b)]);
            }
            for (int j = 0; j < h; ++j) {
                const auto row = geo::to_index(i,j,0);
                std::copy_n(&field[row+N], b, &field[row]);
                std::copy_n(&field[row+b], b, &field[row+end]);
            }
        }
    }
}

template<int N>
grid_result evolve(double stop_time, unitiger_riemann::solver selected,
        unitiger_reconstruction::scheme reconstruction, unitiger_time::integrator integrator,
        unitiger_reconstruction::simd_options simd, const eos_parameters& eos) {
    using geo = cell_geometry<3, N>;
    using clock = std::chrono::steady_clock;
    constexpr int cells = N*N*N, b = geo::H_BW, h = geo::H_NX;
    constexpr double dx = 1.0 / N;
    static_assert(phys::spc_i + 5 == fields);
    if (phys::field_count() != fields || phys::get_n_species() != 5) {
        throw std::runtime_error("MMS expects the standard five-species hydro field layout");
    }
    hydro_computer<3, N, phys> hydro;
    if (eos.kind != material::ipr) {
        hydro.use_disc_detect(phys::rho_i);
        for (int f = phys::spc_i; f < fields; ++f) hydro.use_disc_detect(f);
    }
    profile manufactured(N, selected, unitiger_riemann::energy_flux::gas_plus_potential, eos);
    auto scratch = allocate_fields<double>(cells);
    hydro::state_type u(fields);
    for (int f = 0; f < fields; ++f) {
        manufactured.state(0.0, f, scratch.get());
        auto& field = u[f];
        field.reserve(geo::H_N3);
        for (int i = 0; i < h; ++i) {
            for (int j = 0; j < h; ++j) {
                const int row = (((i-b+N)%N)*N + (j-b+N)%N)*N;
                for (int k = 0; k < h; ++k) {
                    field.push_back(scratch[row + (k-b+N)%N]);
                }
            }
        }
    }
    hydro::x_type x(dimensions);
    for (int d = 0; d < dimensions; ++d) {
        x[d].reserve(geo::H_N3);
        for (int i = 0; i < geo::H_N3; ++i) {
            x[d].push_back(((i / geo::H_DN[d]) % h - b + 0.5)*dx - 0.5);
        }
    }

    using padded_field = double[geo::H_N3];
    using interior_field = double[cells];
    auto flux_storage = allocate_fields<padded_field>(dimensions * fields);
    std::array<padded_field*, dimensions> flux;
    for (int d = 0; d < dimensions; ++d) {
        flux[d] = flux_storage.get() + d*fields;
    }
    const double cfl = unitiger_time::full_step_cfl(integrator, unitiger_convergence::rk3_cfl);
    const int stages = unitiger_time::stages(integrator);
    auto initial = stages == 1 ? nullptr : allocate_fields<interior_field>(fields);

    unitiger_riemann::fallback_counts fallbacks;
    int steps = 0;
    double t = 0.0;
    clock::duration hydro_elapsed{};
    const auto start = clock::now();
    auto last_progress = start;
    while (t < stop_time) {
        double dt = 0.0;
        for (int stage = 0; stage < stages; ++stage) {
            const auto hydro_start = clock::now();
            const double speed = unitiger_reconstruction::stage_flux<dimensions>(
                reconstruction, selected, hydro, u, flux, x, 0.0, &fallbacks, nullptr, simd).a;
            hydro_elapsed += clock::now() - hydro_start;
            if (!(speed > 0.0) || !std::isfinite(speed)) {
                throw std::runtime_error("Invalid MMS hydro wave speed");
            }
            if (stage == 0) {
                dt = std::min(cfl * dx / speed, stop_time - t);
                if (!(t + dt > t)) throw std::runtime_error("MMS timestep failed to advance time");
            }
            const auto coeff = unitiger_time::coefficients(integrator, stage);
            const double stage_dt = coeff.step_fraction*dt;
            const double stage_time = t + coeff.time_fraction*dt;
            for (int f = 0; f < fields; ++f) {
                manufactured.source(stage_time, f, scratch.get());
                for (int i = 0; i < N; ++i) {
                    for (int j = 0; j < N; ++j) {
                        const int row = (i*N+j)*N;
                        const int padded_row = geo::to_index(i+b,j+b,b);
                        for (int k = 0; k < N; ++k) {
                            const int m = padded_row + k, cell = row+k;
                            const double divergence = (flux[0][f][m+geo::H_DNX] - flux[0][f][m])
                                + (flux[1][f][m+geo::H_DNY] - flux[1][f][m])
                                + (flux[2][f][m+1] - flux[2][f][m]);
                            const double euler = u[f][m] + stage_dt*(scratch[cell] - N*divergence);
                            if (stage == 0) {
                                if (stages > 1) initial[f][cell] = u[f][m];
                                u[f][m] = euler;
                            } else {
                                u[f][m] = coeff.update(initial[f][cell], euler);
                            }
                        }
                    }
                }
            }
            if (eos.kind == material::ipr) {
                for (int i=b; i<b+N; ++i) for (int j=b; j<b+N; ++j) for (int k=b; k<b+N; ++k) {
                    const int cell=geo::to_index(i,j,k);
                    u[phys::tau_i][cell]=unitiger_eos::cell_temperature<3,phys>(
                        [&](int f) { return u[f][cell]; });
                }
            }
            fill_periodic<N>(u);
        }
        hydro.post_process(u, x, dx);
        fill_periodic<N>(u);
        t += dt;
        ++steps;
        if (N >= 32 && steps % 8 == 0) {
            const auto now = clock::now();
            if (now-last_progress >= std::chrono::seconds(60)) {
                std::fprintf(stderr, "MMS %d^3: step %d, t=%.10g / %.10g\n", N, steps, t, stop_time);
                last_progress = now;
            }
        }
    }
    const auto stop = clock::now();

    constexpr int measured[] = {phys::rho_i, phys::sx_i, phys::sy_i, phys::sz_i, phys::egas_i};
    std::array<unitiger_convergence::norm_sums, 6> sums;
    // Hold the first two exact momentum components until the third arrives
    // in scratch. Multi-stage methods can reuse their saved solution here.
    if (!initial) initial = allocate_fields<interior_field>(2);
    for (int q = 0; q < 5; ++q) {
        const int f = measured[q];
        double* exact = q == 1 || q == 2 ? initial[q-1] : scratch.get();
        manufactured.state(t, f, exact);
        auto& scalar = sums[q == 4 ? 5 : q];
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                const int row = (i*N+j)*N;
                const int padded_row = geo::to_index(i+b,j+b,b);
                for (int k = 0; k < N; ++k) {
                    const int m = padded_row+k, cell = row+k;
                    scalar.add(u[f][m]-exact[cell], exact[cell]);
                    if (q == 3) {
                        double squared_error = 0.0, squared_exact = 0.0;
                        for (int d = 0; d < dimensions; ++d) {
                            const double component = d == 2 ? exact[cell] : initial[d][cell];
                            const double difference = u[phys::sx_i+d][m]-component;
                            squared_error += difference*difference;
                            squared_exact += component*component;
                        }
                        sums[4].add(std::sqrt(squared_error), std::sqrt(squared_exact));
                    }
                }
            }
        }
    }
    grid_result result{N, steps, t, std::chrono::duration<double>(stop-start).count(),
        std::chrono::duration<double>(hydro_elapsed).count(), {}, fallbacks};
    for (std::size_t i = 0; i < sums.size(); ++i) result.errors[i] = sums[i].finish(dx*dx*dx);
    return result;
}

} // namespace

grid_result run_grid(int n, double final_time, unitiger_riemann::solver selected,
        unitiger_reconstruction::scheme reconstruction, unitiger_time::integrator integrator,
        unitiger_reconstruction::simd_options simd, material kind) {
    if (!(final_time > 0.0) || !std::isfinite(final_time)) {
        throw std::invalid_argument("MMS final time must be positive and finite");
    }
    eos_parameters eos;
    eos.kind = kind;
    phys::set_degenerate_eos(kind == material::wd ? eos.cold_a : 0.0, eos.cold_b);
    phys::set_ideal_plus_rad_eos(eos.gas_constant,
        kind == material::ipr ? eos.radiation_constant : 0.0, 1.e-14, 50, false, 0.0);
    if (kind == material::ipr) {
        phys::mu_.resize(eos.inverse_mu.size());
        for (std::size_t s = 0; s < eos.inverse_mu.size(); ++s) phys::mu_[s] = 1.0/eos.inverse_mu[s];
    }
    switch (n) {
    case 8:  return evolve<8>(final_time, selected, reconstruction, integrator, simd, eos);
    case 16: return evolve<16>(final_time, selected, reconstruction, integrator, simd, eos);
    case 32: return evolve<32>(final_time, selected, reconstruction, integrator, simd, eos);
    default: throw std::invalid_argument("MMS grid must be 8, 16 or 32");
    }
}

} // namespace unitiger_mms
