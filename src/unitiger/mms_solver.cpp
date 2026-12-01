// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/unitiger/mms_solver.hpp"
#include "octotiger/unitiger/mms_profile.hpp"
#include "octotiger/unitiger/unitiger.hpp"
#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/hydro_impl/reconstruct.hpp"
#include "octotiger/unitiger/riemann_flux.hpp"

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
constexpr double cfl = 1.0 / 6.0;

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

struct norm_sums {
    double error_l1 = 0.0, error_squares = 0.0;
    double exact_l1 = 0.0, exact_squares = 0.0;

    void add(double error, double exact) {
        error_l1 += std::abs(error);
        error_squares += error * error;
        exact_l1 += std::abs(exact);
        exact_squares += exact * exact;
    }
    error_norms finish(double volume) const {
        if (!std::isfinite(error_l1) || !std::isfinite(error_squares) ||
                !std::isfinite(exact_squares) || !(exact_l1 > 0.0) || !(exact_squares > 0.0)) {
            throw std::runtime_error("Invalid manufactured-solution error norm");
        }
        return {volume * error_l1, std::sqrt(volume * error_squares),
            error_l1 / exact_l1, std::sqrt(error_squares / exact_squares)};
    }
};

template<int N>
grid_result evolve(double stop_time, unitiger_riemann::solver selected) {
    using geo = cell_geometry<3, N>;
    using clock = std::chrono::steady_clock;
    constexpr int cells = N*N*N, b = geo::H_BW, h = geo::H_NX;
    constexpr double dx = 1.0 / N;
    static_assert(phys::spc_i + 5 == fields);
    if (phys::field_count() != fields || phys::get_n_species() != 5) {
        throw std::runtime_error("MMS expects the standard five-species hydro field layout");
    }
    hydro_computer<3, N, phys> hydro;
    hydro.use_disc_detect(phys::rho_i);
    for (int f = phys::spc_i; f < fields; ++f) {
        hydro.use_disc_detect(f);
    }

    profile manufactured(N, selected);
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
    auto initial = allocate_fields<interior_field>(fields);

    unitiger_riemann::fallback_counts fallbacks;
    int steps = 0;
    double t = 0.0;
    clock::duration hydro_elapsed{};
    const auto start = clock::now();
    auto last_progress = start;
    while (N == 8 ? steps < 48 : t < stop_time) {
        double dt = 0.0;
        // Shu-Osher TVD RK3 evaluates L(U,t) at t, t+dt and t+dt/2.
        // Here L is the divergence of the selected Riemann fluxes plus the
        // independently manufactured cell-average source.
        for (int stage = 0; stage < 3; ++stage) {
            const auto hydro_start = clock::now();
            const auto& q = hydro.reconstruct(u, x, 0.0);
            const double speed = unitiger_riemann::flux(selected, hydro, u, q, flux, x, 0.0, &fallbacks).a;
            hydro_elapsed += clock::now() - hydro_start;
            if (!(speed > 0.0) || !std::isfinite(speed)) {
                throw std::runtime_error("Invalid MMS hydro wave speed");
            }
            if (stage == 0) {
                dt = cfl * dx / speed;
                if (N != 8) dt = std::min(dt, stop_time - t);
                if (!(t + dt > t)) throw std::runtime_error("MMS timestep failed to advance time");
            }
            const double beta = stage == 0 ? 1.0 : (stage == 1 ? 0.25 : 2.0 / 3.0);
            const double stage_time = stage == 0 ? t : (stage == 1 ? t + dt : t + 0.5*dt);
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
                            const double euler = u[f][m] + dt*(scratch[cell] - N*divergence);
                            if (stage == 0) {
                                initial[f][cell] = u[f][m];
                                u[f][m] = euler;
                            } else {
                                u[f][m] = (1.0 - beta)*initial[f][cell] + beta*euler;
                            }
                        }
                    }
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
    std::array<norm_sums, 6> sums;
    // Reuse the first three RK storage fields for the simultaneous momentum
    // references needed by the vector norm.
    for (int q = 0; q < 5; ++q) {
        const int f = measured[q];
        double* exact = q >= 1 && q <= 3 ? initial[q-1] : scratch.get();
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
                            const double component = initial[d][cell];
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

grid_result run_grid(int n, double final_time, unitiger_riemann::solver selected) {
    if (n != 8 && (!(final_time > 0.0) || !std::isfinite(final_time))) {
        throw std::invalid_argument("Fine MMS grids require the 8^3 final time");
    }
    switch (n) {
    case 8:  return evolve<8>(final_time, selected);
    case 16: return evolve<16>(final_time, selected);
    case 32: return evolve<32>(final_time, selected);
    default: throw std::invalid_argument("MMS grid must be 8, 16 or 32");
    }
}

} // namespace unitiger_mms
