// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/unitiger/sod_convergence.hpp"
#include "octotiger/unitiger/sod_reference.hpp"
#include "octotiger/unitiger/convergence_report.hpp"
#include "octotiger/unitiger/unitiger.hpp"
#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/hydro_impl/advance.hpp"
#include "octotiger/unitiger/reconstruction_flux.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <future>
#include <iomanip>
#include <limits>
#include <ostream>
#include <stdexcept>

namespace unitiger_sod {
namespace {

using phys = physics<1>;
using error_row = std::array<unitiger_convergence::error_norms, 3>;
constexpr int fields = phys::spc_i + 5;
constexpr double final_time = 0.2;
constexpr double gamma = 1.4;

struct grid_result {
    int cells, steps;
    double time, seconds;
    error_row errors;
    unitiger_riemann::fallback_counts fallbacks;
};

std::array<double, fields> initial_fields(const state& s) {
    std::array<double, fields> values{};
    values[phys::rho_i] = values[phys::spc_i] = s.density;
    values[phys::sx_i] = s.momentum;
    values[phys::egas_i] = s.energy;
    values[phys::tau_i] = std::pow(s.energy, 1.0 / gamma); // both initial states are at rest
    return values;
}

template<int N>
void fill_transmissive(hydro::state_type& u) {
    constexpr int b = cell_geometry<1,N>::H_BW;
    for (auto& field : u) {
        std::fill_n(field.begin(), b, field[b]);
        std::fill_n(field.begin()+b+N, b, field[b+N-1]);
    }
}

template<int N>
grid_result evolve(unitiger_riemann::solver selected, unitiger_reconstruction::scheme reconstruction) {
    using geo = cell_geometry<1, N>;
    using clock = std::chrono::steady_clock;
    constexpr int b = geo::H_BW;
    constexpr double dx = 1.0 / N;
    static_assert(N % 2 == 0, "The diaphragm must coincide with an interface");
    hydro_computer<1, N, phys> computer;
    if (computer.get_nf() != fields) throw std::runtime_error("Sod study expects the Unitiger five-species state");
    computer.use_disc_detect(phys::rho_i);
    for (int f = phys::spc_i; f < fields; ++f) computer.use_disc_detect(f);

    const auto left = initial_fields(cell_average(-0.5, 0.0, 0.0));
    const auto right = initial_fields(cell_average(0.0, 0.5, 0.0));
    hydro::state_type u(fields), initial;
    for (int f = 0; f < fields; ++f) {
        u[f].reserve(geo::H_NX);
        u[f].insert(u[f].end(), b + N/2, left[f]);
        u[f].insert(u[f].end(), b + N/2, right[f]);
    }
    hydro::x_type x(1);
    x.front().reserve(geo::H_NX);
    for (int i = 0; i < geo::H_NX; ++i) x[0].push_back(-0.5 + (i-b+0.5)*dx);

    std::array<std::array<std::array<double, geo::H_NX>, fields>, 1> flux;
#ifndef NDEBUG
    for (auto& field : flux[0]) field.fill(std::numeric_limits<double>::signaling_NaN());
#endif
    int steps = 0;
    double t = 0.0;
    unitiger_riemann::fallback_counts fallbacks;
    const auto start = clock::now();
    while (t < final_time) {
        initial = u;
        double dt = 0.0;
        for (const double beta : {1.0, 0.25, 2.0/3.0}) {
            const double speed = unitiger_reconstruction::stage_flux(
                reconstruction, selected, computer, u, flux, x, 0.0, &fallbacks).a;
            if (!(speed > 0.0 && std::isfinite(speed))) throw std::runtime_error("Invalid Sod wave speed");
            if (beta == 1.0) {
                dt = std::min(dx/(6.0*speed), final_time-t);
                if (!(t+dt > t)) throw std::runtime_error("Sod timestep failed to advance time");
            }
            computer.advance(initial, u, flux, x, dx, dt, beta, 0.0);
            fill_transmissive<N>(u);
        }
        computer.post_process(u, x, dx);
        fill_transmissive<N>(u);
        t += dt;
        ++steps;
    }
    const double seconds = std::chrono::duration<double>(clock::now()-start).count();
    if (!(seconds > 0.0 && t == final_time)) throw std::runtime_error("Incomplete Sod evolution");

    std::array<unitiger_convergence::norm_sums, 3> sums;
    for (int i = 0; i < N; ++i) {
        const double lo = -0.5 + i*dx;
        const state exact = cell_average(lo, lo+dx, t);
        sums[0].add(u[phys::rho_i][i+b]-exact.density, exact.density);
        sums[1].add(u[phys::sx_i][i+b]-exact.momentum, exact.momentum);
        sums[2].add(u[phys::egas_i][i+b]-exact.energy, exact.energy);
    }
    return {N, steps, t, seconds, {sums[0].finish(dx), sums[1].finish(dx), sums[2].finish(dx)}, fallbacks};
}

} // namespace

void run_study(unitiger_riemann::solver selected, unitiger_reconstruction::scheme reconstruction, std::ostream& out) {
    phys::set_fgamma(gamma);
    out << "Planar Sod shock tube on [-0.5,0.5], diaphragm at x=0.\n"
        << "Ideal gas gamma=1.4. Left (rho,u,p)=(1,0,1), right (0.125,0,0.1).\n"
        << "Transmissive boundaries, SSP/TVD RK3, CFL=1/6; final time 0.2.\n"
        << "Cell averages of the analytic Riemann solution supply the reference.\n"
        << "Evolution measures single-thread wall time, excluding initialization and reference evaluation.\n";
    constexpr const char* labels[] = {"density", "momentum x", "total gas energy"};
    const auto grids = std::array{&evolve<16>, &evolve<32>, &evolve<64>, &evolve<128>, &evolve<256>, &evolve<512>};
    error_row previous;
    for (const auto grid : grids) {
        // Reconstruction scratch is thread-local and specialized by grid size.
        // Finish one worker before allocating the next grid's workspace.
        const auto row = std::async(std::launch::async, grid, selected, reconstruction).get();
        out << "\nGrid " << row.cells << " cells, " << row.steps << " steps, final time "
            << std::defaultfloat << std::setprecision(17) << row.time << "\n"
            << "Evolution " << std::fixed << std::setprecision(6) << row.seconds << " s, "
            << std::setprecision(0) << row.cells*row.steps/row.seconds << " cell-steps/s\n";
        if (selected == unitiger_riemann::solver::hllc) {
            out << "Fallbacks at face quadrature points: HLL " << row.fallbacks.hll
                << ", exact " << row.fallbacks.exact << "\n";
        }
        unitiger_convergence::write_error_table(out, labels, row.errors.data(),
            grid == grids.front() ? nullptr : previous.data(), row.errors.size());
        out.flush();
        previous = row.errors;
    }
}

} // namespace unitiger_sod
