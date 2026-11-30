// Evolve a plane-parallel gas with the legacy Unitiger PPM, flux and RK operators.
// Distributed under the Boost Software License, Version 1.0 (see LICENSE).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "octotiger/defs.hpp"
#include "octotiger/options.hpp"
#include "octotiger/stellar_eos/helmholtz_eos.hpp"
#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/hydro_impl/advance.hpp"
#include "octotiger/unitiger/hydro_impl/boundaries.hpp"
#include "octotiger/unitiger/hydro_impl/flux.hpp"
#include "octotiger/unitiger/hydro_impl/reconstruct.hpp"

namespace {

constexpr double kGamma = 5.0 / 3.0;
using Row = std::array<double, 6>;    // rho, internal energy density, vx, X(He,C,O), CGS.
using Gas = physics<1>;

struct MeasuredGas : Gas {
    static inline size_t faceStates = 0;        // One count per reconstructed face state.
    static inline size_t fallbackStates = 0;    // Face states satisfying switch 1.

    template <int Cells>
    static void physical_flux(std::vector<double> const &u, std::vector<double> &flux,
        int dimension, double &left, double &right, std::array<double, 1> &x,
        std::array<double, 1> &gridVelocity) {
        ++faceStates;
        double const kinetic = 0.5 * u[sx_i] * u[sx_i] / u[rho_i];
        fallbackStates += u[egas_i] - kinetic <= de_switch_1 * u[egas_i];
        Gas::physical_flux<Cells>(u, flux, dimension, left, right, x, gridVelocity);
    }
};

template <int Cells>
void evolve(std::vector<Row> const &input, bool periodic, double stop, bool helmholtz) {
    using Solver = hydro_computer<1, Cells, MeasuredGas>;
    using Geometry = cell_geometry<1, Cells>;
    constexpr int kGhost = Geometry::H_BW;
    constexpr int kExtent = Geometry::H_N3;
    constexpr double kDx = 1.0 / Cells;
    Solver solver;
    solver.use_smooth_recon(Gas::pot_i);
    solver.use_disc_detect(Gas::rho_i);
    for (int species = 0; species < Gas::get_n_species(); ++species) {
        solver.use_disc_detect(Gas::spc_i + species);
    }
    auto const boundary = periodic ? Solver::PERIODIC : Solver::OUTFLOW;
    solver.set_bc({boundary, boundary});

    hydro::state_type u(Gas::field_count(), std::vector<double>(kExtent));
    // The timestep report includes Cartesian x, y and z even for the 1-D instantiation.
    hydro::x_type position(3, std::vector<double>(kExtent));
    hydro::flux_type flux(1, u);
    for (int i = 0; i < kExtent; ++i) {
        position[0][i] = (i - kGhost + 0.5) * kDx - 0.5;
    }
    for (int j = 0; j < Cells; ++j) {
        int const i = j + kGhost;
        auto const &row = input[j];
        u[Gas::rho_i][i] = row[0];
        u[Gas::egas_i][i] = row[1] + 0.5 * row[0] * row[2] * row[2];
        u[Gas::tau_i][i] = std::pow(row[1], 1.0 / kGamma);
        u[Gas::sx_i][i] = row[0] * row[2];
        for (int species = 0; species < Gas::get_n_species(); ++species) {
            u[Gas::spc_i + species][i] = row[0] * row[3 + species];
        }
    }
    solver.boundaries(u, position);
    using Clock = std::chrono::steady_clock;
    auto const start = Clock::now();
    double time = 0.0;
    size_t steps = 0, refreshes = 0;
    while (time < stop) {
        auto const saved = u;
        double dt = 0.0;
        for (int stage = 0; stage < NRK; ++stage) {
            auto const &faces = solver.reconstruct(u, position, 0.0);
            double const speed = solver.flux(u, faces, flux, position, 0.0).a;
            if (!(speed > 0.0 && std::isfinite(speed))) {
                throw std::runtime_error("invalid maximum wavespeed");
            }
            if (stage == 0) {
                dt = std::min(0.4 * kDx / speed, stop - time);
            }
            solver.advance(saved, u, flux, position, kDx, dt, rk_beta[stage], 0.0);
            solver.boundaries(u, position);
        }
        for (int i = kGhost; i < kGhost + Cells; ++i) {
            auto const &energy = u[Gas::egas_i];
            double const momentum = u[Gas::sx_i][i];
            double const kinetic = 0.5 * momentum * momentum / u[Gas::rho_i][i];
            double const neighborMax = std::max({energy[i - 1], energy[i], energy[i + 1]});
            refreshes += energy[i] - kinetic > Gas::de_switch_2 * neighborMax;
        }
        solver.post_process(u, position, kDx);
        solver.boundaries(u, position);
        time += dt;
        ++steps;
    }
    double const wall = std::chrono::duration<double>(Clock::now() - start).count();
    std::fprintf(stderr,
        "steps=%zu time=%.17g wall=%.9g face_states=%zu fallback=%zu "
        "cell_updates=%zu refreshes=%zu\n",
        steps, time, wall, MeasuredGas::faceStates, MeasuredGas::fallbackStates, Cells * steps,
        refreshes);

    std::puts("x,rho,v,p,T,eint,tau,X_He,X_C,X_O");
    for (int i = kGhost; i < kGhost + Cells; ++i) {
        double const rho = u[Gas::rho_i][i];
        double const v = u[Gas::sx_i][i] / rho;
        double const internal = helmholtz_internal_energy(
            u[Gas::egas_i][i], 0.5 * rho * v * v, u[Gas::tau_i][i], kGamma, Gas::de_switch_1);
        auto const composition =
            helmholtz_composition(rho, [&](int species) { return u[Gas::spc_i + species][i]; });
        double pressure = (kGamma - 1.0) * internal;
        double temperature =
            pressure * composition.first / ((composition.second + 1.0) * rho * 8.31446261815324e7);
        if (helmholtz) {
            auto const state = get_helmholtz_eos().state_from_energy(
                rho, internal, composition.first, composition.second);
            pressure = state.pressure;
            temperature = state.temperature;
        }
        std::printf("%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g", position[0][i], rho, v, pressure,
            temperature, u[Gas::egas_i][i] - 0.5 * rho * v * v, u[Gas::tau_i][i]);
        for (int species = 0; species < Gas::get_n_species(); ++species) {
            std::printf(",%.17g", u[Gas::spc_i + species][i] / rho);
        }
        std::putchar('\n');
    }
}
}    // namespace

int main(int argc, char **argv) {
    if (argc != 6) {
        std::cerr << "usage: helmholtz_planar HELMHOLTZ|IDEAL periodic|outflow t_end sw1 sw2\n";
        return EXIT_FAILURE;
    }
    std::string const eos = argv[1], boundary = argv[2];
    bool const helmholtz = eos == "HELMHOLTZ", periodic = boundary == "periodic";
    if ((!helmholtz && eos != "IDEAL") || (!periodic && boundary != "outflow")) {
        return EXIT_FAILURE;
    }
    double const stop = std::stod(argv[3]);
    if (!(stop >= 0 && std::isfinite(stop))) {
        return EXIT_FAILURE;
    }
    auto &options = opts();
    options.eos = helmholtz ? HELMHOLTZ : IDEAL;
    options.n_species = 3;
    options.atomic_mass = {4, 12, 16};
    options.atomic_number = {2, 6, 8};
    Gas::set_n_species(options.n_species);
    Gas::update_n_field();
    Gas::set_fgamma(kGamma);
    Gas::set_dual_energy_switches(std::stod(argv[4]), std::stod(argv[5]));
    if (helmholtz) {
        auto &table = get_helmholtz_eos();
        table.set_units(1.0, 1.0, 1.0);
        Gas::set_helmholtz_eos(&table);
    }
    std::vector<Row> input;
    Row row;
    while (std::cin >> row[0]) {
        if (!(std::cin >> row[1] >> row[2] >> row[3] >> row[4] >> row[5])) {
            return EXIT_FAILURE;
        }
        if (!(row[0] > 0 && row[1] > 0 &&
                std::all_of(
                    row.begin(), row.end(), [](double value) { return std::isfinite(value); }) &&
                std::min({row[3], row[4], row[5]}) >= 0 &&
                std::abs(row[3] + row[4] + row[5] - 1.0) < 1e-12)) {
            return EXIT_FAILURE;
        }
        input.push_back(row);
    }
    if (!std::cin.eof()) {
        return EXIT_FAILURE;
    }
    switch (input.size()) {
    case 16:
        evolve<16>(input, periodic, stop, helmholtz);
        break;
    case 32:
        evolve<32>(input, periodic, stop, helmholtz);
        break;
    case 64:
        evolve<64>(input, periodic, stop, helmholtz);
        break;
    case 128:
        evolve<128>(input, periodic, stop, helmholtz);
        break;
    case 256:
        evolve<256>(input, periodic, stop, helmholtz);
        break;
    case 512:
        evolve<512>(input, periodic, stop, helmholtz);
        break;
    default:
        std::cerr << "expected 16, 32, 64, 128, 256 or 512 input cells\n";
        return EXIT_FAILURE;
    }
}
