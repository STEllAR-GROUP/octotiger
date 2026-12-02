// Check Helmholtz pressure recovery in the legacy solver and its Silo fields.
// Distributed under the Boost Software License, Version 1.0 (see LICENSE).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "octotiger/grid.hpp"
#include "octotiger/options.hpp"
#include "octotiger/stellar_eos/helmholtz_eos.hpp"
#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/hydro_impl/helmholtz_flux_slab.hpp"
#include "octotiger/unitiger/physics_impl.hpp"

namespace {

using Hydro = physics<3>;
constexpr int kBlockSize = 2;
using Geometry = cell_geometry<3, kBlockSize>;
constexpr double kGamma = 2.0;
constexpr double kVelocityUnit = 2.0;  // cm/s per code velocity
constexpr double kPressureUnit = 4.0;  // erg/cm^3 per code pressure or energy density

void expectNear(char const *name, double actual, double expected) {
    if (!(std::abs(actual - expected) <= 1.0e-10 * std::abs(expected))) {
        std::fprintf(stderr, "%s: got %.17g, expected %.17g\n", name, actual, expected);
        std::exit(EXIT_FAILURE);
    }
}

// Echo the cell and direction so indexing errors are visible even at halo faces.
struct SlabProbe {
    template<class Field>
    static auto helmholtzPressureAndSoundSpeedBatch(Field const &field) {
        std::array<std::pair<double, double>, 4> states;
        for (size_t lane = 0; lane < states.size(); ++lane) {
            states[lane] = {field(lane, 0), field(lane, 1)};
        }
        return states;
    }
};

void checkRollingSlab() {
    // An odd extent also exercises a partially filled four-lane batch.
    constexpr int n = 3;
    using Geo = cell_geometry<3, n>;
    Geo const geo;
    hydro::recon_type<3> q;
    for (int field = 0; field < 2; ++field) {
        q.emplace_back(Geo::NDIR, std::vector<double>(Geo::H_N3));
    }
    for (int d = 0; d < Geo::NDIR; ++d) {
        for (int cell = 0; cell < Geo::H_N3; ++cell) {
            q[0][d][cell] = cell;
            q[1][d][cell] = d;
        }
    }
    HelmholtzFluxSlab<n> slab;
    for (int x = Geo::H_BW - 1; x <= Geo::H_BW + n; ++x) {
        slab.fill<SlabProbe>(x, q);
        for (int dim = 0; dim < 3; ++dim) {
            auto const face = geo.face_pts()[dim];
            for (int cell : geo.get_indexes(3, face[0])) {
                if (cell / Geo::H_DNX == x) {
                    for (int point = 0; point < Geo::NFACEDIR; ++point) {
                        int const dir = face[point];
                        int const left = cell - Geo::H_DN[dim];
                        int const flipped = Geo::flip_dim(dir, dim);
                        if (slab.get(cell, dir) != std::pair<double, double>{cell, dir} ||
                            slab.get(left, flipped) != std::pair<double, double>{left, flipped}) {
                            std::fprintf(stderr, "Incorrect rolling slab state at face %d, %d, %d\n",
                                cell, dim, point);
                            std::exit(EXIT_FAILURE);
                        }
                    }
                }
            }
        }
    }
}

void checkFlux(std::vector<double> const &u, helm_eos::State const &reference) {
    std::vector<double> flux(u.size());
    std::array<double, 3> position{}, gridVelocity{};
    double left, right;
    constexpr int kDim = 1;
    Hydro::physical_flux<kBlockSize>(u, flux, kDim, left, right, position, gridVelocity);
    double const velocity = u[sy_i] / u[rho_i];
    double const pressure = reference.pressure / kPressureUnit;
    double const soundSpeed = reference.soundSpeed / kVelocityUnit;
    expectNear("left wave speed", left, velocity - soundSpeed);
    expectNear("right wave speed", right, velocity + soundSpeed);
    expectNear("momentum flux", flux[sy_i], velocity * u[sy_i] + pressure);
    expectNear("gas energy flux", flux[egas_i], velocity * (u[egas_i] + pressure));
    expectNear("tau flux", flux[tau_i], velocity * u[tau_i]);
}

void checkOutput(std::vector<silo_var_t> const &fields, char const *name,
        double conservative, double fallback) {
    auto const field = std::find_if(fields.begin(), fields.end(),
        [name](silo_var_t const &v) { return std::string(name) == v.name(); });
    if (field == fields.end()) {
        std::fprintf(stderr, "Missing Helmholtz output field %s\n", name);
        std::exit(EXIT_FAILURE);
    }
    expectNear(name, (*field)(0), conservative);
    expectNear(name, (*field)(1), fallback);
}
}

int main() {
    checkRollingSlab();
    auto &options = opts();
    options.eos = HELMHOLTZ;
    options.n_species = 2;
    options.atomic_mass = {1.0, 12.0};
    options.atomic_number = {1.0, 6.0};
    options.n_fields = spc_i + options.n_species;
    options.dual_energy_sw1 = 0.125;
    options.code_to_g = 64.0;
    options.code_to_cm = 4.0;
    options.code_to_s = 2.0;
    options.gravity = options.radiation = options.idle_rates = false;
    options.silo_offset_x = options.silo_offset_y = options.silo_offset_z = 0;

    // At X_H = 1/4 and X_C = 3/4, the number-weighted means are Abar = 3.2 and Zbar = 2.
    constexpr double kRho = 8.0;  // The configured density unit is exactly 1 g/cm^3.
    constexpr double kConservativeEnergy = 0x1p54;
    constexpr double kTracerEnergy = 0x1p56;
    auto &eos = get_helmholtz_eos();
    eos.set_units(1.0, 1.0, 1.0);
    auto const conservative = eos.state_from_energy(kRho, kConservativeEnergy * kPressureUnit,
        3.2, 2.0);
    auto const fallback = eos.state_from_energy(kRho, kTracerEnergy * kPressureUnit, 3.2, 2.0);
    eos.set_units(options.code_to_g, options.code_to_cm, options.code_to_s);
    Hydro::set_n_species(options.n_species);
    Hydro::update_n_field();
    Hydro::set_fgamma(kGamma);
    Hydro::set_dual_energy_switches(options.dual_energy_sw1, 0.25);
    Hydro::set_helmholtz_eos(&eos);

    std::vector<double> u(Hydro::field_count());
    u[rho_i] = kRho;
    u[spc_i] = 0.25 * kRho;
    u[spc_i + 1] = 0.75 * kRho;
    constexpr double kSpeed = 0x1p25;
    u[sx_i] = kRho * kSpeed;
    u[sy_i] = 2.0 * kRho * kSpeed;
    u[sz_i] = 3.0 * kRho * kSpeed;
    double const kinetic = 0.5 * kRho * (1.0 + 4.0 + 9.0) * kSpeed * kSpeed;
    u[tau_i] = std::sqrt(kTracerEnergy);
    u[egas_i] = kinetic + kConservativeEnergy;
    checkFlux(u, conservative);
    auto atSwitch = u;
    atSwitch[egas_i] = kinetic;
    checkFlux(atSwitch, fallback);
    atSwitch[egas_i] = 8.0 * (kinetic / 7.0);  // Exactly at e_int = E_total / 8.
    checkFlux(atSwitch, fallback);

    hydro::state_type block;
    for (double field : atSwitch) {
        block.emplace_back(Geometry::H_N3, field);
    }
    int const center = Geometry::to_index(Geometry::H_BW, Geometry::H_BW, Geometry::H_BW);
    int const neighbor = center + Geometry::direction()[0];
    block[tau_i][neighbor] = std::sqrt(kConservativeEnergy);
    auto const &contact = Hydro::find_contact_discs<kBlockSize>(block);
    double const jump = std::abs(conservative.pressure - fallback.pressure)
        / std::min(conservative.pressure, fallback.pressure);
    expectNear("contact detector across tau gradient", contact[0][center], jump / (0.1 * kGamma));

    grid::set_fgamma(kGamma);
    grid::static_init();
    grid mesh;
    for (int f = 0; f < options.n_fields; ++f) {
        mesh.get_field(f).assign(H_N3, u[f]);
    }
    mesh.get_field(egas_i)[hindex(H_BW + 1, H_BW, H_BW)] = atSwitch[egas_i];
    auto const fields = mesh.var_data();
    checkOutput(fields, "T", conservative.temperature, fallback.temperature);
    checkOutput(fields, "P", conservative.pressure, fallback.pressure);
    checkOutput(fields, "cs", conservative.soundSpeed, fallback.soundSpeed);
    return EXIT_SUCCESS;
}
