// Check the Helmholtz gas closure in radiation initialization and implicit gas-radiation exchange.
// Distributed under the Boost Software License, Version 1.0 (see LICENSE).

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "octotiger/grid.hpp"
#include "octotiger/options.hpp"
#include "octotiger/physcon.hpp"
#include "octotiger/radiation/rad_grid.hpp"
#include "octotiger/stellar_eos/helmholtz_eos.hpp"

namespace {

void expectNear(char const *name, double actual, double expected, double tolerance = 1.0e-9) {
    if (!(std::abs(actual - expected) <= tolerance * std::abs(expected))) {
        std::fprintf(stderr, "%s: got %.17g, expected %.17g\n", name, actual, expected);
        std::exit(EXIT_FAILURE);
    }
}

}

int main() {
    constexpr double kLightSpeed = 2.99792458e10;
    constexpr double kSigma = 5.67051e-5;
    constexpr double kGamma = 5.0 / 3.0;
    constexpr double kGasEnergy = 1.0e15;  // erg/cm^3
    constexpr double kRho = 1.0;           // g/cm^3
    auto &options = opts();
    options.eos = HELMHOLTZ;
    options.problem = STAR;
    options.n_species = 1;
    options.n_fields = spc_i + options.n_species;
    options.atomic_mass = {12.0};
    options.atomic_number = {6.0};
    options.X = {0.0};
    options.Z = {1.0};
    options.code_to_g = options.code_to_cm = options.code_to_s = 1.0;
    options.dual_energy_sw1 = 0.01;
    options.dual_energy_sw2 = 0.001;
    options.clight_retard = 10.0;
    physcon().c = kLightSpeed;
    grid::set_fgamma(kGamma);
    auto &eos = get_helmholtz_eos();
    eos.set_units(1.0, 1.0, 1.0);
    auto const blackbody = [&](double e) {
        double const temperature = eos.T_from_energy(kRho, e, 12.0, 6.0);
        return (4.0 * kSigma / kLightSpeed) * std::pow(temperature, 4);
    };

    std::vector<std::vector<double>> state(options.n_fields, std::vector<double>(H_N3));
    state[rho_i].assign(H_N3, kRho);
    state[spc_i].assign(H_N3, kRho);
    state[egas_i].assign(H_N3, kGasEnergy);
    state[tau_i].assign(H_N3, std::pow(2.0 * kGasEnergy, 1.0 / kGamma));
    rad_grid radiation(1.0);
    radiation.compute_mmw(state);
    radiation.initialize_erad(state);
    auto const field = [&](integer index) {
        return radiation.get_field(index, RAD_BW, RAD_BW, RAD_BW);
    };
    integer const cell = hindex(H_BW, H_BW, H_BW);
    double const equilibrium = blackbody(kGasEnergy);
    expectNear("equilibrium initialization", field(rad_grid::er_i), equilibrium);
    double const temperature = eos.T_from_energy(kRho, kGasEnergy, 12.0, 6.0);
    radiation.set_dx(1.0 / eos.kappa_R(kRho, temperature, 0.0, 1.0));
    double const signal = radiation.hydro_signal_speed(state[egas_i], state[tau_i], state[sx_i],
        state[sy_i], state[sz_i], state[rho_i]);
    expectNear("Rosseland optical depth", signal * signal,
        (4.0 / 9.0) * equilibrium * (1.0 - std::exp(-1.0)) / kRho);

    double const fastMomentum = 2.0e9 * kRho;
    state[sx_i][cell] = fastMomentum;
    state[egas_i][cell] = 0.5 * fastMomentum * fastMomentum / kRho + kGasEnergy;
    radiation.initialize_erad(state);
    expectNear("tracer initialization", field(rad_grid::er_i), blackbody(2.0 * kGasEnergy));
    state[sx_i][cell] = 0.0;
    state[egas_i][cell] = kGasEnergy;
    radiation.initialize_erad(state);

    options.problem = RADIATION_COUPLING;  // Both inverse mean free paths are 1/cm.
    double const dt = 1.0 / kLightSpeed;
    auto const step = [&]() {
        radiation.rad_imp(state[egas_i], state[tau_i], state[sx_i], state[sy_i],
            state[sz_i], state[rho_i], dt);
    };
    step();
    expectNear("stationary equilibrium radiation", field(rad_grid::er_i), equilibrium);
    expectNear("stationary equilibrium gas", state[egas_i][cell], kGasEnergy);
    expectNear("stationary equilibrium momentum", state[sx_i][cell], 0.0);

    double const initialEnergy = 0.5 * equilibrium;
    double const initialFlux = 0.1 * initialEnergy * kLightSpeed;
    radiation.set_field(initialEnergy, rad_grid::er_i, RAD_BW, RAD_BW, RAD_BW);
    radiation.set_field(initialFlux, rad_grid::fx_i, RAD_BW, RAD_BW, RAD_BW);
    radiation.initialize_erad(state);
    expectNear("prescribed initial radiation energy", field(rad_grid::er_i), initialEnergy);
    expectNear("prescribed initial radiation flux", field(rad_grid::fx_i), initialFlux);
    step();
    double const energy = field(rad_grid::er_i);
    double const flux = field(rad_grid::fx_i);
    double const velocity = state[sx_i][cell] / kRho;
    double const internal = state[egas_i][cell] - 0.5 * velocity * velocity * kRho;
    double const c2 = kLightSpeed * kLightSpeed;
    expectNear("gas energy loss", kGasEnergy - state[egas_i][cell], energy - initialEnergy);
    expectNear("gas momentum gain", state[sx_i][cell], (initialFlux - flux) / c2);
    expectNear("entropy tracer", std::pow(state[tau_i][cell], kGamma), internal);
    // Backward-Euler source equations with kappa_P * c * dt = kappa_R * c * dt = 1.
    expectNear("thermal exchange", energy - initialEnergy,
        blackbody(internal) - energy + velocity * flux / c2, 1.0e-7);
    expectNear("radiation drag", initialFlux - flux, flux - (4.0 / 3.0) * energy * velocity);
    // Below the 3000 K gas floor, LTE emission can require more energy than the gas has.
    constexpr double kColdEnergy = 0.01;
    constexpr double kColdRadiation = 0.001;
    state[sx_i][cell] = 0.0;
    state[egas_i][cell] = kColdEnergy;
    state[tau_i][cell] = std::pow(kColdEnergy, 1.0 / kGamma);
    radiation.set_field(kColdRadiation, rad_grid::er_i, RAD_BW, RAD_BW, RAD_BW);
    radiation.set_field(0.0, rad_grid::fx_i, RAD_BW, RAD_BW, RAD_BW);
    step();
    expectNear("energy-limited emission", field(rad_grid::er_i), kColdRadiation + kColdEnergy);
    expectNear("exhausted gas", state[egas_i][cell], 0.0);
    expectNear("exhausted tracer", state[tau_i][cell], 0.0);

    // Full absorption would exceed the upper table boundary. The physical transfer is only
    // kappa_P c dt = 1e-20 of the beam, below one ULP of its initial radiation energy.
    options.problem = RADIATION_TEST;
    constexpr double kBrightRadiation = 1.0e42;
    state[egas_i][cell] = kGasEnergy;
    state[tau_i][cell] = std::pow(kGasEnergy, 1.0 / kGamma);
    radiation.set_field(kBrightRadiation, rad_grid::er_i, RAD_BW, RAD_BW, RAD_BW);
    step();
    expectNear("weak absorption from bright radiation", state[egas_i][cell] - kGasEnergy,
        1.0e-20 * kBrightRadiation);
    return EXIT_SUCCESS;
}
