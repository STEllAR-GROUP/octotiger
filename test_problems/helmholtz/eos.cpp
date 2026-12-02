// Check the public Helmholtz EOS against Timmes's ion and electron-positron gas.
// Distributed under the Boost Software License, Version 1.0 (see LICENSE).

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>

#include "octotiger/stellar_eos/helmholtz_eos.hpp"

namespace {
void expectNear(char const *name, double actual, double expected, double relativeTolerance) {
    if (!(std::abs(actual - expected) <= relativeTolerance * std::abs(expected))) {
        std::fprintf(stderr, "%s: got %.17g, expected %.17g (relative tolerance %.2g)\n",
            name, actual, expected, relativeTolerance);
        std::exit(EXIT_FAILURE);
    }
}

void checkBatch(helm_eos &eos) {
    // Non-CGS code units. The four lanes cover the floor, degeneracy, hydrogen, and pairs.
    eos.set_units(16.0, 2.0, 4.0);
    std::array<double, 4> const rho = {0.5e6, 0.5e8, 0.415, 0.185};
    std::array<double, 4> internal = {2.0 * 0.99 * 4.301762234023554e22,
        2.0 * 4.873012603661104e25, 2.0 * 1.2488316456868492e13, 2.0 * 4.142551894184698e23};
    std::array<double, 4> const abar = {12.0, 12.0, 1.0, 12.0};
    std::array<double, 4> const zbar = {6.0, 6.0, 1.0, 6.0};
    auto const batch = eos.states_from_energy(rho, internal, abar, zbar);
    expectNear("batch temperature floor", batch[0].temperature, 3000.0, 0.0);
    for (size_t lane = 0; lane < batch.size(); ++lane) {
        auto const scalar = eos.state_from_energy(rho[lane], internal[lane], abar[lane], zbar[lane]);
        expectNear("batch temperature", batch[lane].temperature, scalar.temperature, 2.0e-9);
        expectNear("batch pressure", batch[lane].pressure, scalar.pressure, 2.0e-12);
        expectNear("batch sound speed", batch[lane].soundSpeed, scalar.soundSpeed, 2.0e-12);
    }

    // One lane above the upper boundary must propagate the same error as a scalar inversion.
    internal[1] = 4.0 * 1.3240094589222392e38;
    try {
        eos.states_from_energy(rho, internal, abar, zbar);
    } catch (std::out_of_range const &) {
        return;
    }
    std::fprintf(stderr, "Batch accepted an energy above the upper table boundary\n");
    std::exit(EXIT_FAILURE);
}
}

int main() {
    auto eos = std::make_unique<helm_eos>();
    checkBatch(*eos);
    eos->set_units(1.0, 1.0, 1.0);
    constexpr double kAbar = 12.0;
    constexpr double kZbar = 6.0;

    // CGS values from Timmes's standard 541 x 201 table. Inputs are energy densities.
    // The reference sound speed uses the Newtonian adiabatic pressure derivative.
    auto const wd = eos->pressure_and_soundspeed(1.0e8, 4.873012603661104e25, kAbar, kZbar);
    expectNear("white dwarf sound speed", wd.second, 5.431692151557945e8, 1.0e-7);
    double const hot = eos->T_from_energy(1.0, 7.381339169987374e24, kAbar, kZbar);
    expectNear("hot carbon temperature", hot, 5.0e9, 1.0e-7);

    auto const pair = eos->pressure_and_soundspeed(1.0, 1.0291513191516828e23, kAbar, kZbar);
    expectNear("pair gas sound speed", pair.second, 1.6671227780025592e11, 3.0e-7);

    // At this degeneracy, the free-energy grid spacing shifts the inverse by about 1 K.
    double const cold = eos->T_from_energy(1.0e11, 6.630076835166717e29, kAbar, kZbar);
    expectNear("cold carbon temperature", cold, 17000.0, 1.5e-4);

    constexpr double kBelowFloor = 0.99 * 4.301762234023554e22;
    double const floorTemperature = eos->T_from_energy(1.0e6, kBelowFloor, kAbar, kZbar);
    auto const floor = eos->pressure_and_soundspeed(1.0e6, kBelowFloor, kAbar, kZbar);
    expectNear("floor temperature", floorTemperature, 3000.0, 0.0);
    expectNear("floor pressure", floor.first, 2.6272778071680517e22, 1.0e-7);
    expectNear("floor sound speed", floor.second, 2.02795573315902e8, 1.0e-7);

    try {
        eos->T_from_energy(1.0e8, 2.0 * 1.3240094589222392e38, kAbar, kZbar);
    } catch (std::out_of_range const &) {
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "Accepted an energy above the upper table boundary\n");
    return EXIT_FAILURE;
}
