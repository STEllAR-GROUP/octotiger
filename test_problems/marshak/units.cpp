// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include <hpx/hpx_init.hpp>

#include "octotiger/grid.hpp"
#include "octotiger/problem.hpp"
#include "octotiger/radiation/opacities.hpp"

#include <cmath>
#include <iostream>

namespace {
bool check(const char* name, real actual, real expected) {
    if (std::isfinite(actual) && std::abs(actual - expected) <= 1.e-12 * std::abs(expected)) {
        return true;
    }
    std::cerr << name << " expected " << expected << ", got " << actual << '\n';
    return false;
}

bool check_material(real grams, real cm) {
    opts().code_to_g = grams;
    opts().code_to_cm = cm;
    normalize_constants();
    const real speed = cm / opts().code_to_s;
    const real density_unit = grams / (cm * cm * cm);

    const auto center = radiation_test_problem(0., 0., 0., 0.125);
    const auto edge = radiation_test_problem(0.75, 0., 0., 0.125);
    const real rho = center[rho_i];
    const real e = center[egas_i];
    const real gamma = grid::get_fgamma();
    constexpr real mu = 0.6;
    constexpr real X = 0.7;
    constexpr real Z = 0.02;

    // Independent cgs reference for the 1 g/cm^3 hot interior.
    const real T = (gamma - 1.) * mu * 1.6733e-24 * 2.e16 / 1.380658e-16;
    const real k = 4.e25 * (1. + X) * std::pow(T, -3.5);
    const real scattering = (1. + X) * 0.2 * T * T /
        ((T * T + 2.7e11) * (1. + std::pow(T / 4.5e8, 0.86)));

    return check("central density", rho * density_unit, 1.) &&
        check("outer density", edge[rho_i] * density_unit, 1.e-20) &&
        check("central specific energy", e / rho * speed * speed, 2.e16) &&
        check("outer specific energy", edge[egas_i] / edge[rho_i] * speed * speed, 2.e15) &&
        check("dual energy", std::pow(center[tau_i], gamma), e) &&
        check("temperature", temperature(rho, e, mu), T) &&
        check("molecular weight", temperature(rho, e, 2. * mu), 2. * T) &&
        check("emission ratio", B_p(rho, 2. * e, mu) / B_p(rho, e, mu), 16.) &&
        check("Planck opacity", kappa_p(rho, e, mu, X, Z) / cm, 30.262 * k * (Z + 0.0001)) &&
        check("Rosseland opacity", kappa_R(rho, e, mu, X, Z) / cm, k * (Z + 0.001) + scattering);
}
}

int hpx_main() {
    opts().problem = RADIATION_TEST;
    opts().radiation = true;
    opts().gravity = false;
    opts().eos = IDEAL;
    opts().n_fields = spc_i + 1;
    grid::set_fgamma(1.4);
    const bool ok = check_material(1., 1.) && check_material(2., 1.) && check_material(2., 4.);
    hpx::finalize();
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    return hpx::init(argc, argv);
}
