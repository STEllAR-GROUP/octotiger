// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/carbuncle.hpp"

#include <cstdio>
#include <initializer_list>
#include <stdexcept>

int main() {
    using unitiger_reconstruction::scheme;
    using unitiger_riemann::solver;
    constexpr double seed = unitiger_carbuncle::default_seed;
    constexpr auto rk = unitiger_time::integrator::rk3;
    for (const auto reconstruction : {scheme::weno3, scheme::weno4}) {
        const int axis = reconstruction == scheme::weno3 ? 0 : 1;
        const auto run = [&](solver method, double perturbation) {
            return unitiger_carbuncle::run(reconstruction, method, rk,
                unitiger_carbuncle::default_stop_time, axis, perturbation, false);
        };
        const auto original = run(solver::hllc, seed);
        const auto protected_shock = run(solver::hllc_shock, seed);
        const auto planar = run(solver::hllc_shock, 0);
        std::printf("CWENO%d, axis %d: alternating density and max transverse speed\n"
            "  HLLC %.8g %.8g\n  HLLC-shock %.8g %.8g\n  flat front %.8g %.8g\n",
            reconstruction == scheme::weno3 ? 3 : 4, axis,
            original.density, original.transverse_speed, protected_shock.density,
            protected_shock.transverse_speed, planar.density, planar.transverse_speed);
        if (!(original.density > 10*seed))
            throw std::runtime_error("Plain HLLC failed to reproduce odd/even shock growth");
        if (!(protected_shock.density < 0.05*seed))
            throw std::runtime_error("Transverse HLL failed to damp the alternating density mode");
        if (!(planar.density < 1e-10))
            throw std::runtime_error("Unperturbed front acquired an alternating density mode");
        if (!(protected_shock.transverse_speed < 0.5*original.transverse_speed && planar.transverse_speed < 3e-3))
            throw std::runtime_error("Transverse velocity exceeds the stationary shock tolerance");
    }
}
