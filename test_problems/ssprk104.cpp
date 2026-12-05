// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/ssprk104.hpp"
#include <cmath>
#include <iostream>

namespace rk = hydro_scheme::ssprk104;

int main() {
    // An autonomous clock with t' = 1 gives the time of each intermediate
    // solution. Hydro uses these abscissae for its time-dependent boundaries.
    double clock = 0., saved = clock;
    for (int stage = 0; stage < 10; ++stage) {
        rk::with_stage(stage, [&](auto combine) { clock = combine(saved, clock, 1.); });
        if (!(std::abs(clock - rk::time_fraction(stage + 1)) < 1.e-14)) return 1;
    }
    if (rk::time_fraction(0) != 0. || rk::time_fraction(10) != 1.) return 1;

    // u' = u^2 + exp(t) - exp(2t), u(0) = 1 has the exact solution exp(t).
    // Both the nonlinear stage state and its evaluation time affect the error.
    double previous = 0.;
    for (int steps : {8, 16, 32, 64}) {
        const double dt = 1. / steps;
        double u = 1.;
        for (int i = 0; i < steps; ++i) {
            saved = u;
            for (int stage = 0; stage < 10; ++stage) {
                const double t = (i + rk::time_fraction(stage))*dt;
                const double rhs = u*u + std::exp(t) - std::exp(2*t);
                rk::with_stage(stage, [&](auto combine) { u = combine(saved, u, dt*rhs); });
            }
        }
        const double error = std::abs(u - std::exp(1.));
        if (!(error > 0.) || !std::isfinite(error)) return 1;
        std::cout << "steps " << steps << ", error " << error;
        if (previous > 0.) {
            const double order = std::log2(previous / error);
            std::cout << ", order " << order;
            if (!(order > 3.8 && order < 4.2)) return 1;
        }
        std::cout << '\n';
        previous = error;
    }
}
