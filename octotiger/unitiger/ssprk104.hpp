// Distributed under the Boost Software License, Version 1.0.
#pragma once

namespace hydro_scheme::ssprk104 {

inline constexpr int stages = 10;
// Each forward-Euler substep advances dt / ssp_coefficient.
inline constexpr double ssp_coefficient = 6.;

// RHS abscissae followed by the end time, for stage sources and ghost cells.
inline constexpr double time_fraction(int stage) {
    constexpr double times[] = {0., 1./6, 1./3, 1./2, 2./3, 1./3, 1./2, 2./3, 5./6, 1., 1.};
    return times[stage];
}

// Ketcheson's SSPRK(10,4), using the evolving state and a saved register
// initially containing U_n. Select the register update outside the cell loop.
template<class Apply>
inline void with_stage(int stage, Apply apply) {
    if (stage == 4) {
        apply([](double& saved, double current, double dt_rhs) {
            const double fifth = current + (1. / ssp_coefficient) * dt_rhs;
            const double difference = fifth - saved;
            const double restart = saved + (2./5) * difference;
            // The final convex blend uses 2/5 of this saved register.
            saved += (9./10) * difference;
            return restart;
        });
    } else if (stage == stages - 1) {
        apply([](double saved, double current, double dt_rhs) {
            const double tenth = current + (1. / ssp_coefficient) * dt_rhs;
            return saved + (3./5) * (tenth - saved);
        });
    } else {
        apply([](double, double current, double dt_rhs) {
            return current + (1. / ssp_coefficient) * dt_rhs;
        });
    }
}

} // namespace hydro_scheme::ssprk104
