// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/device_math.hpp"
#include <cmath>
#include <limits>

namespace octotiger::pan_dg {
inline constexpr double wave_pi = 3.14159265358979323846;
inline constexpr double wave_velocity = 0.35;

inline bool wave_domain(int n, double dx) {
    return std::abs(n*dx-2.0) <= 4*std::numeric_limits<double>::epsilon();
}

// Same ideal-gas entropy wave as Octo-Tiger HYDRO_MMS on [-1,1]^3.
UNITIGER_HD inline void wave_state(double x, double y, double z, double t,
        double gamma, double* u) {
    const double rho = 1.0 + 0.2 * sin(wave_pi * (x+y+z-3*wave_velocity*t));
    u[0] = rho;
    u[1] = u[2] = u[3] = wave_velocity*rho;
    u[4] = 1.0/(gamma-1.0) + 1.5*wave_velocity*u[1];
}
}
