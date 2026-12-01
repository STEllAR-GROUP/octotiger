// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/sod_reference.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace unitiger_contact {

constexpr double velocity = 0.5;
constexpr double pressure = 1.0;
constexpr double amplitude = 0.1;

namespace detail {

inline double width(double lo, double hi, double t) {
    const double dx = hi-lo;
    if (!(dx > 0 && std::isfinite(dx) && t >= 0 && std::isfinite(t)))
        throw std::invalid_argument("Invalid contact reference cell or time");
    return dx;
}

constexpr unitiger_sod::state conserved(double rho) {
    const double momentum = rho*velocity;
    return {rho, momentum, 2.5*pressure + 0.5*velocity*momentum};
}

} // namespace detail

inline unitiger_sod::state discontinuity_average(double lo, double hi, double t) {
    const double dx = detail::width(lo, hi, t);
    const double left_fraction = std::clamp((velocity*t-lo)/dx, 0.0, 1.0);
    return detail::conserved(0.5 + 0.5*left_fraction);
}

inline unitiger_sod::state wave_average(double lo, double hi, double t) {
    constexpr double pi = 3.14159265358979323846;
    const double dx = detail::width(lo, hi, t);
    const double phase = 2*pi*((lo+0.5*dx) - velocity*t);
    // The cell average of a unit-wavelength sine includes sinc(pi*dx).
    const double attenuation = std::sin(pi*dx)/(pi*dx);
    return detail::conserved(1.0 + amplitude*attenuation*std::sin(phase));
}

} // namespace unitiger_contact
