// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include <cstdint>

namespace unitiger_riemann {

enum class solver { hllc, legacy, hllc_shock };
// Production evolves density from species and couples the separate potential
// flux in compute_dudt. Unitiger evolves density and total energy directly.
enum class energy_flux { gas_only, gas_plus_potential };

// Both states share this specific potential at a physical quadrature point.
template<class T>
inline T face_potential(T left, T inverse_left_rho, T right, T inverse_right_rho) {
    return (T(0.5)*left)*inverse_left_rho + (T(0.5)*right)*inverse_right_rho;
}

struct fallback_counts {
    std::uint64_t hll = 0;
    std::uint64_t exact = 0;
};

constexpr const char* name(solver selected) {
    if (selected == solver::hllc_shock) return "hllc-shock";
    return selected == solver::hllc ? "hllc" : "legacy";
}

} // namespace unitiger_riemann
