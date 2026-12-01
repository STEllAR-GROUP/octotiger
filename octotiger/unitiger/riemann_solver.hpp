// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include <cstdint>

namespace unitiger_riemann {

enum class solver { hllc, legacy };
enum class energy_flux { gas_only, gas_plus_potential };

struct fallback_counts {
    std::uint64_t hll = 0;
    std::uint64_t exact = 0;
};

constexpr const char* name(solver selected) {
    return selected == solver::hllc ? "hllc" : "legacy";
}

} // namespace unitiger_riemann
