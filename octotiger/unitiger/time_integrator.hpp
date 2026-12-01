// Distributed under the Boost Software License, Version 1.0.
#pragma once

namespace unitiger_time {

enum class integrator { rk1 = 1, rk2, rk3 };

constexpr int stages(integrator method) {
    return static_cast<int>(method);
}

constexpr const char* name(integrator method) {
    return method == integrator::rk3 ? "rk3" : method == integrator::rk2 ? "rk2" : "rk1";
}

constexpr const char* description(integrator method) {
    return method == integrator::rk3 ? "Shu-Osher TVD RK3" :
           method == integrator::rk2 ? "Shu-Osher TVD RK2" : "forward Euler";
}

// Each stage blends U^n with one forward Euler step from the stage state.
// The first stage is pure Euler for all three methods.
constexpr double beta(integrator method, int stage) {
    if (stage == 0) return 1.0;
    if (method == integrator::rk2) return 0.5;
    return stage == 1 ? 0.25 : 2.0/3.0;
}

constexpr double time_fraction(int stage) {
    return stage == 0 ? 0.0 : stage == 1 ? 1.0 : 0.5;
}

} // namespace unitiger_time
