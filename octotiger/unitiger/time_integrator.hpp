// Distributed under the Boost Software License, Version 1.0.
#pragma once

namespace unitiger_time {

enum class integrator { rk1 = 1, rk2, rk3, rk4 };

constexpr int ssp_coefficient(integrator method) {
    return method == integrator::rk4 ? 6 : 1;
}

constexpr double full_step_cfl(integrator method, double rk3_cfl) {
    return rk3_cfl * ssp_coefficient(method) / ssp_coefficient(integrator::rk3);
}

constexpr int stages(integrator method) {
    return method == integrator::rk4 ? 10 : static_cast<int>(method);
}

constexpr const char* name(integrator method) {
    return method == integrator::rk4 ? "rk4" : method == integrator::rk3 ? "rk3" :
           method == integrator::rk2 ? "rk2" : "rk1";
}

constexpr const char* description(integrator method) {
    return method == integrator::rk4 ? "10-stage SSPRK(10,4)" :
           method == integrator::rk3 ? "Shu-Osher TVD RK3" :
           method == integrator::rk2 ? "Shu-Osher TVD RK2" : "forward Euler";
}

struct stage_coefficients {
    double time_fraction; // Time at which to evaluate the stage RHS.
    double step_fraction; // Forward Euler increment relative to the full timestep.
    double beta;          // Weight of the Euler state in the new stage.
    bool checkpoint;

    constexpr double update(double& saved, double euler) const {
        if (beta == 1.0) return euler;
        const double next = (1.0 - beta)*saved + beta*euler;
        // After the fifth RK4 increment, keep this convex combination for the
        // final blend, reusing the register that held the start-of-step state.
        if (checkpoint) saved = 0.1*saved + 0.9*euler;
        return next;
    }
};

constexpr stage_coefficients coefficients(integrator method, int stage) {
    if (method == integrator::rk4) {
        const double c = (stage < 5 ? stage : stage-3)/6.0;
        const double beta = stage == 4 ? 0.4 : stage == 9 ? 0.6 : 1.0;
        return {c, 1.0/ssp_coefficient(method), beta, stage == 4};
    }
    const double c = stage == 0 ? 0.0 : stage == 1 ? 1.0 : 0.5;
    const double beta = stage == 0 ? 1.0 : method == integrator::rk2 ? 0.5 :
                        stage == 1 ? 0.25 : 2.0/3.0;
    return {c, 1.0, beta, false};
}

} // namespace unitiger_time
