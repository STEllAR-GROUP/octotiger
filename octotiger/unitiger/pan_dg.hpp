// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/unitiger/pan_dg_config.hpp"

#include "octotiger/unitiger/pan_dg_numerics.hpp"
#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>

namespace octotiger::pan_dg {
// SoA storage: ((field * modes + mode) * n^3 + (x*n + y)*n + z).
inline std::size_t cell_count(int n) {
    if (n < 1 || std::size_t(n) > (std::numeric_limits<std::size_t>::max()
            / (fields*modes*sizeof(double))) / std::size_t(n) / std::size_t(n))
        throw std::invalid_argument("invalid DG grid size");
    return std::size_t(n)*n*n;
}
inline auto allocate_field(std::size_t count) {
    std::unique_ptr<double[]> data(new double[count]);
#ifndef NDEBUG
    std::fill_n(data.get(), count, std::numeric_limits<double>::signaling_NaN());
#endif
    return data;
}
// Evolve arbitrary projected Euler data on a uniform periodic Cartesian mesh.
// The optional analytic boundary supplies exterior traces for the entropy-wave test.
// If the stage filter rejects a step, state contains the last completed step.
double advance_simd(double* state, int n, double dx, double gamma, double dt,
        int steps, int threads, bool analytic_boundary = false, bool oe = false);
double advance_simd(double* state, int n, double dx, double gamma, double dt,
        int steps, int threads, bool analytic_boundary, const evolution_options& options);
int run(int argc, char** argv);
}
