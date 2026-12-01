// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace unitiger_convergence {

struct error_norms {
    double l1, l2, linf, relative_l1, relative_l2, relative_linf;
};

struct norm_sums {
    double error_l1 = 0.0, error_squares = 0.0, error_max = 0.0;
    double exact_l1 = 0.0, exact_squares = 0.0, exact_max = 0.0;

    void add(double error, double exact) {
        const double abs_error = std::abs(error);
        const double abs_exact = std::abs(exact);
        error_max = std::max(error_max, abs_error);
        exact_max = std::max(exact_max, abs_exact);
        error_l1 += abs_error;
        error_squares += error * error;
        exact_l1 += abs_exact;
        exact_squares += exact * exact;
    }
    error_norms finish(double volume) const {
        if (!std::isfinite(error_l1) || !std::isfinite(error_squares) ||
                !std::isfinite(exact_l1) || !std::isfinite(exact_squares) || !(exact_l1 > 0.0) || !(exact_squares > 0.0)) {
            throw std::runtime_error("Invalid convergence error norm");
        }
        return {volume * error_l1, std::sqrt(volume * error_squares), error_max,
            error_l1 / exact_l1, std::sqrt(error_squares / exact_squares), error_max / exact_max};
    }
};

} // namespace unitiger_convergence
