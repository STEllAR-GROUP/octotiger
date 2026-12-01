// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include <cmath>
#include <stdexcept>

namespace unitiger_convergence {

struct error_norms {
    double l1, l2, relative_l1, relative_l2;
};

struct norm_sums {
    double error_l1 = 0.0, error_squares = 0.0;
    double exact_l1 = 0.0, exact_squares = 0.0;

    void add(double error, double exact) {
        error_l1 += std::abs(error);
        error_squares += error * error;
        exact_l1 += std::abs(exact);
        exact_squares += exact * exact;
    }
    error_norms finish(double volume) const {
        if (!std::isfinite(error_l1) || !std::isfinite(error_squares) ||
                !std::isfinite(exact_l1) || !std::isfinite(exact_squares) || !(exact_l1 > 0.0) || !(exact_squares > 0.0)) {
            throw std::runtime_error("Invalid convergence error norm");
        }
        return {volume * error_l1, std::sqrt(volume * error_squares),
            error_l1 / exact_l1, std::sqrt(error_squares / exact_squares)};
    }
};

} // namespace unitiger_convergence
