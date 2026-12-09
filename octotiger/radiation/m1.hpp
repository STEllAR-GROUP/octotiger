// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#pragma once

#include <cmath>

#include "octotiger/cuda_util/cuda_global_def.hpp"

namespace octotiger::radiation {

struct m1_coefficients {
    double isotropic;
    double directed;
};

// Levermore (1984). In terms of f = F/(cE), D_ij = a delta_ij + b f_i f_j.
// This form also gives the isotropic limit without normalizing a zero vector.
CUDA_GLOBAL_METHOD inline m1_coefficients m1_eddington(double f2) {
    const double s = std::sqrt(4.0 - 3.0 * f2);
    return {(s - 1.0) / 3.0, 3.0 / (2.0 + s)};
}

} // namespace octotiger::radiation
