// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#pragma once

#include "octotiger/defs.hpp"
#include "octotiger/real.hpp"

#include <array>
#include <vector>

namespace octotiger::radiation {
void source_batch(std::array<integer, 4> fields, integer offset, const std::vector<real>& rho,
    std::vector<real>& sx, std::vector<real>& sy, std::vector<real>& sz,
    std::vector<real>& egas, std::vector<real>& tau, real fgamma,
    std::vector<std::vector<real>>& U, const std::vector<real>& mmw,
    const std::vector<real>& X, const std::vector<real>& Z, real dt, real clightinv,
    bool predictor, bool use_tracer, real* scratch = nullptr);
} // namespace octotiger::radiation
