// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/riemann_solver.hpp"

#include <array>

namespace unitiger_riemann {

// Field-major buffers: four contiguous quadrature values for each field.
// Coordinates use the same lane order. Each output speed is the maximum
// absolute Davis signal speed in the moving frame at that quadrature point.
void hllc_face4(const double* left, const double* right, int nf, int dim,
        const std::array<std::array<double,4>,3>& point,
        const std::array<double,4>& face_speed, double* flux,
        std::array<double,4>& speed, fallback_counts* counts = nullptr);

} // namespace unitiger_riemann
