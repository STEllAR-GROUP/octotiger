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
// One four-point face. The eight SIMD lanes carry left/right trace pairs
// during independent state evaluation, then four lanes form the face flux.
void hllc_face4_sides8(const double* left, const double* right, int nf, int dim,
        const std::array<std::array<double,4>,3>& point,
        const std::array<double,4>& face_speed, double* flux,
        std::array<double,4>& speed, fallback_counts* counts = nullptr);

// Two four-point faces sharing a normal axis. Coordinates and speeds use
// lanes 0..3 for the first face, 4..7 for the second. Each face retains its
// own field-major input and output buffers, requiring no staging copies.
void hllc_face8(const std::array<const double*,2>& left, const std::array<const double*,2>& right,
        int nf, int dim, const std::array<std::array<double,8>,3>& point,
        const std::array<double,8>& face_speed, const std::array<double*,2>& flux,
        std::array<double,8>& speed, fallback_counts* counts = nullptr);

} // namespace unitiger_riemann
