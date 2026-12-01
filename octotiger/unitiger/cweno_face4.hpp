// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/config/export_definitions.hpp"

#include "octotiger/unitiger/reconstruction_scheme.hpp"

#include <array>
#include <vector>

namespace unitiger_reconstruction {

// Four consecutive Gauss values per field on each of the six faces. Only
// ordinary scalar containers cross the configured-ISA kernel boundary.
OCTOTIGER_LIBRARY_EXPORT void reconstruct_face4(scheme reconstruction, const std::vector<std::vector<double>>& u,
        int cell, const std::array<int,3>& strides, double dx, double* traces);

// Reconstruct consecutive cells along the unit-stride axis. Each cell
// occupies its own 24 * field_count entries in the single-cell trace layout.
OCTOTIGER_LIBRARY_EXPORT void reconstruct_two_cells(scheme reconstruction, const std::vector<std::vector<double>>& u,
        int first, const std::array<int,3>& strides, double dx, double* traces);

OCTOTIGER_LIBRARY_EXPORT void reconstruct_four_cells(scheme reconstruction, const std::vector<std::vector<double>>& u,
        int first, const std::array<int,3>& strides, double dx, double* traces);

OCTOTIGER_LIBRARY_EXPORT void reconstruct_eight_cells(scheme reconstruction, const std::vector<std::vector<double>>& u,
        int first, const std::array<int,3>& strides, double dx, double* traces);

} // namespace unitiger_reconstruction
