// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/config/export_definitions.hpp"
#include "octotiger/fmm_field.hpp"
#include "octotiger/geometry.hpp"

#include <array>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace octotiger::fmm::amr_gravity {

using cell_index = std::conditional_t<(G_N3 <= 65536), std::uint16_t, std::uint32_t>;
using child_weights = std::array<std::array<real, 4>, NCHILD>;

struct link {
    cell_index source; // Packed coarse cell or group of eight fine cells.
    cell_index weight;
};

struct rows {
    std::vector<std::uint32_t> offsets;
    std::vector<link, boost::noinit_adaptor<std::allocator<link>>> links;
};

struct plan {
    std::vector<cell_index> coarse_cells, fine_cells;
    rows coarse, fine; // One row per coarse target, or per group of fine targets.
};

// Direction points from the coarse leaf to the fine block's parent. Fine-cell
// packing keeps each set of eight siblings together, with x the low octant bit.
OCTOTIGER_EXPORT const plan& get_plan(geo::direction dir, geo::octant child);
OCTOTIGER_EXPORT const std::vector<child_weights>& get_weights();
OCTOTIGER_EXPORT void apply(const plan& pairs, bool target_is_fine,
    const real* source_masses, real coarse_dx, fmm_field<20>& local);

} // namespace octotiger::fmm::amr_gravity
