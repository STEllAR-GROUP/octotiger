// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

#include <boost/core/noinit_adaptor.hpp>

#include "octotiger/config/export_definitions.hpp"
#include "octotiger/geometry.hpp"
#include "octotiger/taylor.hpp"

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
OCTOTIGER_EXPORT plan const &get_plan(geo::direction dir, geo::octant child);
OCTOTIGER_EXPORT std::vector<child_weights> const &get_weights();
OCTOTIGER_EXPORT void apply(plan const &pairs, bool target_is_fine, real const *source_masses, real coarse_dx,
                            std::vector<expansion> &local);

} // namespace octotiger::fmm::amr_gravity
