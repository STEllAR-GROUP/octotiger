//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include "octotiger/defs.hpp"

#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace octotiger {

namespace detail {

    constexpr uint64_t const_pow(uint64_t base, uint64_t exp) {
        return exp >= 1 ? base * const_pow(base, exp - 1) : 1;
    }
}

namespace fmm {

    // constants from defs.hpp in deobfuscated form
    constexpr uint64_t DIMENSION = NDIM;    // 3

    // number of expansions in each cell per direction
    constexpr int64_t INNER_CELLS_PER_DIRECTION = INX;    // 8

    // number of expansions in each cell (inner cells)
    constexpr uint64_t INNER_CELLS = detail::const_pow(INNER_CELLS_PER_DIRECTION, DIMENSION);


    constexpr uint64_t SOA_PADDING = 19;    // to prevent some of the 4k aliasing


    constexpr real THETA_FLOOR = OCTOTIGER_THETA_MINIMUM;

    // First integer squared separation in the far field. Resolve the nearest
    // shell with the original 1/sqrt(d2) <= theta rule, since squaring the
    // reciprocal of theta can round to the wrong side of an integer. Only
    // the host computes this cutoff, before entering any interaction loop.
    inline int opening_cutoff_squared(real theta) {
        const real inverse = 1.0 / theta;
        const int nearest = static_cast<int>(inverse * inverse + 0.5);
        if (nearest == 0) {
            return 1;
        }
        return nearest + (1.0 / std::sqrt(real(nearest)) > theta);
    }

    constexpr int STENCIL_WIDTH_HELPER = static_cast<int>(2.0 / THETA_FLOOR);
    constexpr int STENCIL_WIDTH = (STENCIL_WIDTH_HELPER % 2 == 0) ? STENCIL_WIDTH_HELPER + 1 : STENCIL_WIDTH_HELPER;

    constexpr uint64_t STENCIL_SIZE = 1074; //obsolete
    constexpr uint64_t STENCIL_BLOCKING = 16;
    constexpr int STENCIL_INX = 2 * STENCIL_WIDTH + 1;
    constexpr int STENCIL_MIN = -STENCIL_WIDTH;
    constexpr int STENCIL_MAX = STENCIL_WIDTH;
    constexpr int FULL_STENCIL_SIZE = STENCIL_INX * STENCIL_INX * STENCIL_INX;
    static_assert(STENCIL_WIDTH < INX, "Chosen subgrid size too small for chosen OCTOTIGER_THETA_MINIMUM");

    constexpr uint64_t INNER_CELLS_PADDING_DEPTH = INX;
    constexpr uint64_t PADDING_OFFSET = INNER_CELLS_PADDING_DEPTH - STENCIL_MAX;

    constexpr uint64_t PADDED_STRIDE = INNER_CELLS_PER_DIRECTION + 2 * (STENCIL_MAX);

    constexpr uint64_t ENTRIES = PADDED_STRIDE * PADDED_STRIDE * PADDED_STRIDE;

    constexpr uint64_t EXPANSION_COUNT_PADDED = detail::const_pow(PADDED_STRIDE, DIMENSION);
    constexpr uint64_t EXPANSION_COUNT_NOT_PADDED = INNER_CELLS;

//constexpr uint64_t STENCIL_SIZE = 982;
    constexpr size_t NUMBER_LOCAL_MONOPOLE_VALUES = 1 * (ENTRIES);
    constexpr size_t NUMBER_LOCAL_EXPANSION_VALUES = 20 * (ENTRIES + SOA_PADDING);
    constexpr size_t NUMBER_MASS_VALUES = 3 * (ENTRIES + SOA_PADDING);
    constexpr size_t NUMBER_POT_EXPANSIONS = 20 * (INNER_CELLS + SOA_PADDING);
    constexpr size_t NUMBER_POT_EXPANSIONS_SMALL = 4 * (INNER_CELLS + SOA_PADDING);
    constexpr size_t NUMBER_ANG_CORRECTIONS = 3 * (INNER_CELLS + SOA_PADDING);
    constexpr size_t NUMBER_FACTORS = 20;

    constexpr int NUMBER_P2P_BLOCKS = STENCIL_MAX - STENCIL_MIN + 1;
    constexpr int NUMBER_MULTIPOLE_BLOCKS = STENCIL_MAX - STENCIL_MIN + 1;
    // Number of tasks when using the Kokkos HPX backend for multipoles
    // Allowed values 1 4 8 64
    constexpr int NUMBER_MULTIPOLE_TASKS = OCTOTIGER_KOKKOS_MULTIPOLE_TASKS;
    // constexpr sqrt of NUMBER_MULTIPOLE_TASKS
    constexpr int NUMBER_MULTIPOLE_TASKS_X = (NUMBER_MULTIPOLE_TASKS == 1) ? 1 : 
      ((NUMBER_MULTIPOLE_TASKS == 4) ? 2 :
      ((NUMBER_MULTIPOLE_TASKS == 16) ? 4 : 8));
    constexpr int NUMBER_MULTIPOLE_TASKS_Y = NUMBER_MULTIPOLE_TASKS_X;

    // Number of tasks when using the Kokkos HPX backend for monopoles
    // Allowed values 1 4 8 64
    constexpr int NUMBER_MONOPOLE_TASKS = OCTOTIGER_KOKKOS_MONOPOLE_TASKS;
    // constexpr sqrt of NUMBER_MONOPOLE_TASKS
    constexpr int NUMBER_MONOPOLE_TASKS_X = (NUMBER_MONOPOLE_TASKS == 1) ? 1 : 
      ((NUMBER_MONOPOLE_TASKS == 4) ? 2 :
      ((NUMBER_MONOPOLE_TASKS == 16) ? 4 : 8));
    constexpr int NUMBER_MONOPOLE_TASKS_Y = NUMBER_MONOPOLE_TASKS_X;


    constexpr uint64_t P2P_CHUNKSIZE = 128;
    constexpr uint64_t P2P_CHUNK_STENCIL_SIZE = P2P_CHUNKSIZE + 1;
    constexpr uint64_t P2P_PADDED_STENCIL_SIZE = STENCIL_SIZE + P2P_CHUNK_STENCIL_SIZE - STENCIL_SIZE % P2P_CHUNK_STENCIL_SIZE;

}    // namespace fmm
}    // namespace octotiger
