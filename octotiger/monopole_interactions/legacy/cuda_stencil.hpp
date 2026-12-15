// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#pragma once

#include "octotiger/common_kernel/interaction_constants.hpp"
#include "octotiger/cuda_util/cuda_global_def.hpp"

#include <stdexcept>

namespace octotiger { namespace fmm { namespace monopole_interactions {

    // The native kernels store one mask and four doubles per stencil entry
    // in constant memory. The 11^3 stencil fits in 64 KiB, the next (15^3) does
    // not. Keep the symbols small for builds targeting other backends.
    constexpr bool native_stencil_supported = FULL_STENCIL_SIZE <= 1331;
    constexpr int constant_stencil_size = native_stencil_supported ? FULL_STENCIL_SIZE : 1;

    inline void check_native_stencil_size() {
        if constexpr (!native_stencil_supported) {
            throw std::runtime_error("Stencil too large for native CUDA/HIP monopole kernels. "
                "Use a Kokkos kernel or increase OCTOTIGER_THETA_MINIMUM.");
        }
    }

    struct p2m_range {
        int begin;
        int end;
    };

    // Intersect the neighbor's packed interval with the target's stencil.
    // Keep the original packing origin for indexing the neighbor data.
    CUDA_GLOBAL_METHOD constexpr p2m_range p2m_stencil_range(
        int target, int direction, p2m_range packed) {
        const int center = target - direction * INX;
        const int first = center + STENCIL_MIN;
        const int last = center + STENCIL_MAX + 1;
        return {packed.begin > first ? packed.begin : first, packed.end < last ? packed.end : last};
    }

}}}
