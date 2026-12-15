// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/monopole_interactions/legacy/cuda_stencil.hpp"

#include <iostream>

int main() {
    using namespace octotiger::fmm;
    using namespace octotiger::fmm::monopole_interactions;

    // The P2M loops are separable. Check every source/target pair on each
    // possible neighbor axis, including offsets that alias another flattened row.
    for (int direction = -1; direction <= 1; ++direction) {
        const int begin = direction < 0 ? INX - STENCIL_MAX : 0;
        const int end = direction > 0 ? STENCIL_MAX : INX;
        for (int target = 0; target < INX; ++target) {
            const auto range = p2m_stencil_range(target, direction, {begin, end});
            if (range.begin < begin || range.end > end) {
                std::cerr << "P2M source outside the packed neighbor\n";
                return 1;
            }
            for (int source = begin; source < end; ++source) {
                const int offset = source + direction * INX - target;
                const bool in_stencil = STENCIL_MIN <= offset && offset <= STENCIL_MAX;
                if ((range.begin <= source && source < range.end) != in_stencil) {
                    std::cerr << "Incorrect P2M range for direction " << direction
                              << ", target " << target << ", offset " << offset << '\n';
                    return 1;
                }
            }
        }
    }

    bool rejected = false;
    try {
        check_native_stencil_size();
    } catch (std::runtime_error const &) {
        rejected = true;
    }
    constexpr auto bytes = FULL_STENCIL_SIZE * (sizeof(bool) + 4 * sizeof(double));
    if (rejected != (bytes > 64 * 1024) ||
        (!rejected && constant_stencil_size != FULL_STENCIL_SIZE)) {
        std::cerr << "Incorrect native stencil capacity check for " << FULL_STENCIL_SIZE
                  << " entries\n";
        return 1;
    }
    return 0;
}
