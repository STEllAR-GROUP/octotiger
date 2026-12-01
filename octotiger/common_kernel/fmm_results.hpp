#pragma once

#include "octotiger/fmm_field.hpp"

#include <algorithm>
#include <cstddef>

namespace octotiger {
namespace fmm {
    // A leaf stencil produces four of the twenty local expansion components.
    template <bool Add, std::size_t Components, std::size_t N>
    void store_fmm_results(fmm_field<N>& target, const real* values, std::size_t stride) {
        static_assert(Components <= N);
        for (std::size_t c = 0; c < Components; ++c) {
            real* dest = target.component(c);
            const real* source = values + c * stride;
            if constexpr (Add) {
                for (std::size_t i = 0; i < target.size(); ++i)
                    dest[i] += source[i];
            } else {
                std::copy_n(source, target.size(), dest);
            }
        }
    }
}
}
