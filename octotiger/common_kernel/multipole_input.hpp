// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/stf_multipole.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <type_traits>

namespace octotiger {
namespace fmm {
    template <class F>
    inline decltype(auto) with_multipole_layout(std::size_t planes, F&& launch) {
        if (planes == stf::component_count)
            return launch(std::integral_constant<std::size_t, stf::component_count>{});
        assert(planes == 20);
        return launch(std::integral_constant<std::size_t, 20>{});
    }

    inline void copy_multipole_rows(const multipole_field& source, std::size_t first,
        std::size_t count, real* destination, std::size_t stride) {
        for (std::size_t c = 0; c < source.components(); ++c)
            std::copy_n(source.component(c) + first, count, destination + c * stride);
    }
}
}
