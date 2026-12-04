#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <type_traits>

namespace octotiger::multigrid::detail {
using Real = double;
inline constexpr int PNX = OCTOTIGER_GRIDDIM + 2;
static_assert(OCTOTIGER_GRIDDIM >= 2 && OCTOTIGER_GRIDDIM % 2 == 0,
    "Multigrid requires a positive, even block width");

// Allocate without touching the pages in Release. Poison fresh fields in Debug.
template <class T>
void poison_numeric(T* data, std::size_t count) {
#ifndef NDEBUG
    if constexpr (std::is_floating_point_v<T>) {
        std::fill_n(data, count, std::numeric_limits<T>::signaling_NaN());
    } else if constexpr (std::is_same_v<T, bool>) {
        std::fill_n(data, count, true);
    } else {
        static_assert(std::is_integral_v<T>);
        std::memset(data, 0xff, sizeof(T) * count);
    }
#else
    (void)data;
    (void)count;
#endif
}
template <class T>
T* allocate_numeric(std::size_t count) {
    auto* data = new T[count];
    poison_numeric(data, count);
    return data;
}
}
