// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/fmm_field.hpp"
#include "octotiger/config/export_definitions.hpp"
#include <array>
#include <cstdint>
#include <vector>
namespace octotiger::fmm::quartic {
struct adjacency {
    std::vector<std::uint32_t> offsets;
    std::vector<std::uint16_t, boost::noinit_adaptor<std::allocator<std::uint16_t>>> sources;
};
struct input {
    const adjacency* pairs;
    std::uint32_t first;
    bool point;
};
OCTOTIGER_EXPORT void solve(const input* blocks, unsigned count, bool point, bool correct, bool root,
    const fmm_field<1>& sources, fmm_field<1>& output);
}
