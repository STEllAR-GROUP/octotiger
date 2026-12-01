// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/config/export_definitions.hpp"

#include <stdexcept>
#include <string>

namespace unitiger_reconstruction {

enum class hllc_layout { faces, sides, automatic, face4 };

struct simd_options {
    int width;
    hllc_layout layout;

    constexpr simd_options(int lanes = 0, hllc_layout packing = hllc_layout::automatic)
        : width(lanes), layout(packing) {}
};

enum class scheme { weno3, legacy, weno2, weno1, weno4 };

constexpr const char* name(scheme selected) {
    switch (selected) {
    case scheme::weno4: return "weno4";
    case scheme::weno3: return "weno3";
    case scheme::weno2: return "weno2";
    case scheme::weno1: return "weno1";
    case scheme::legacy: return "legacy";
    }
    return "unknown";
}

inline scheme parse_scheme(const std::string& value) {
    for (auto selected : {scheme::weno1, scheme::weno2, scheme::weno3, scheme::weno4, scheme::legacy})
        if (value == name(selected)) return selected;
    throw std::invalid_argument("Unknown reconstruction: " + value + " (use weno4, weno3, weno2, weno1 or legacy)");
}

constexpr const char* name(hllc_layout layout) {
    switch (layout) {
    case hllc_layout::face4: return "face4";
    case hllc_layout::faces: return "faces";
    case hllc_layout::sides: return "sides";
    case hllc_layout::automatic: return "auto";
    }
    return "unknown";
}

inline hllc_layout parse_layout(const std::string& value) {
    if (value == "face4") return hllc_layout::face4;
    if (value == "auto") return hllc_layout::automatic;
    if (value == "faces") return hllc_layout::faces;
    if (value == "sides") return hllc_layout::sides;
    throw std::invalid_argument("HLLC layout must be auto, face4, faces or sides");
}

// Resolve with the ISA used to compile the flux kernels.
OCTOTIGER_LIBRARY_EXPORT simd_options resolve_simd(scheme reconstruction, int width, hllc_layout layout);

} // namespace unitiger_reconstruction
