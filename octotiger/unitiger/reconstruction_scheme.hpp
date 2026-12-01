// Distributed under the Boost Software License, Version 1.0.
#pragma once

namespace unitiger_reconstruction {

enum class hllc_layout { faces, sides };

struct simd_options {
    int width;
    hllc_layout layout;

    constexpr simd_options(int lanes = 4, hllc_layout packing = hllc_layout::faces)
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

} // namespace unitiger_reconstruction
