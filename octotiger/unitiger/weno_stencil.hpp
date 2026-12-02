// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/reconstruction_scheme.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <vector>

namespace weno_amr {
using point = std::array<int,3>;

inline std::vector<point> stencil(unitiger_reconstruction::scheme method) {
    using scheme = unitiger_reconstruction::scheme;
    std::vector<point> offsets{{0,0,0}};
    if (method == scheme::weno1) return offsets;
    for (int i=-2; i<=2; ++i) for (int j=-2; j<=2; ++j) for (int k=-2; k<=2; ++k) {
        const int nonzero = (i!=0)+(j!=0)+(k!=0);
        const int radius = std::max({std::abs(i),std::abs(j),std::abs(k)});
        if ((nonzero == 1 && radius == 1) ||
            (method == scheme::weno3 && nonzero == 3 && radius == 1) ||
            (method == scheme::weno4 && ((nonzero > 1 && radius == 1) || (nonzero == 1 && radius == 2))))
            offsets.push_back({i,j,k});
    }
    return offsets;
}

} // namespace weno_amr
