// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/reconstruction_scheme.hpp"

#include <array>
#include <vector>

namespace unitiger_reconstruction {

// All indices use the existing padded hydro pitch. A single offset maps every
// destination span in a direction into the adjacent block's interior.
struct halo_span { int first, count; };
struct halo_direction {
    std::vector<halo_span> spans;
    int source_offset = 0;
    int cells = 0;
};
struct halo_plan {
    std::array<halo_direction,27> directions;

    static constexpr int key(int x, int y, int z) { return x + 3*y + 9*z + 13; }

    halo_plan(scheme method, int n, int bw, bool shock_sensor = false, bool missing_energy = false) {
        const int pitch = n + 2*bw;
        const int face_depth = method == scheme::weno1 ? 1 : method == scheme::weno4 ? 3 : 2;
        const bool diagonals = method == scheme::weno3 || method == scheme::weno4;
        for (int i = 0; i < pitch; ++i) for (int j = 0; j < pitch; ++j) for (int k = 0; k < pitch; ++k) {
            const std::array<int,3> pos{i-bw,j-bw,k-bw};
            std::array<int,3> dir;
            int outside = 0, depth_sum = 0;
            for (int d = 0; d < 3; ++d) {
                dir[d] = (pos[d] >= n) - (pos[d] < 0);
                if (dir[d]) {
                    ++outside;
                    depth_sum += dir[d] < 0 ? -pos[d] : pos[d]-n+1;
                }
            }
            // A diagonal stencil can protrude by one extra layer along
            // only the normal of the exterior cell supplying the face trace.
            // The optional shock sensor also reads one tangential neighbor
            // of either face donor. This adds only first-layer edge strips.
            const bool sensor_edge = shock_sensor && outside == 2 && depth_sum == 2;
            const bool reconstructed = outside && (outside == 1 ? depth_sum <= face_depth :
                sensor_edge || (diagonals && depth_sum <= outside+1));
            if (missing_energy ? reconstructed || !outside || depth_sum != outside : !reconstructed) continue;
            auto& packet = directions[key(dir[0],dir[1],dir[2])];
            packet.source_offset = -n*((dir[0]*pitch + dir[1])*pitch + dir[2]);
            const int dest = (i*pitch + j)*pitch + k;
            if (!packet.spans.empty() && packet.spans.back().first + packet.spans.back().count == dest)
                ++packet.spans.back().count;
            else
                packet.spans.push_back({dest,1});
            ++packet.cells;
        }
    }

    template<class Direction>
    const halo_direction& operator[](const Direction& dir) const {
        return directions[key(dir[0],dir[1],dir[2])];
    }
};
} // namespace unitiger_reconstruction
