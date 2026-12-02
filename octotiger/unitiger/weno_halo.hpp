// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/weno_stencil.hpp"

#include <array>
#include <vector>
#include <memory>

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

    halo_plan(scheme method, int n, int bw, bool shock_sensor = false, bool missing_energy = false, unsigned trace_faces = 0) {
        const auto stencil = trace_faces ? weno_amr::stencil(method) : std::vector<weno_amr::point>{};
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
            bool reconstructed = outside && (outside == 1 ? depth_sum <= face_depth :
                sensor_edge || (diagonals && depth_sum <= outside+1));
            if (trace_faces && reconstructed && !sensor_edge) {
                // A ghost value is needed by an owned donor, or by the first
                // exterior donor on a face that has no incoming trace.
                reconstructed=false;
                for (const auto& off : stencil) {
                    unsigned donor_faces=0;
                    bool too_far=false;
                    for (int d=0; d<3; ++d) {
                        const int donor=pos[d]-off[d];
                        if (donor < -1 || donor > n) {too_far=true; break;}
                        if (donor == -1 || donor == n) donor_faces |= 1u<<(2*d+(donor==n));
                    }
                    if (!too_far && !(donor_faces & (donor_faces-1)) && !(donor_faces & trace_faces)) {
                        reconstructed=true;
                        break;
                    }
                }
            }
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
// Only the signs incident on a particular direction affect its spans. Keep
// each distinct face/edge/corner variant once, regardless of the block count.
class halo_catalog {
    halo_plan full;
    using variants=std::array<std::array<halo_direction,27>,7>;
    std::unique_ptr<variants> shorter;
public:
    halo_catalog(scheme method,int n,int bw,bool shock,bool exchange_traces)
      : full(method,n,bw,shock) {
        if (!exchange_traces || method==scheme::weno1) return;
        shorter=std::make_unique<variants>();
        for (unsigned axes=1;axes<8;++axes) {
            unsigned mask=0;
            for (int d=0;d<3;++d) if (axes&(1u<<d)) mask |= 3u<<(2*d);
            halo_plan candidate(method,n,bw,shock,false,mask);
            for (int z=-1;z<=1;++z) for (int y=-1;y<=1;++y) for (int x=-1;x<=1;++x) {
                const unsigned incident=(x!=0)+2*(y!=0)+4*(z!=0);
                if ((incident&axes)!=axes) continue;
                auto key=halo_plan::key(x,y,z);
                (*shorter)[axes-1][key]=std::move(candidate.directions[key]);
            }
        }
    }
    template<class Direction>
    const halo_direction& packet(const Direction& dir,unsigned faces) const {
        if (faces && shorter) {
            unsigned axes=0;
            for (int d=0;d<3;++d)
                if (dir[d] && (faces & (1u<<(2*d+(dir[d]>0))))) axes |= 1u<<d;
            if (axes) return (*shorter)[axes-1][halo_plan::key(dir[0],dir[1],dir[2])];
        }
        return full[dir];
    }
};
} // namespace unitiger_reconstruction
