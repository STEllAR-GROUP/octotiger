// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/grid.hpp"
#include "octotiger/unitiger/weno_halo.hpp"

#include <array>
#include <bitset>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
using cell = std::array<int,3>;
bool owned(cell p) {
    return std::all_of(p.begin(),p.end(),[](int x) { return x >= 0 && x < INX; });
}
int index(cell p) {
    const int bw = grid::configured_ghost_width(), n = INX+2*bw;
    return ((p[0]+bw)*n+p[1]+bw)*n+p[2]+bw;
}

// Enumerate both donors' complete stencil at every physical flux face.
// This reference uses signed stencil offsets, independently of the packet masks.
std::bitset<H_N3> reference(int order, bool shock) {
    std::bitset<H_N3> halo;
    for (int d = 0; d < 3; ++d)
        for (int i = 0; i < INX+(d==0); ++i) for (int j = 0; j < INX+(d==1); ++j)
            for (int k = 0; k < INX+(d==2); ++k) for (int side : {-1,0}) {
                cell donor{i,j,k};
                donor[d] += side;
                const auto add = [&](cell p) { if (!owned(p)) halo.set(index(p)); };
                add(donor);
                for (int axis = 0; axis < 3; ++axis) for (int sign : {-1,1}) {
                    if (order >= 3 || (order == 2 && d == axis) || (shock && d != axis)) {
                        auto p = donor;
                        p[axis] += sign;
                        add(p);
                        if (order == 4) { p[axis] += sign; add(p); }
                    }
                }
                if (order >= 3) for (int x = -1; x <= 1; ++x) for (int y = -1; y <= 1; ++y)
                    for (int z = -1; z <= 1; ++z)
                        if (order == 4 || (x && y && z)) add({donor[0]+x,donor[1]+y,donor[2]+z});
            }
    return halo;
}
}

void check_weno_halo(const std::string& name) {
    const int order = name.back()-'0';
    const bool shock = opts().hydro_riemann == "hllc-shock";
    const auto expected = reference(order, shock);
    const int count = order==1 ? 6*INX*INX : order==2 ? 12*INX*INX :
        (order==3 ? 12 : 18)*INX*INX + 36*INX + 32;
    if (int(expected.count()) != count+(shock && order<3 ? 12*INX : 0)) throw std::runtime_error("WENO reference halo count");

    unitiger_reconstruction::halo_plan plan(unitiger_reconstruction::parse_scheme(name),INX,grid::configured_ghost_width(),shock);
    const auto src = grid::make(0.125,{0,0,0}), dst = grid::make(0.125,{0,0,0}), recv = grid::make(0.125,{0,0,0});
    grid& source=*src; grid& local=*dst; grid& remote=*recv;
    const int bw = order==1 ? 1 : order==4 ? 3 : 2;
    const int pitch=INX+2*bw, size=pitch*pitch*pitch;
    if (local.ghost_width()!=bw || local.hydro_pitch()!=pitch || local.hydro_size()!=size)
        throw std::runtime_error("Incorrect resident WENO grid shape");
    for (int f=0; f<opts().n_fields; ++f)
        if (source.get_field(f).size()!=size_t(size) || source.get_X()[0].size()!=size_t(size))
            throw std::runtime_error("Hydro allocation did not use the selected pitch");
    for (int f = 0; f < opts().n_fields; ++f) {
        auto& data = source.get_field(f);
        for (int pos = 0; pos < int(data.size()); ++pos) data[pos] = f*size+pos;
        std::fill(local.get_field(f).begin(),local.get_field(f).end(),-1);
        std::fill(remote.get_field(f).begin(),remote.get_field(f).end(),-1);
    }
    source.store();
    for (int f = 0; f < opts().n_fields; ++f)
        std::fill(source.get_field(f).begin(),source.get_field(f).end(),-2);
    source.restore();
    for (int f = 0; f < opts().n_fields; ++f)
        for (int pos = 0; pos < size; ++pos) {
            cell p{pos/(pitch*pitch)-bw,(pos/pitch)%pitch-bw,pos%pitch-bw};
            const double expected_value = owned(p) ? f*size+pos : -2;
            if (source.get_field(f)[pos] != expected_value)
                throw std::runtime_error("Restoring interior RK data wrote the wrong grid cell");
        }
    std::bitset<H_N3> visited;
    for (const auto dir : geo::direction::full_set()) {
        const auto data = source.get_hydro_boundary(dir.flip(),false);
        const auto& packet = plan[dir];
        if (data.size() != size_t(opts().n_fields)*packet.cells ||
                grid::has_same_level_hydro_boundary(dir,false) != !data.empty())
            throw std::runtime_error("WENO packet length");
        remote.set_hydro_boundary(data,dir,false);
        local.copy_hydro_boundary(source,dir,false);
        for (const auto span : packet.spans) for (int l=0; l<span.count; ++l) {
            int pos = span.first+l;
            if (visited.test(pos)) throw std::runtime_error("duplicate WENO halo cell");
            visited.set(pos);
            cell src{pos/(pitch*pitch)-bw-int(dir[0])*INX,
                     (pos/pitch)%pitch-bw-int(dir[1])*INX,
                     pos%pitch-bw-int(dir[2])*INX};
            if (!owned(src)) throw std::runtime_error("WENO halo source outside owned cells");
            for (int f=0; f<opts().n_fields; ++f)
                if (local.get_field(f)[pos] != source.get_field(f)[index(src)] ||
                        remote.get_field(f)[pos] != local.get_field(f)[pos])
                    throw std::runtime_error("WENO local/packed halo ordering");
        }
    }
    if (visited != expected) throw std::runtime_error("WENO halo stencil footprint");
    const auto poison = std::numeric_limits<double>::signaling_NaN();
    for (int f = 0; f < opts().n_fields; ++f) {
        auto& data = local.get_field(f);
        for (int pos = 0; pos < size; ++pos) {
            cell p{pos/(pitch*pitch)-bw,(pos/pitch)%pitch-bw,pos%pitch-bw};
            if (owned(p) || visited.test(pos)) {
                const double rho = 1 + 0.001*(p[0]+p[1]+p[2]);
                data[pos] = f==rho_i ? rho : f==egas_i ? 2.5 : f==tau_i ? 1 :
                    f>=spc_i ? rho/opts().n_species : 0;
            } else {
                if (data[pos] != -1 || remote.get_field(f)[pos] != -1)
                    throw std::runtime_error("WENO exchange wrote outside its halo");
                data[pos] = poison;
            }
        }
    }
    const auto step = local.compute_fluxes();
    if (!(step.a > 0 && std::isfinite(step.a))) throw std::runtime_error("poisoned WENO halo entered flux");
}
