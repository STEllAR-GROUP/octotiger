// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/weno_halo.hpp"
#include "octotiger/unitiger/weno_wall.hpp"
#include "octotiger/unitiger/weno_transfer_plan.hpp"

#include <map>
#include <set>
#include <stdexcept>

namespace {
using namespace weno_amr;
using unitiger_reconstruction::scheme;
struct counts { int children, coarse, selected_children, selected_coarse; };

counts seven_peers(scheme mode, int peer_mask) {
    constexpr int n=8;
    const int bw=mode==scheme::weno1 ? 1 : mode==scheme::weno4 ? 3 : 2;
    const int pitch=n+2*bw;
    const unitiger_reconstruction::halo_plan plan(mode,n,bw);
    std::map<point,std::set<point>> children;
    for (const auto& dir : plan.directions) for (auto span : dir.spans) {
        for (int i=span.first; i<span.first+span.count; ++i) {
            const point f{i/(pitch*pitch)-bw,(i/pitch)%pitch-bw,i%pitch-bw};
            const int peer=(f[0]<0)+2*(f[1]<0)+4*(f[2]<0);
            if (!peer || (peer_mask && peer!=peer_mask)) continue;
            children[{floor_div(f[0],2),floor_div(f[1],2),floor_div(f[2],2)}].insert(f);
        }
    }
    const auto offsets=stencil(mode);
    std::map<point,int> keys;
    std::vector<int> price;
    std::vector<parent_cost> parents;
    counts result{};
    for (const auto& [center,dest] : children) {
        parents.push_back({int(dest.size()),{}});
        result.children+=dest.size();
        for (const auto& d : offsets) {
            point c{center[0]+d[0],center[1]+d[1],center[2]+d[2]};
            auto [it,inserted]=keys.try_emplace(c,keys.size());
            if (inserted) {
                const bool resident=std::all_of(c.begin(),c.end(),[](int v){return v>=0 && v<4;});
                price.push_back(!resident);
                result.coarse+=!resident;
            }
            parents.back().inputs.push_back(it->second);
        }
    }
    auto receiver=receiver_parents(parents,price);
    std::set<int> coarse;
    for (std::size_t i=0;i<parents.size();++i) {
        if (receiver[i]) coarse.insert(parents[i].inputs.begin(),parents[i].inputs.end());
        else result.selected_children+=parents[i].children_cost;
    }
    for (int i : coarse) result.selected_coarse+=price[i];
    return result;
}
}

int main() {
    using unitiger_reconstruction::wall_energy;
    using unitiger_reconstruction::wall_momentum;
    for (const bool reflect : {false,true}) for (const bool inflow : {false,true}) {
        for (const int sign : {-1,1}) for (const double before : {-3.,0.,2.5}) {
            const double wall=0.5, rho=2., eint=1.5, e=eint+0.5*before*before/rho;
            const double after=wall_momentum(before,wall,sign,reflect,inflow);
            const double reference=reflect ? 2*wall-before : (inflow || sign*before>=sign*wall) ? before : wall;
            if (after!=reference || wall_energy(e,rho,before,after)!=eint+0.5*after*after/rho)
                throw std::runtime_error("Incorrect projected physical energy");
        }
    }
    const scheme modes[]={scheme::weno1,scheme::weno2,scheme::weno3,scheme::weno4};
    const counts all[]={{192,48,0,48},{384,132,0,132},{628,347,0,347},{820,557,12,539}};
    const int children[][3]={{64,0,0},{128,0,0},{180,28,4},{244,28,4}};
    const int inputs[][3]={{16,0,0},{48,0,0},{127,51,14},{220,81,32}};
    for (int i=0;i<4;++i) {
        for (bool shock : {false,true}) {
            const int bw=i==0 ? 1 : i==3 ? 3 : 2;
            const unitiger_reconstruction::halo_plan rhs(modes[i],8,bw,shock);
            const unitiger_reconstruction::halo_plan extra(modes[i],8,bw,shock,true);
            int count=0;
            for (int dir=0;dir<27;++dir) {
                count+=extra.directions[dir].cells;
                const int pitch=8+2*bw;
                const auto distances=[&](int cell) {
                    std::array<int,3> v{cell/(pitch*pitch)-bw,(cell/pitch)%pitch-bw,cell%pitch-bw};
                    for (int& d : v) d=std::max({0,-d,d-7});
                    return v;
                };
                std::set<int> cells;
                for (auto span : rhs.directions[dir].spans)
                    for (int n=0;n<span.count;++n) cells.insert(span.first+n);
                for (auto span : extra.directions[dir].spans) for (int n=0;n<span.count;++n) {
                    const int c=span.first+n;
                    const auto d=distances(c);
                    if (!cells.insert(c).second || *std::max_element(d.begin(),d.end())!=1)
                        throw std::runtime_error("Final energy halo duplicated a solved cell or reached too far");
                }
            }
            if (count!=(i<2 ? (shock ? 8 : 104) : 0))
                throw std::runtime_error("Wrong scalar final-stage halo");
        }
        const auto r=seven_peers(modes[i],0);
        if (r.children!=all[i].children || r.coarse!=all[i].coarse ||
                r.selected_children!=all[i].selected_children || r.selected_coarse!=all[i].selected_coarse)
            throw std::runtime_error("Incorrect seven-peer shared-input min cut");
        for (int d=0;d<3;++d) {
            const auto isolated=seven_peers(modes[i],(1<<(d+1))-1);
            if (isolated.children!=children[i][d] || isolated.coarse!=inputs[i][d])
                throw std::runtime_error("Incorrect face/edge/corner donor union");
        }
    }
}
