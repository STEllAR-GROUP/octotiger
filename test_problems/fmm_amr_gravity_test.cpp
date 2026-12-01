// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/common_kernel/amr_gravity.hpp"
#include "octotiger/options.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {
using namespace octotiger::fmm::amr_gravity;

void require(bool test, const char* message) {
    if (!test) throw std::runtime_error(message);
}

int parent_index(int i) { return (i + INX) / 2 - INX / 2; }

real mass(int cell, bool fine) {
    return ((cell * (fine ? 313 : 89) + 27) % 73 - 35) / (fine ? 38.0 : 19.0);
}

void check(geo::direction dir, geo::octant oct, real theta) {
    const auto& p = get_plan(dir, oct);
    constexpr real dx = 0.75;
    fmm_field<20> coarse(G_N3), fine(G_N3);
    coarse.fill(0);
    fine.fill(0);
    std::vector<real> coarse_m, fine_m;
    for (auto cell : p.coarse_cells) coarse_m.push_back(mass(cell, false));
    for (auto cell : p.fine_cells) fine_m.push_back(mass(cell, true));
    apply(p, false, fine_m.data(), dx, coarse);
    apply(p, true, coarse_m.data(), dx, fine);

    fmm_field<4> expected_coarse(G_N3), expected_fine(G_N3);
    expected_coarse.fill(0);
    expected_fine.fill(0);
    std::size_t count = 0;
    const int extent = std::ceil(1.0/theta);
    for (int x = 0; x < INX; ++x) {
        for (int y = 0; y < INX; ++y) {
            for (int z = 0; z < INX; ++z) {
                const int child[3] = {x, y, z};
                int parent[3];
                real fine_center[3];
                for (int d = 0; d < 3; ++d) {
                    const int start = (2*dir[d] + oct[d]) * INX;
                    parent[d] = (start + 2*INX + child[d])/2 - INX;
                    fine_center[d] = 0.5 * dx * (start + child[d] + 0.5);
                }
                for (int i = std::max(0,parent[0]-extent); i <= std::min(INX-1,parent[0]+extent); ++i)
                    for (int j = std::max(0,parent[1]-extent); j <= std::min(INX-1,parent[1]+extent); ++j)
                        for (int k = std::max(0,parent[2]-extent); k <= std::min(INX-1,parent[2]+extent); ++k) {
                            const int t[3] = {i,j,k};
                            int parent_dist2 = 0, dist2 = 0;
                            real disp[3];
                            for (int d = 0; d < 3; ++d) {
                                const int a = t[d]-parent[d];
                                const int b = parent_index(t[d])-parent_index(parent[d]);
                                dist2 += a*a;
                                parent_dist2 += b*b;
                                disp[d] = dx*(t[d]+0.5) - fine_center[d];
                            }
                            if (dist2 == 0 || 1/std::sqrt(double(dist2)) <= theta ||
                                    (parent_dist2 && 1/std::sqrt(double(parent_dist2)) <= theta)) continue;
                            ++count;
                            const auto c = gindex(i,j,k), f = gindex(x,y,z);
                            const real r = std::hypot(disp[0],disp[1],disp[2]);
                            expected_coarse(0,c) -= mass(f,true)/r;
                            expected_fine(0,f) -= mass(c,false)/r;
                            for (int d = 0; d < 3; ++d) {
                                const real grad = disp[d]/(r*r*r);
                                expected_coarse(d+1,c) += mass(f,true)*grad;
                                expected_fine(d+1,f) -= mass(c,false)*grad;
                            }
                        }
            }
        }
    }
    require(count == p.coarse.links.size()*NCHILD && count == p.fine.links.size()*NCHILD,
        "opened pair count differs from independent acceptance test");
    for (int d = 0; d < 20; ++d) {
        for (int i = 0; i < G_N3; ++i) {
            const real ref_c = d<4 ? expected_coarse(d,i) : 0.0;
            const real ref_f = d<4 ? expected_fine(d,i) : 0.0;
            require(std::abs(coarse(d,i)-ref_c) < 5e-13*(1+std::abs(ref_c)), "incorrect coarse target field");
            require(std::abs(fine(d,i)-ref_f) < 5e-13*(1+std::abs(ref_f)), "incorrect fine target field");
        }
    }
}
}

int main(int argc, char** argv) {
    const real theta = argc>1 ? std::atof(argv[1]) : 0.5;
    opts().theta = theta;
    try {
        for (auto d : geo::direction::full_set()) {
            for (auto oct : geo::octant::full_set()) check(d,oct,theta);
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
