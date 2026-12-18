// Distributed under the Boost Software License, Version 1.0.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "octotiger/common_kernel/amr_gravity.hpp"
#include "octotiger/options.hpp"

namespace {
using namespace octotiger::fmm::amr_gravity;

void require(bool test, char const * message) {
    if (!test) throw std::runtime_error(message);
}

int parent_index(int i) { return (i + INX) / 2 - INX / 2; }

real mass(int cell, bool fine) {
    return ((cell * (fine ? 313 : 89) + 27) % 73 - 35) / (fine ? 38.0 : 19.0);
}

void check(geo::direction dir, geo::octant oct, real theta) {
    auto const & p = get_plan(dir, oct);
    constexpr real dx = 0.75;
    std::vector<expansion> coarse(G_N3), fine(G_N3);
    std::vector<real> coarse_m, fine_m;
    coarse_m.reserve(p.coarse_cells.size());
    fine_m.reserve(p.fine_cells.size());
    for (auto cell : p.coarse_cells) {
        coarse_m.push_back(mass(cell, false));
    }
    for (auto cell : p.fine_cells) {
        fine_m.push_back(mass(cell, true));
    }
    apply(p, false, fine_m.data(), dx, coarse);
    apply(p, true, coarse_m.data(), dx, fine);

    std::vector<std::array<real, 4>> expected_coarse(G_N3), expected_fine(G_N3);
    size_t count = 0;
    int const extent = std::ceil(1.0 / theta);
    for (int x = 0; x < INX; ++x) {
        for (int y = 0; y < INX; ++y) {
            for (int z = 0; z < INX; ++z) {
                int const child[3] = {x, y, z};
                int parent[3];
                real fine_center[3];
                for (int d = 0; d < 3; ++d) {
                    int const start = (2 * dir[d] + oct[d]) * INX;
                    parent[d] = (start + 2 * INX + child[d]) / 2 - INX;
                    fine_center[d] = 0.5 * dx * (start + child[d] + 0.5);
                }
                for (int i = std::max(0, parent[0] - extent); i <= std::min(INX - 1, parent[0] + extent); ++i) {
                    for (int j = std::max(0, parent[1] - extent); j <= std::min(INX - 1, parent[1] + extent); ++j) {
                        for (int k = std::max(0, parent[2] - extent); k <= std::min(INX - 1, parent[2] + extent); ++k) {
                            int const t[3] = {i, j, k};
                            int parent_dist2 = 0, dist2 = 0;
                            real disp[3];
                            for (int d = 0; d < 3; ++d) {
                                int const a = t[d] - parent[d];
                                int const b = parent_index(t[d]) - parent_index(parent[d]);
                                dist2 += a * a;
                                parent_dist2 += b * b;
                                disp[d] = dx * (t[d] + 0.5) - fine_center[d];
                            }
                            if (dist2 == 0 || 1 / std::sqrt(double(dist2)) <= theta ||
                                    (parent_dist2 && 1 / std::sqrt(double(parent_dist2)) <= theta)) continue;
                            ++count;
                            auto const c = gindex(i, j, k), f = gindex(x, y, z);
                            real const r = std::hypot(disp[0], disp[1], disp[2]);
                            expected_coarse[c][0] -= mass(f, true) / r;
                            expected_fine[f][0] -= mass(c, false) / r;
                            for (int d = 0; d < 3; ++d) {
                                real const grad = disp[d] / (r * r * r);
                                expected_coarse[c][d + 1] += mass(f, true) * grad;
                                expected_fine[f][d + 1] -= mass(c, false) * grad;
                            }
                        }
                    }
                }
            }
        }
    }
    require(count == p.coarse.links.size() * NCHILD && count == p.fine.links.size() * NCHILD,
        "opened pair count differs from independent acceptance test");
    for (int i = 0; i < G_N3; ++i) {
        for (int d = 0; d < expansion::size(); ++d) {
            real const ref_c = d < 4 ? expected_coarse[i][d] : 0.0;
            real const ref_f = d < 4 ? expected_fine[i][d] : 0.0;
            require(std::abs(coarse[i][d] - ref_c) < 5e-13 * (1 + std::abs(ref_c)), "incorrect coarse target field");
            require(std::abs(fine[i][d] - ref_f) < 5e-13 * (1 + std::abs(ref_f)), "incorrect fine target field");
        }
    }
}
}

int main(int argc, char ** argv) {
    real const theta = argc > 1 ? std::atof(argv[1]) : 0.5;
    opts().theta = theta;
    try {
        for (auto d : geo::direction::full_set()) {
            for (auto oct : geo::octant::full_set()) {
                check(d, oct, theta);
            }
        }
    } catch (std::exception const & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
