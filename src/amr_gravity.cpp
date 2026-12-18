// Distributed under the Boost Software License, Version 1.0.
#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>

#include "octotiger/common_kernel/amr_gravity.hpp"
#include "octotiger/common_kernel/helper.hpp"
#include "octotiger/options.hpp"

namespace octotiger::fmm::amr_gravity {
namespace {

struct stencil {
    std::vector<std::array<int, 3>> displacements;
    std::vector<child_weights> weights;

    explicit stencil(real theta) {
        int const radius = std::min<int>(INX / 2, static_cast<int>(std::ceil(1.0 / theta)));
        for (int i = -radius; i <= radius; ++i) {
            for (int j = -radius; j <= radius; ++j) {
                for (int k = -radius; k <= radius; ++k) {
                    // The ordinary M2L shell already owns equality. Coarsening
                    // indices only reduces their separation, so a near pair
                    // here is necessarily near at its parent level as well.
                    if (!(i || j || k) || detail::reciprocal_distance(i, j, k, 0, 0, 0) <= theta) {
                        continue;
                    }
                    displacements.push_back({i, j, k});
                    child_weights w;
                    for (int c = 0; c < NCHILD; ++c) {
                        real const x = i + ((c & 1) ? -0.25 : 0.25);
                        real const y = j + ((c & 2) ? -0.25 : 0.25);
                        real const z = k + ((c & 4) ? -0.25 : 0.25);
                        real const inv_r = 1.0 / std::sqrt(x * x + y * y + z * z);
                        real const inv_r3 = inv_r * inv_r * inv_r;
                        w[c] = {-inv_r, x * inv_r3, y * inv_r3, z * inv_r3};
                    }
                    weights.push_back(w);
                }
            }
        }
    }
};

stencil const &near_stencil() {
    static stencil const result(opts().theta);
    return result;
}

plan make_plan(geo::direction dir, geo::octant child) {
    plan p;
    for (int d = 0; d < NDIM; ++d) {
        if ((dir[d] == 1 && child[d] == 1) || (dir[d] == -1 && child[d] == 0)) {
            return p;
        }
    }

    auto const &deltas = near_stencil().displacements;
    if (deltas.empty()) {
        return p;
    }
    constexpr int half = INX / 2;
    int const bx = dir[0] * INX + child[0] * half;
    int const by = dir[1] * INX + child[1] * half;
    int const bz = dir[2] * INX + child[2] * half;
    std::vector<std::uint32_t> counts(G_N3, 0);
    p.fine.offsets.push_back(0);
    for (int i = 0; i < half; ++i) {
        for (int j = 0; j < half; ++j) {
            for (int k = 0; k < half; ++k) {
                for (size_t n = 0; n < deltas.size(); ++n) {
                    auto const &delta = deltas[n];
                    int const x = bx + i + delta[0], y = by + j + delta[1], z = bz + k + delta[2];
                    if (x < 0 || x >= INX || y < 0 || y >= INX || z < 0 || z >= INX) {
                        continue;
                    }
                    auto const coarse_cell = cell_index(gindex(x, y, z));
                    ++counts[coarse_cell];
                    p.fine.links.push_back({coarse_cell, cell_index(n)});
                }
                if (p.fine.links.size() == p.fine.offsets.back()) {
                    continue;
                }
                p.fine.offsets.push_back(p.fine.links.size());
                for (int c = 0; c < NCHILD; ++c) {
                    p.fine_cells.push_back(gindex(2 * i + (c & 1), 2 * j + ((c >> 1) & 1), 2 * k + (c >> 2)));
                }
            }
        }
    }

    p.coarse.offsets.push_back(0);
    for (size_t cell = 0; cell < counts.size(); ++cell) {
        if (counts[cell] == 0) {
            continue;
        }
        p.coarse.offsets.push_back(p.coarse.offsets.back() + counts[cell]);
        counts[cell] = p.coarse_cells.size(); // now maps grid cells to packed rows
        p.coarse_cells.push_back(cell);
    }
    // Transpose the fine rows once. Both evaluations use precisely the same
    // coefficients for each cell pair, including all edge and corner neighbors.
    auto cursor = p.coarse.offsets;
    p.coarse.links.resize(p.fine.links.size());
#ifndef NDEBUG
    constexpr auto unset = std::numeric_limits<cell_index>::max();
    std::fill(p.coarse.links.begin(), p.coarse.links.end(), link{unset, unset});
#endif
    for (size_t r = 0; r + 1 < p.fine.offsets.size(); ++r) {
        for (auto e = p.fine.offsets[r]; e < p.fine.offsets[r + 1]; ++e) {
            auto &fine = p.fine.links[e];
            fine.source = counts[fine.source];
            p.coarse.links[cursor[fine.source]++] = {cell_index(r), fine.weight};
        }
    }
    return p;
}

} // namespace

plan const &get_plan(geo::direction dir, geo::octant child) {
    struct entry {
        std::once_flag init;
        plan pairs;
    };
    static entry cache[geo::direction::count()][NCHILD];
    auto &entry = cache[dir.flat_index()][static_cast<integer>(child)];
    std::call_once(entry.init, [&] { entry.pairs = make_plan(dir, child); });
    return entry.pairs;
}

std::vector<child_weights> const &get_weights() {
    return near_stencil().weights;
}

void apply(plan const &p, bool target_is_fine, real const *masses, real dx, std::vector<expansion> &local) {
    if (p.coarse_cells.empty()) {
        return;
    }
    auto const &weights = get_weights();
    real const inv_dx = 1.0 / dx;
    real const gradient_scale = (target_is_fine ? -1.0 : 1.0) * inv_dx * inv_dx;
    if (target_is_fine) {
        for (size_t r = 0; r + 1 < p.fine.offsets.size(); ++r) {
            child_weights sum{};
            for (auto e = p.fine.offsets[r]; e < p.fine.offsets[r + 1]; ++e) {
                auto const link = p.fine.links[e];
                auto const &w = weights[link.weight];
                for (int c = 0; c < NCHILD; ++c) {
                    for (int d = 0; d < 4; ++d) {
                        sum[c][d] += masses[link.source] * w[c][d];
                    }
                }
            }
            for (int c = 0; c < NCHILD; ++c) {
                auto const cell = p.fine_cells[NCHILD * r + c];
                local[cell][0] += sum[c][0] * inv_dx;
                for (int d = 1; d < 4; ++d) {
                    local[cell][d] += sum[c][d] * gradient_scale;
                }
            }
        }
    } else {
        for (size_t r = 0; r < p.coarse_cells.size(); ++r) {
            std::array<real, 4> sum{};
            for (auto e = p.coarse.offsets[r]; e < p.coarse.offsets[r + 1]; ++e) {
                auto const link = p.coarse.links[e];
                auto const &w = weights[link.weight];
                for (int c = 0; c < NCHILD; ++c) {
                    for (int d = 0; d < 4; ++d) {
                        sum[d] += masses[NCHILD * link.source + c] * w[c][d];
                    }
                }
            }
            auto const cell = p.coarse_cells[r];
            local[cell][0] += sum[0] * inv_dx;
            for (int d = 1; d < 4; ++d) {
                local[cell][d] += sum[d] * gradient_scale;
            }
        }
    }
}

} // namespace octotiger::fmm::amr_gravity
