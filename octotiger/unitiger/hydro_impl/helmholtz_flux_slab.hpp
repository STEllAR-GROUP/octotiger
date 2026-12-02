// Rolling cache of reconstructed Helmholtz states for the 3-D CPU flux sweep.
// Distributed under the Boost Software License, Version 1.0 (see LICENSE).
#pragma once

#include <array>
#include <utility>
#include <vector>

#include "octotiger/unitiger/cell_geometry.hpp"

template<int INX>
class HelmholtzFluxSlab {
    using Geometry = cell_geometry<3, INX>;
    using State = std::pair<double, double>;  // Pressure and sound speed in code units.
    static constexpr int width = INX + 2;
    static constexpr int first = Geometry::H_BW - 1;
    // Current and previous x planes, with one y/z halo on each side.
    std::vector<std::array<State, Geometry::NDIR>> states_;

    static int slot(int cell) {
        int const x = cell / Geometry::H_DNX;
        int const y = (cell / Geometry::H_DNY) % Geometry::H_NX;
        int const z = cell % Geometry::H_NX;
        return ((x % 2) * width + y - first) * width + z - first;
    }

public:
    HelmholtzFluxSlab() : states_(2 * width * width) {}

    State const &get(int cell, int direction) const {
        return states_[slot(cell)][direction];
    }

    template<class Physics, class Recon>
    void fill(int x, Recon const &q) {
        constexpr int last = first + width - 1;
        constexpr auto faces = Geometry::face_pts();
        std::array<int, 4> cells, directions;
        int count = 0;
        auto flush = [&]() {
            auto const result = Physics::helmholtzPressureAndSoundSpeedBatch(
                [&](size_t lane, int field) { return q[field][directions[lane]][cells[lane]]; });
            for (int lane = 0; lane < count; ++lane) {
                states_[slot(cells[lane])][directions[lane]] = result[lane];
            }
            count = 0;
        };
        auto add = [&](int cell, int direction) {
            cells[count] = cell;
            directions[count++] = direction;
            if (count == int(cells.size())) {
                flush();
            }
        };
        for (int y = first; y <= last; ++y) {
            for (int z = first; z <= last; ++z) {
                std::array<int, 3> const pos{x, y, z};
                int const cell = x * Geometry::H_DNX + y * Geometry::H_DNY + z;
                int const halos = (x == first || x == last) + (y == first || y == last)
                    + (z == first || z == last);
                if (halos == 0) {
                    for (int d = 0; d < Geometry::NDIR; ++d) {
                        if (d != Geometry::NDIR / 2) {
                            add(cell, d);
                        }
                    }
                } else if (halos == 1) {
                    // A halo cell supplies only its inward-facing quadrature points.
                    int const dim = (x == first || x == last) ? 0 : (y == first || y == last) ? 1 : 2;
                    for (int i = 0; i < Geometry::NFACEDIR; ++i) {
                        int const d = faces[dim][i];
                        add(cell, pos[dim] == first ? Geometry::flip_dim(d, dim) : d);
                    }
                }
            }
        }
        if (count != 0) {
            for (int lane = count; lane < int(cells.size()); ++lane) {
                cells[lane] = cells[0];
                directions[lane] = directions[0];
            }
            flush();
        }
    }
};
