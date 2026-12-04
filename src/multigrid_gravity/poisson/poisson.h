// Isolated Poisson boundaries, adapted from Dominic Marcello's AstroHydro.
#pragma once

#include "../multigrid/multigrid.h"

#include <array>
#include <utility>

namespace octotiger::multigrid::detail {

class Poisson : public MultiGrid {
public:
    // Integrals of S and S times each coordinate normalized to the domain width.
    static void compute_physical_boundaries(const std::array<double, 4>& source_moments, int degree);

    // Dirichlet data are sampled at physical ghost-cell centers.
    template<class Potential>
    static void set_physical_boundaries(Potential const& potential) {
        for (int n = 0; n < get_local_node_cnt(); ++n) {
            auto& block = static_cast<Poisson&>(*get_local_node(n));
            int lower[3] = {0, 0, 0};
            int upper[3] = {PNX - 1, PNX - 1, PNX - 1};
            for (int axis = 0; axis < 3; ++axis) {
                for (int side = 0; side < 2; ++side) {
                    if (!block.is_phys_bound(2 * axis + side)) {
                        continue;
                    }
                    const int face = side * (PNX - 1);
                    lower[axis] = upper[axis] = face;
                    for (int k = lower[2]; k <= upper[2]; ++k) {
                        const double z = block.zc(k);
                        for (int j = lower[1]; j <= upper[1]; ++j) {
                            const double y = block.yc(j);
                            for (int i = lower[0]; i <= upper[0]; ++i) {
                                block.set_phi(i, j, k, potential(block.xc(i), y, z));
                            }
                        }
                    }
                }
                // Edges shared with a face just filled need only one evaluation.
                lower[axis] = block.is_phys_bound(2 * axis) ? 1 : 0;
                upper[axis] = block.is_phys_bound(2 * axis + 1) ? PNX - 2 : PNX - 1;
            }
        }
    }

private:
    template<int Degree>
    static void fill_isolated_boundary(const std::array<double, 4>& mass_and_center, double inverse_width);
    template<int... Degrees>
    static constexpr auto boundary_kernels(std::integer_sequence<int, Degrees...>);
    template<class Visit>
    static void for_each_source(Visit const& visit);
};

} // namespace octotiger::multigrid::detail
