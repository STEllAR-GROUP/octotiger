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

protected:
    template <class Visit> void moment_surface(int i, int j, int k, Visit visit) const {
        // For a harmonic H the cell-product correction is h² grad(S).grad(H)/12.
        // Integrate by parts over each region of uniform spacing. Only physical
        // and coarse-fine faces survive, with each side using its own h².
        constexpr int n = PNX - 2;
        const int cell[] = {i, j, k};
        const int octant = (i > n / 2) + 2 * (j > n / 2) + 4 * (k > n / 2);
        for (int d = 0; d < 3; ++d)
            for (int side = 0; side < 2; ++side) {
                const int sign = side ? 1 : -1, next = cell[d] + sign;
                const auto* neighbor = this;
                if (next < 1 || next > n)
                    neighbor = static_cast<const Poisson*>(get_sibling(2 * d + side));
                else if ((next > n / 2) == (cell[d] > n / 2))
                    continue;
                if (neighbor && !neighbor->get_child(octant ^ (1 << d)))
                    continue;
                int inner[] = {i, j, k};
                inner[d] -= sign;
                const Real s = get_source(i, j, k);
                Real face = s;
                if (inner[d] >= 1 && inner[d] <= n &&
                    ((inner[d] > n / 2) == (cell[d] > n / 2) || !get_child(octant ^ (1 << d))))
                    face += 0.5 * (s - get_source(inner[0], inner[1], inner[2]));
                if (face != 0)
                    visit(d, sign, face / 12);
            }
    }

public:
    // Dirichlet data are sampled at physical ghost-cell centers.
    template <bool Multipole = false, class Potential>
    static void set_physical_boundaries(Potential const& potential) {
        for (int n = 0; n < get_local_node_cnt(); ++n) {
            auto& block = static_cast<Poisson&>(*get_local_node(n));
            if (fourth_order) {
                if (block.wide())
                    block.fill_fourth_ghosts<Multipole>(potential);
                continue;
            }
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
  template <bool Multipole, class Potential> void fill_fourth_ghosts(Potential const& potential) {
      constexpr int cells = PNX - 2;
      bool wall = false;
      for (int face = 0; face < 6; ++face)
          wall |= is_phys_bound(face);
      if (!wall)
          return;
      for (int k = -1; k <= cells + 2; ++k)
          for (int j = -1; j <= cells + 2; ++j)
              for (int i = -1; i <= cells + 2; ++i) {
                  const int index[] = {i, j, k};
                  int outside = 0, depth = 0;
                  bool exterior = false;
                  for (int d = 0; d < 3; ++d) {
                      if (index[d] >= 1 && index[d] <= cells)
                          continue;
                      ++outside;
                      depth = std::max({depth, 1 - index[d], index[d] - cells});
                      exterior |= is_phys_bound(2 * d + (index[d] > cells));
                  }
                  if (!exterior || outside == 3 || (outside == 2 && depth > 1))
                      continue;
                  const Real x = xc(i), y = yc(j), z = zc(k);
                  Real value;
                  if constexpr (Multipole) {
                      // Three-point tensor Gauss volume average. For a harmonic
                      // field its leading center-to-average term is order h^4.
                      // The eight outer nodes have 27/5 times that same quartic
                      // term by cubic symmetry and Laplacian^2(phi)=0. Remove it
                      // to obtain a point ghost accurate through degree five.
                      constexpr Real w[] = {5. / 18, 4. / 9, 5. / 18};
                      const Real a = std::sqrt(3. / 5) * get_dx() / 2;
                      Real average = 0, outer = 0;
                      for (int t = -1; t <= 1; ++t)
                          for (int s = -1; s <= 1; ++s)
                              for (int r = -1; r <= 1; ++r) {
                                  const Real q = potential(x + r * a, y + s * a, z + t * a);
                                  average += w[r + 1] * w[s + 1] * w[t + 1] * q;
                                  if (r && s && t)
                                      outer += q;
                              }
                      value = average + (5. / 22) * (average - outer / 8);
                  } else {
                      value = potential(x, y, z);
                  }
                  wide()->point(i, j, k) = value;
              }
  }

    template<int Degree>
    static void fill_isolated_boundary(const std::array<double, 4>& mass_and_center, double inverse_width);
    template<int... Degrees>
    static constexpr auto boundary_kernels(std::integer_sequence<int, Degrees...>);
    template<class Visit>
    static void for_each_source(Visit const& visit);
};

} // namespace octotiger::multigrid::detail
