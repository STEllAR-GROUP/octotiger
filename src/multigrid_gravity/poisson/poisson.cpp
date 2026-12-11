// Isolated Poisson boundaries, adapted from Dominic Marcello's AstroHydro.
#include "poisson.h"
#include "spherical_harmonics.hpp"
#include "hanawa_boundary_rows.hpp"
#include "hanawa_boundary_plan.hpp"
#include "../comm.h"

#include <array>

namespace octotiger::multigrid::detail {
namespace {

constexpr double inverse_four_pi = 0.079577471545947667884441881686257181;

} // namespace

template<class Visit>
void Poisson::for_each_source(Visit const& visit) {
    for (int n = 0; n < get_local_node_cnt(); ++n) {
        const auto& block = static_cast<const Poisson&>(*get_local_node(n));
        const double dx = block.get_dx();
        // S = 4 pi G rho. Integrating S/(4 pi) gives G times cell mass.
        const double weight = dx * dx * dx * inverse_four_pi;
        block.for_each_uncovered_cell([&](int i, int j, int k) {
            const double source = block.get_source(i, j, k);
            if (source == 0. && !fourth_order)
                return;
            const std::array<double, 3> pos{block.xc(i), block.yc(j), block.zc(k)};
            if (source != 0.0)
                visit(source * weight, pos[0], pos[1], pos[2]);
            if (fourth_order)
                block.moment_surface(i, j, k, [&](int axis, int sign, double face) {
                    auto next = pos;
                    next[axis] += sign * dx;
                    visit(weight * face, next[0], next[1], next[2]);
                    visit(-weight * face, pos[0], pos[1], pos[2]);
                });
        });
    }
}

template <int Degree>
void Poisson::fill_isolated_boundary(const std::array<double, 4>& mass_and_center, double inverse_width,
                                     const HanawaBoundaryPlan* rows, const std::array<double, 3>& dipole) {
    const double gm = mass_and_center[0], cx = mass_and_center[1];
    const double cy = mass_and_center[2], cz = mass_and_center[3];
    // The first reduction already supplies degrees zero and one.
    constexpr int count = Degree >= 2 ? (Degree + 1) * (Degree + 1) - 4 : 0;
    std::array<double, count> moments;
    if constexpr (count > 0) {
        moments.fill(0.0);
        for_each_source([&](double gm_cell, double x, double y, double z) {
            sfmm::spherical_regular_harmonic<double, Degree>(x * inverse_width - cx,
                y * inverse_width - cy, z * inverse_width - cz, gm_cell,
                [&](int index, double term) { moments[index - 4] += term; });
        });
        if (MPI_size() > 1)
            MPI_Allreduce(MPI_IN_PLACE, moments.data(), count, MPI_DOUBLE, MPI_SUM, mpi_comm());

        // Pair the +m and -m contributions of a real source once per solve.
        for (int n = 2; n <= Degree; ++n) {
            const int center = n * (n + 1) - 4;
            for (int m = 1; m <= n; ++m) {
                moments[center - m] *= 2;
                moments[center + m] *= 2;
            }
        }
    }
    if (rows) {
        rows->fill(mass_and_center, inverse_width, [&](double h) {
            return hanawa_boundary_rows<Degree>(gm, moments.data(), h, dipole);
        });
        return;
    }
    set_physical_boundaries<true>(
        [&](double x, double y, double z) {
            double higher = 0;
            const double inverse_r = sfmm::spherical_singular_harmonic<double, Degree>(
                x * inverse_width - cx, y * inverse_width - cy, z * inverse_width - cz,
                [&](int index, double term) { higher += moments[index - 4] * term; });
            if constexpr (Degree >= 1) {
                higher += (dipole[0]*(x*inverse_width-cx) + dipole[1]*(y*inverse_width-cy)
                         + dipole[2]*(z*inverse_width-cz)) * inverse_r*inverse_r*inverse_r;
            }
            return -(gm * inverse_r + higher) * inverse_width;
        });
}

template<int... Degrees>
constexpr auto Poisson::boundary_kernels(std::integer_sequence<int, Degrees...>) {
    return std::array{&fill_isolated_boundary<Degrees>...};
}

void Poisson::compute_physical_boundaries(const std::array<double, 4>& source_moments, int degree,
                                          const HanawaBoundaryPlan* rows, bool fixed_origin) {
    const double source_integral = source_moments[0];
    if (!fixed_origin && source_integral == 0.0) {
        if (rows)
            rows->clear();
        else
            set_physical_boundaries([](double, double, double) { return 0.0; });
        return;
    }
    // All harmonic coordinates are in units of the domain width, including
    // the first moments computed while loading the density.
    const double inverse_width = 1.0 / ((PNX - 2) * h0);
    std::array<double, 4> mass_and_center{source_integral * inverse_four_pi, 0, 0, 0};
    std::array<double, 3> dipole{};
    for (int d=0; d<3; ++d) {
        if (fixed_origin) dipole[d] = inverse_four_pi*source_moments[d+1];
        else mass_and_center[d+1] = source_moments[d+1]/source_integral;
    }
    static constexpr auto kernels = boundary_kernels(
        std::make_integer_sequence<int, max_boundary_multipole_degree + 1>{});
    kernels[degree](mass_and_center, inverse_width, rows, dipole);
}

} // namespace octotiger::multigrid::detail
