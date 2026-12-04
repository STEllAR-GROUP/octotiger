// Isolated Poisson boundaries, adapted from Dominic Marcello's AstroHydro.
#include "poisson.h"
#include "../comm.h"

#include <array>
#include <cmath>

namespace octotiger::multigrid::detail {
namespace {

constexpr int order = 8;
constexpr double inverse_four_pi = 0.079577471545947667884441881686257181;

// R_lm = r^l sqrt((l-m)!/(l+m)!) P_l^m(z/r) exp(i m phi), with a
// consistent phase for the source and target. Its Cartesian recurrence is
// regular on the polar axis and at a source cell coincident with the center.
struct HarmonicRecurrence {
    struct Step {
        double z_factor;
        double r2_factor;
    };
    std::array<double, order> diagonal;
    std::array<Step, order * (order + 1) / 2> steps;

    HarmonicRecurrence() {
        int index = 0;
        for (int m = 0; m < order; ++m) {
            diagonal[m] = std::sqrt((2.0 * m + 1) / (2.0 * m + 2));
            for (int l = m + 1; l <= order; ++l) {
                const double denominator = l * l - m * m;
                steps[index++] = {(2 * l - 1) / std::sqrt(denominator),
                    std::sqrt(((l - 1) * (l - 1) - m * m) / denominator)};
            }
        }
    }
};

const HarmonicRecurrence recurrence;

// The monopole comes from the first reduction, and the dipole about the
// center of mass vanishes. Store one real and two real-valued components
// per positive m, giving 77 independent moments for l = 2,...,8.
using Moments = std::array<double, (order + 1) * (order + 1) - 4>;

template<class Visit>
void visit_harmonics(double x, double y, double z, Visit const& visit) {
    const double radius2 = x * x + y * y + z * z;
    double diagonal_real = 1.0;
    double diagonal_imag = 0.0;
    int step = 0;
    for (int m = 0; m <= order; ++m) {
        double previous = 0.0;
        double value = 1.0;
        for (int l = m; l <= order; ++l) {
            if (l >= 2) {
                const int index = l * l - 4 + (m == 0 ? 0 : 2 * m - 1);
                visit(index, value * diagonal_real);
                if (m != 0) {
                    visit(index + 1, value * diagonal_imag);
                }
            }
            if (l < order) {
                const auto& factors = recurrence.steps[step++];
                const double next = factors.z_factor * z * value -
                    factors.r2_factor * radius2 * previous;
                previous = value;
                value = next;
            }
        }
        if (m < order) {
            const double factor = recurrence.diagonal[m];
            const double next_real = factor * (x * diagonal_real - y * diagonal_imag);
            diagonal_imag = factor * (y * diagonal_real + x * diagonal_imag);
            diagonal_real = next_real;
        }
    }
}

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
            if (source != 0.0) {
                visit(source * weight, block.xc(i), block.yc(j), block.zc(k));
            }
        });
    }
}

void Poisson::compute_physical_boundaries(const std::array<double, 4>& source_moments) {
    const double source_integral = source_moments[0];
    if (source_integral == 0.0) {
        set_physical_boundaries([](double, double, double) { return 0.0; });
        return;
    }
    const double mass = source_integral * inverse_four_pi;
    const double cx = source_moments[1] / source_integral;
    const double cy = source_moments[2] / source_integral;
    const double cz = source_moments[3] / source_integral;
    const double inverse_width = 1.0 / ((PNX - 2) * h0);

    // Dimensionless coordinates keep moments through degree eight bounded
    // even when gravitational sources are given in cgs units.
    Moments moments{};
    for_each_source([&](double cell_mass, double x, double y, double z) {
        visit_harmonics(x * inverse_width - cx,
            y * inverse_width - cy, z * inverse_width - cz,
            [&](int index, double value) { moments[index] += cell_mass * value; });
    });
    if (MPI_size() > 1) {
        MPI_Allreduce(MPI_IN_PLACE, moments.data(), static_cast<int>(moments.size()),
            MPI_DOUBLE, MPI_SUM, mpi_comm());
    }
    // The addition theorem pairs the +m and -m terms for a real source.
    for (int l = 2; l <= order; ++l) {
        for (int index = l * l - 3; index < (l + 1) * (l + 1) - 4; ++index) {
            moments[index] *= 2;
        }
    }
    set_physical_boundaries([&](double x, double y, double z) {
        x = x * inverse_width - cx;
        y = y * inverse_width - cy;
        z = z * inverse_width - cz;
        // Ghost centers lie outside the domain containing the center of mass.
        const double inverse_radius2 = 1.0 / (x * x + y * y + z * z);
        double sum = mass;
        visit_harmonics(x * inverse_radius2, y * inverse_radius2, z * inverse_radius2,
            [&](int index, double value) { sum += moments[index] * value; });
        return -sum * (std::sqrt(inverse_radius2) * inverse_width);
    });
}

} // namespace octotiger::multigrid::detail
