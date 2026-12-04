// A standalone isolated gravity solve for a smooth sphere of finite radius.
#include "octotiger/gravity/multigrid.hpp"

#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace mg = octotiger::multigrid;
namespace {
constexpr double radius = 0.6;
constexpr double four_pi = 12.56637061435917295385;
constexpr double mass = four_pi * radius * radius * radius * (8.0 / 105.0);

double density(const mg::cell& c) {
    const double s = (c.x*c.x + c.y*c.y + c.z*c.z) / (radius*radius);
    return s < 1 ? (1-s)*(1-s) : 0;
}

struct sphere_errors {
    double phi, g;
    bool passed;
};

sphere_errors run(int level, int rank, int max_cycles) {
    mg::solve_options options;
    options.max_level = level;
    options.max_cycles = max_cycles;
    mg::problem sphere;
    sphere.density = density;
    // Accumulate volume-weighted errors locally on the output cells.
    double sums[4] = {};
    double dx = 0;
    const auto result = mg::solve(MPI_COMM_WORLD, options, sphere,
        [&](const mg::cell& c, double phi, const std::array<double, 3>& g) {
            dx = c.dx;
            const double r2 = c.x*c.x + c.y*c.y + c.z*c.z;
            const double r = std::sqrt(r2);
            const double s = r2 / (radius*radius);
            double exact_phi, g_over_r;
            if (s < 1) {
                exact_phi = -four_pi * radius*radius * (1.0/6 - s/6 + s*s/10 - s*s*s/42);
                g_over_r = -four_pi * (1.0/3 - 2*s/5 + s*s/7);
            } else {
                exact_phi = -mass / r;
                g_over_r = -mass / (r2*r);
            }
            const double dv = c.dx*c.dx*c.dx;
            const double ex = g[0] - g_over_r*c.x;
            const double ey = g[1] - g_over_r*c.y;
            const double ez = g[2] - g_over_r*c.z;
            sums[0] += (phi-exact_phi)*(phi-exact_phi)*dv;
            sums[1] += exact_phi*exact_phi*dv;
            sums[2] += (ex*ex + ey*ey + ez*ez)*dv;
            sums[3] += g_over_r*g_over_r*r2*dv;
        });
    MPI_Allreduce(MPI_IN_PLACE, sums, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &dx, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    const double phi_error = std::sqrt(sums[0]/sums[1]);
    const double g_error = std::sqrt(sums[2]/sums[3]);
    if (rank == 0) {
        std::cout << std::setprecision(8) << "dx " << dx << ", V-cycles " << result.cycles
                  << ", integrated residual " << result.residual << "\nRelative L2 errors: potential "
                  << phi_error << ", acceleration " << g_error << '\n';
    }
    const double spacing = dx/radius;
    return {phi_error, g_error,
        result.converged && phi_error <= spacing*spacing && g_error <= 3*spacing*spacing};
}

bool check_order(int rank) {
    // With 8 cells per block the fourth refinement is the 128^3 hierarchy
    // on which restricting smoothed corrections used to diverge.
    auto coarse = run(3, rank, 120);
    if (!coarse.passed) return false;
    auto fine = run(4, rank, 120);
    if (!fine.passed) return false;
    const double phi_order = std::log2(coarse.phi / fine.phi);
    const double g_order = std::log2(coarse.g / fine.g);
    if (rank == 0) std::cout << "Observed order: potential " << phi_order
                             << ", acceleration " << g_order << '\n';
    return std::abs(phi_order - 2) < 0.2 && std::abs(g_order - 2) < 0.2;
}
} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, status = 0, level = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const bool refinement_study = argc == 2 && std::string_view(argv[1]) == "--check-order";
    if (argc == 2 && !refinement_study) {
        const std::string_view arg(argv[1]);
        const auto parsed = std::from_chars(arg.data(), arg.data()+arg.size(), level);
        if (parsed.ec != std::errc{} || parsed.ptr != arg.data()+arg.size() || level < 0) status = 2;
    } else if (argc > 2) {
        status = 2;
    }
    if (status) {
        if (rank == 0) std::cerr << "Usage: multigrid_gravity_sphere [refinement-level | --check-order]\n";
    } else {
        try {
            const bool passed = refinement_study ? check_order(rank)
                : run(level, rank, mg::solve_options{}.max_cycles).passed;
            status = passed ? 0 : 1;
        } catch (const std::exception& e) {
            if (rank == 0) std::cerr << e.what() << '\n';
            status = 1;
        }
    }
    MPI_Finalize();
    return status;
}
