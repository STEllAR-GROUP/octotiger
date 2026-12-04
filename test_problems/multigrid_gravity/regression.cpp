// Copyright (c) 2026 Dominic Marcello
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/gravity/multigrid_mesh.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace mg = octotiger::multigrid;
namespace {

constexpr double four_pi = 12.56637061435917295385;
constexpr double G = 1.75;

double wave(double x, double y, double z) {
    return 0.25 * std::cos(x) * std::sin(2*y) * std::cos(3*z);
}

double potential(double x, double y, double z) {
    return x*x + 2*y*y + 3*z*z + x*y + wave(x, y, z) - 5;
}

bool uniform_stencil(MPI_Comm comm) {
    mg::solve_options options;
    options.half_width = 1.5;
    options.gravitational_constant = G;
    options.max_level = 1;
    options.relative_tolerance = 1.e-12;
    mg::problem p;
    p.boundary_potential = potential;
    p.density = [](const mg::cell& c) {
        // A separable Fourier mode distinguishes the axial stencil from one
        // with diagonal neighbors. Sample its discrete eigenvalue exactly.
        double eigenvalue = 0;
        for (int k = 1; k <= 3; ++k) {
            const double q = 2 * std::sin(k*c.dx/2) / c.dx;
            eigenvalue -= q*q;
        }
        return (12 + eigenvalue * wave(c.x, c.y, c.z)) / (four_pi*G);
    };
    double error = 0;
    double volume = 0;
    const auto result = mg::solve(comm, options, p, [&](const mg::cell& c,
            double phi, const std::array<double, 3>& g) {
        const double x = c.x, y = c.y, z = c.z, h = c.dx;
        const double exact[] = {potential(x, y, z),
            (potential(x-h,y,z) - potential(x+h,y,z))/(2*h),
            (potential(x,y-h,z) - potential(x,y+h,z))/(2*h),
            (potential(x,y,z-h) - potential(x,y,z+h))/(2*h)};
        error = std::max({error, std::abs(phi - exact[0]), std::abs(g[0] - exact[1]),
            std::abs(g[1] - exact[2]), std::abs(g[2] - exact[3])});
        volume += h*h*h;
    });
    MPI_Allreduce(MPI_IN_PLACE, &volume, 1, MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, comm);
    int rank;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) std::cout << "Seven-point potential/force max error " << error << '\n';
    return result.converged && error < 2.e-8 && std::abs(volume - 27) < 1.e-10;
}

bool adaptive_interface(MPI_Comm comm) {
    mg::solve_options options;
    options.max_level = 2;
    options.absolute_tolerance = 2.e-11;
    mg::problem p;
    p.density = [](const mg::cell&) { return 0.; };
    p.refine = [](int level, std::array<int, 3> block) {
        return level == 1 || (block[0] == 1 && block[1] == 2 && block[2] == 1);
    };
    p.boundary_potential = [](double x, double y, double z) { return x - 2*y + 3*z - 1; };
    double error = 0, volume = 0, max_h = 0, min_h = options.half_width*2;
    const auto result = mg::solve(comm, options, p, [&](const mg::cell& c,
            double phi, const std::array<double, 3>& g) {
        min_h = std::min(min_h, c.dx);
        max_h = std::max(max_h, c.dx);
        volume += c.dx*c.dx*c.dx;
        error = std::max({error, std::abs(phi - p.boundary_potential(c.x, c.y, c.z)),
            std::abs(g[0]+1), std::abs(g[1]-2), std::abs(g[2]+3)});
    });
    MPI_Allreduce(MPI_IN_PLACE, &volume, 1, MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, comm);
    MPI_Allreduce(MPI_IN_PLACE, &min_h, 1, MPI_DOUBLE, MPI_MIN, comm);
    MPI_Allreduce(MPI_IN_PLACE, &max_h, 1, MPI_DOUBLE, MPI_MAX, comm);
    int rank;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) std::cout << "Coarse/fine potential/force max error " << error << '\n';
    return result.converged && min_h < max_h && std::abs(volume - 8) < 1.e-10 && error < 2.e-8;
}

bool isolated_binary(MPI_Comm comm) {
    mg::solve_options o;
    o.max_level = 1;
    o.half_width = 1.25;
    o.gravitational_constant = G;
    o.relative_tolerance = 1.e-12;
    // Deposit each mass in the one cell containing its target point.
    std::array<std::array<double, 3>, 2> positions{{{0.46, -0.42, 0.30}, {-0.37, 0.22, -0.16}}};
    constexpr double mass[] = {2., 3.};
    mg::problem p;
    p.density = [&](const mg::cell& c) {
        for (int s = 0; s < 2; ++s) {
            const auto& a = positions[s];
            if (std::max({std::abs(c.x-a[0]), std::abs(c.y-a[1]), std::abs(c.z-a[2])}) < 0.5*c.dx) {
                return mass[s] / (c.dx*c.dx*c.dx);
            }
        }
        return 0.;
    };
    // Sample potential on both x faces, on either side of y=0 and z=0.
    double dx = 0;
    auto solve_samples = [&](std::array<double, 8>& samples) {
        return mg::solve(comm, o, p, [&](const mg::cell& c, double phi, const auto&) {
            dx = c.dx;
            if (std::abs(c.x) > o.half_width-c.dx && std::abs(c.y) < c.dx && std::abs(c.z) < c.dx) {
                samples[(c.x > 0) + 2*(c.y > 0) + 4*(c.z > 0)] = phi;
            }
        });
    };
    std::array<double, 8> isolated{}, prescribed{};
    const auto first = solve_samples(isolated);
    MPI_Allreduce(MPI_IN_PLACE, &dx, 1, MPI_DOUBLE, MPI_MAX, comm);
    std::array<double, 3> center;
    for (int k = 0; k < 3; ++k) {
        for (auto& a : positions) {
            a[k] = (std::floor((a[k]+o.half_width)/dx) + 0.5)*dx - o.half_width;
        }
        center[k] = (mass[0]*positions[0][k] + mass[1]*positions[1][k]) / (mass[0]+mass[1]);
    }
    // Direct addition theorem for each point mass, using ordinary P_l(mu).
    p.boundary_potential = [&](double x, double y, double z) {
        x -= center[0]; y -= center[1]; z -= center[2];
        const double r = std::sqrt(x*x + y*y + z*z);
        double phi = 0;
        for (int s = 0; s < 2; ++s) {
            const auto& a = positions[s];
            const double u = a[0]-center[0], v = a[1]-center[1], w = a[2]-center[2];
            const double d = std::sqrt(u*u + v*v + w*w);
            const double mu = (x*u + y*v + z*w) / (r*d);
            double prev = 0, legendre = 1, weight = -G*mass[s]/r;
            for (int l = 0; l <= 8; ++l) {
                phi += weight*legendre;
                const double next = ((2*l+1)*mu*legendre - l*prev)/(l+1);
                prev = legendre;
                legendre = next;
                weight *= d/r;
            }
        }
        return phi;
    };
    const auto second = solve_samples(prescribed);
    std::array<double, 2> check{};
    for (int i = 0; i < 8; ++i) {
        check[0] += std::abs(isolated[i] - prescribed[i]);
        check[1] += prescribed[i] < 0.0;
    }
    MPI_Allreduce(MPI_IN_PLACE, check.data(), 2, MPI_DOUBLE, MPI_SUM, comm);
    int rank;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) std::cout << "Off-center isolated/prescribed sum of potential errors " << check[0] << '\n';
    return first.converged && second.converged && check[0] < 2.e-9 && check[1] == 8;
}

bool supplied_mesh_ownership(MPI_Comm comm) {
    int rank, ranks;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &ranks);
    // Deliberately put the root and two leaves on the last rank. Intermediate
    // ranks are empty, and rank zero owns the final six leaves.
    std::vector<mg::mesh_block> local;
    for (int n = 0; n < 9; ++n)
        if (rank == (n < 3 ? ranks - 1 : 0)) local.push_back({n, n == 0});
    int width = 0;
    double density = 1.;
    bool ok = true;
    std::vector<int> reads(local.size()), writes(local.size());
    mg::mesh_fields fields;
    fields.density = [&](std::size_t n, int i, int j, int k) {
        if (n < reads.size()) ++reads[n]; else ok = false;
        width = std::max({width, i+1, j+1, k+1});
        return density;
    };
    fields.store = [&](std::size_t n, int i, int j, int k, double phi, const auto& g) {
        if (density == 0.) {
            ok = ok && phi == 0. && g == std::array<double, 3>{};
            return;
        }
        if (n < writes.size()) {
            ++writes[n];
            // For a uniform cube each acceleration points toward the symmetry planes.
            const int octant = static_cast<int>(local[n].position) - 1;
            for (int d = 0; d < 3; ++d)
                ok = ok && (((octant >> d) & 1) ? g[d] < 0 : g[d] > 0);
        } else ok = false;
        ok = ok && std::min({i,j,k}) >= 0 && std::max({i,j,k}) < width &&
            phi < 0 && std::isfinite(g[0]) && std::isfinite(g[1]) && std::isfinite(g[2]);
    };
    mg::solve_options options;
    {
        mg::mesh_solver solver(comm, options, local, fields);
        const auto completed = solver.solve();
        ok = ok && completed.converged;
        for (std::size_t n = 0; n < local.size(); ++n) {
            int expected = local[n].refined ? 0 : width * width * width;
            ok = ok && (local[n].refined || width > 0) && reads[n] == expected && writes[n] == expected;
        }
        const auto warm = solver.solve();
        density = 0.;
        const auto empty = solver.solve();
        ok = ok && warm.converged && warm.cycles == 1 && empty.converged && empty.residual == 0.;
    }

    // A root owned entirely by the last rank also exercises an empty rank in
    // the regular two-rank CTest. A truncated solve must leave all outputs untouched.
    local.clear();
    if (rank == ranks - 1) local.push_back({0, false});
    options.max_cycles = 1;
    options.absolute_tolerance = options.relative_tolerance = 0;
    fields.density = [](std::size_t, int, int, int) { return 1.0; };
    fields.store = [&](std::size_t, int, int, int, double, const auto&) { ok = false; };
    const auto limited = mg::solve_mesh(comm, options, local, fields);
    if (!local.empty()) local.front().position = 1; // The only owner omitted position zero.
    bool rejected = false;
    try {
        mg::solve_mesh(comm, options, local, fields);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    return ok && !limited.converged && limited.cycles == 1 && rejected;
}

bool vacuum_and_cycle_limit(MPI_Comm comm) {
    mg::solve_options o;
    o.max_cycles = 1;
    bool zero = true;
    mg::problem p;
    p.density = [](const mg::cell&) { return 0.; };
    const auto vacuum = mg::solve(comm, o, p, [&](const mg::cell&, double phi,
            const std::array<double, 3>& g) {
        zero = zero && phi == 0 && g == std::array<double, 3>{};
    });
    p.density = [](const mg::cell&) { return 1.; };
    p.boundary_potential = [](double, double, double) { return 0.; };
    const auto limited = mg::solve(comm, o, p);
    return zero && vacuum.converged && vacuum.residual == 0 && limited.cycles == 1 &&
        !limited.converged && limited.residual > 0;
}

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int ok = 1;
    try {
        const bool stencil = uniform_stencil(MPI_COMM_WORLD);
        const bool amr = adaptive_interface(MPI_COMM_WORLD);
        const bool vacuum = vacuum_and_cycle_limit(MPI_COMM_WORLD);
        const bool binary = isolated_binary(MPI_COMM_WORLD);
        const bool mesh = supplied_mesh_ownership(MPI_COMM_WORLD);
        ok = stencil && amr && vacuum && binary && mesh;
    } catch (const std::exception& e) {
        std::cerr << "Rank " << rank << " multigrid regression: " << e.what() << '\n';
        ok = 0;
    }
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Finalize();
    return ok ? 0 : 1;
}
