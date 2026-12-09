// Copyright (c) 2026 Dominic Marcello
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/gravity/multigrid_mesh.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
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

using point = std::array<double, 3>;

bool fourth_order_interface(MPI_Comm comm) {
    mg::solve_options options;
    options.spatial_order = 4;
    options.max_level = 2;
    options.absolute_tolerance = 1.e-11;
    options.relative_tolerance = 1.e-13;
    // With fewer than six samples per block the interface reconstruction
    // has lower degree. A trilinear potential is exact even on two-cell blocks.
    constexpr bool quartic = OCTOTIGER_GRIDDIM >= 6;
    mg::problem p;
    p.refine = [](int level, std::array<int, 3> block) {
        return level == 1 || block == std::array<int, 3>{1, 2, 1};
    };
    p.boundary_potential = [](double x, double y, double z) {
        return x * y * z +
               (quartic ? x * x + 2 * y * y + 3 * z * z + x * x * y * y + z * z * z * z / 4 : 0.);
    };
    p.density = [](const mg::cell& c) {
        // Exact cell average of the Laplacian of the prescribed point field.
        return quartic
                   ? (12 + 2 * (c.x * c.x + c.y * c.y) + 3 * c.z * c.z + 7 * c.dx * c.dx / 12) / four_pi
                   : 0.;
    };
    const auto gravity = [](double x, double y, double z) -> point {
        return {-y * z - (quartic ? 2 * x * (1 + y * y) : 0.),
                -x * z - (quartic ? 2 * y * (2 + x * x) : 0.),
                -x * y - (quartic ? 6 * z + z * z * z : 0.)};
    };
    double error = 0., area = 0.;
    p.boundary_flux = [&](const mg::cell& c, int face, double integrated) {
        const int d = face / 2;
        const double q = c.dx / std::sqrt(12.);
        double average = 0.;
        for (int s : {-1, 1})
            for (int t : {-1, 1}) {
                point x{c.x, c.y, c.z};
                x[(d + 1) % 3] += s * q;
                x[(d + 2) % 3] += t * q;
                average += gravity(x[0], x[1], x[2])[d] * 0.25;
            }
        const double diff = integrated / (c.dx * c.dx) - ((face & 1) ? average : -average);
        error = std::max(error, std::abs(diff));
        area += c.dx * c.dx;
    };
    const auto result = mg::solve(comm, options, p, [&](const mg::cell& c, double phi, const point& g) {
        error = std::max(error, std::abs(phi - p.boundary_potential(c.x, c.y, c.z)));
        const auto exact = gravity(c.x, c.y, c.z);
        for (int d = 0; d < 3; ++d)
            error = std::max(error, std::abs(g[d] - exact[d]));
    });
    MPI_Allreduce(MPI_IN_PLACE, &area, 1, MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, comm);
    int rank;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0)
        std::cout << "Fourth-order adaptive potential, acceleration and face flux max error " << error
                  << '\n';
    return result.converged && error < 2.e-8 && std::abs(area - 24) < 1.e-12;
}

// Unequal masses off the coordinate planes excite odd degrees and both
// azimuthal phases, including the sectoral terms at |m| = 15. The first
// source lies on an x face to exercise the half-open cell convention.
constexpr std::array<point, 3> mass_positions{{{0.625, -0.32, 0.24}, {-0.42, 0.43, -0.26},
    {0.21, 0.51, 0.14}}};
constexpr std::array<double, 3> masses = {2., 3., 1.5};
constexpr double total_mass = masses[0] + masses[1] + masses[2];

double legendre_potential(const point& target, const std::array<point, 3>& positions,
    const point& center, int degree) {
    // The addition theorem uses ordinary Legendre polynomials and the angle
    // between source and target. It is independent of the solver's m recurrence.
    const double x = target[0]-center[0], y = target[1]-center[1], z = target[2]-center[2];
    const double r = std::sqrt(x*x + y*y + z*z);
    if (degree == 0) return -G*total_mass/r;
    double phi = 0.;
    for (std::size_t s = 0; s < masses.size(); ++s) {
        const auto& a = positions[s];
        const double u = a[0]-center[0], v = a[1]-center[1], w = a[2]-center[2];
        const double d = std::sqrt(u*u + v*v + w*w);
        const double mu = (x*u + y*v + z*w) / (r*d);
        double previous = 0., legendre = 1., weight = -G*masses[s]/r;
        for (int l = 0; l <= degree; ++l) {
            phi += weight*legendre;
            const double next = ((2*l+1)*mu*legendre - l*previous)/(l+1);
            previous = legendre;
            legendre = next;
            weight *= d/r;
        }
    }
    return phi;
}

bool isolated_multipole_degrees(MPI_Comm comm) {
    mg::solve_options options;
    bool ok = options.boundary_multipole_degree == 8;
    options.max_level = 1;
    options.half_width = 1.25;
    options.gravitational_constant = G;
    options.relative_tolerance = 1.e-12;
    const int convergence_limit = options.max_cycles;
    const double half = options.half_width;
    const auto cell_indices = [half](const point& x, double dx) {
        std::array<int, 3> index;
        for (int a = 0; a < 3; ++a) index[a] = static_cast<int>(std::floor((x[a] + half)/dx));
        return index;
    };
    std::array<std::array<int, 3>, masses.size()> mass_cells;
    double source_dx = 0.;
    const auto locate_masses = [&](double dx) {
        if (dx != source_dx) {
            for (std::size_t s = 0; s < masses.size(); ++s)
                mass_cells[s] = cell_indices(mass_positions[s], dx);
            source_dx = dx;
        }
    };
    mg::problem p;
    p.density = [&](const mg::cell& c) {
        locate_masses(c.dx);
        const auto index = cell_indices({c.x, c.y, c.z}, c.dx);
        double mass = 0.;
        for (std::size_t s = 0; s < masses.size(); ++s)
            if (index == mass_cells[s]) mass += masses[s];
        return mass == 0. ? 0. : mass / (c.dx*c.dx*c.dx);
    };
    const auto tangential_probe = [half](int axis, double dx) {
        return axis == 0 ? half - 0.5*dx : 0.5*dx;
    };
    std::array<double, 8> interior{};
    const auto add_interior = [&](const mg::cell& c, double phi) {
        if (std::max({std::abs(c.x), std::abs(c.y), std::abs(c.z)}) < c.dx) {
            const int octant = (c.x > 0) + 2*(c.y > 0) + 4*(c.z > 0);
            interior[octant] += phi;
        }
    };
    std::array<point, masses.size()> positions;
    point center{};
    std::array<double, 2> direct_error{};
    double dx = 0., max_error = 0.;
    int samples = 0;
    for (int degree = 0; degree <= 15; ++degree) {
        options.boundary_multipole_degree = degree;
        // The centered acceleration exposes the physical ghost potential after
        // one cycle. Also converge the final degree for the interior comparison.
        options.max_cycles = degree == 15 ? convergence_limit : 1;
        // Four probes per face. Both interior cells of each stencil belong
        // to the same leaf, including when the tree is distributed.
        std::array<std::array<double, 8>, 3> ghost{};
        const auto result = mg::solve(comm, options, p, [&](const mg::cell& c, double phi, const auto& g) {
            dx = c.dx;
            if (degree == 15) add_interior(c, phi);
            const point x = {c.x, c.y, c.z};
            const int octant = (c.x > 0) + 2*(c.y > 0) + 4*(c.z > 0);
            for (int a = 0; a < 3; ++a) {
                const double tangent = tangential_probe(a, dx);
                if (std::abs(std::abs(x[(a+1)%3])-tangent) >= dx/2 ||
                    std::abs(std::abs(x[(a+2)%3])-tangent) >= dx/2) continue;
                if (std::abs(x[a]) > half-dx) {
                    ghost[a][octant] -= std::copysign(2*dx, x[a])*g[a];
                } else if (std::abs(x[a]) > half-2*dx) {
                    ghost[a][octant] += phi;
                }
            }
        });
        if (degree == 15) ok = ok && result.converged;
        if (degree == 0) {
            MPI_Allreduce(MPI_IN_PLACE, &dx, 1, MPI_DOUBLE, MPI_MAX, comm);
            locate_masses(dx);
            for (int a = 0; a < 3; ++a) {
                for (std::size_t s = 0; s < masses.size(); ++s) {
                    positions[s][a] = (mass_cells[s][a] + 0.5)*dx - half;
                    center[a] += masses[s]*positions[s][a];
                }
                center[a] /= total_mass;
            }
        }
        for (int a = 0; a < 3; ++a) {
            for (int octant = 0; octant < 8; ++octant) {
                const double value = ghost[a][octant];
                if (value == 0.) continue; // The probe belongs to another rank.
                point target;
                for (int d = 0; d < 3; ++d) {
                    const int sign = (octant & (1 << d)) ? 1 : -1;
                    target[d] = sign * (d == a ? half + 0.5*dx : tangential_probe(a, dx));
                }
                if (a == 0 && octant == 0 && (degree == 0 || degree == 15)) {
                    double direct = 0.;
                    for (std::size_t s = 0; s < masses.size(); ++s) {
                        const auto& q = positions[s];
                        direct -= G*masses[s]/std::hypot(target[0]-q[0], target[1]-q[1], target[2]-q[2]);
                    }
                    direct_error[degree == 15] = std::abs(value - direct);
                }
                const double exact = legendre_potential(target, positions, center, degree);
                const double error = std::abs(value - exact);
                max_error = std::isfinite(error) ? std::max(max_error, error)
                                                 : std::numeric_limits<double>::infinity();
                if (!(error < 2.e-12) && ok) {
                    std::cerr << "Isolated degree " << degree << " axis " << a << " octant "
                              << octant << " ghost potential " << value << ", expected " << exact
                              << ", difference " << value - exact << '\n';
                    ok = false;
                }
                ++samples;
            }
        }
    }
    p.boundary_potential = [&](double x, double y, double z) {
        return legendre_potential({x,y,z}, positions, center, 15);
    };
    const auto prescribed = mg::solve(comm, options, p, [&](const mg::cell& c, double phi, const auto&) {
        add_interior(c, -phi);
    });
    ok = ok && prescribed.converged;
    for (const double difference : interior) ok = ok && std::abs(difference) < 2.e-10;

    for (int invalid : {-1, 16}) {
        options.boundary_multipole_degree = invalid;
        try {
            mg::solve(comm, options, p);
            ok = false;
        } catch (const std::invalid_argument&) {}
    }
    MPI_Allreduce(MPI_IN_PLACE, direct_error.data(), 2, MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(MPI_IN_PLACE, &samples, 1, MPI_INT, MPI_SUM, comm);
    MPI_Allreduce(MPI_IN_PLACE, &max_error, 1, MPI_DOUBLE, MPI_MAX, comm);
    int rank;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) std::cout << "Isolated degrees 0..15, " << samples
                             << " ghost potentials, maximum error " << max_error << '\n';
    if (rank == 0) std::cout << "Corner potential direct-sum errors at degrees 0 and 15: "
                             << direct_error[0] << " and " << direct_error[1] << '\n';
    return ok && samples == 16 * 24 && direct_error[1] < 2.e-6 && direct_error[1] < 1.e-4*direct_error[0];
}

bool supplied_mesh_ownership(MPI_Comm comm, int order) {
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
    options.spatial_order = order;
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
        const bool fourth_amr = fourth_order_interface(MPI_COMM_WORLD);
        const bool vacuum = vacuum_and_cycle_limit(MPI_COMM_WORLD);
        const bool multipoles = isolated_multipole_degrees(MPI_COMM_WORLD);
        const bool mesh = supplied_mesh_ownership(MPI_COMM_WORLD, 2);
        const bool fourth_mesh = supplied_mesh_ownership(MPI_COMM_WORLD, 4);
        ok = stencil && amr && fourth_amr && vacuum && multipoles && mesh && fourth_mesh;
    } catch (const std::exception& e) {
        std::cerr << "Rank " << rank << " multigrid regression: " << e.what() << '\n';
        ok = 0;
    }
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Finalize();
    return ok ? 0 : 1;
}
