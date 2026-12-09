// H&M volume Poisson and stage publication on uniform and 2:1 meshes.
#include "octotiger/gravity/multigrid_mesh.hpp"
#include "hanawa_boundary.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <string_view>

namespace mg = octotiger::multigrid;
namespace {
constexpr int n = OCTOTIGER_GRIDDIM, width = n + 6;
constexpr double four_pi = 12.56637061435917295385;
using Vec = std::array<double, 3>;
struct Block {
    mg::mesh_block mesh;
    Vec lower;
    double h;
};
// With tiny blocks the interface interpolation has fewer than six samples.
constexpr bool quartic = n >= 6;
double phi(Vec p, double h) {
    const auto [x, y, z] = p;
    const double v = h * h / 12, x2 = x * x + v, y2 = y * y + v, z2 = z * z + v;
    return 1 + x * y * z +
           (quartic ? x2 + 2 * y2 + 3 * z2 + x2 * y2 +
                          (z * z * z * z + 6 * z * z * v + h * h * h * h / 80) / 4
                    : 0.);
}
Vec acceleration(Vec p, double h) {
    const auto [x, y, z] = p;
    const double v = h * h / 12;
    return {-y * z - (quartic ? 2 * x * (1 + y * y + v) : 0.),
            -x * z - (quartic ? 2 * y * (2 + x * x + v) : 0.),
            -x * y - (quartic ? 6 * z + z * (z * z + 3 * v) : 0.)};
}
std::vector<Block> test_tree(bool adaptive) {
    std::vector<Block> tree;
    auto add = [&](auto&& self, Vec lo, double edge, int level, bool refine) -> void {
        tree.push_back({{static_cast<std::int64_t>(tree.size()), refine}, lo, edge / n});
        if (!refine)
            return;
        for (int c = 0; c < 8; ++c) {
            auto child = lo;
            for (int d = 0; d < 3; ++d)
                child[d] += ((c >> d) & 1) * edge / 2;
            self(self, child, edge / 2, level + 1, level == 0 && adaptive && c == 0);
        }
    };
    add(add, {-1., -1., -1.}, 2., 0, true);
    return tree;
}

Vec cell_center(const Block& b, int i, int j, int k) {
    return {b.lower[0] + (i + .5) * b.h, b.lower[1] + (j + .5) * b.h,
            b.lower[2] + (k + .5) * b.h};
}

bool test(bool adaptive, bool cuda, int rank, int ranks) {
    const auto tree = test_tree(adaptive);
    const int first = rank * tree.size() / ranks, end = (rank + 1) * tree.size() / ranks;
    std::vector<mg::mesh_block> local;
    std::vector<std::vector<double>> stages(end - first);
    for (int b = first; b < end; ++b) {
        local.push_back(tree[b].mesh);
        if (!tree[b].mesh.refined)
            stages[b - first].assign(width * width * width, std::numeric_limits<double>::quiet_NaN());
    }
    auto position = [&](std::size_t b, int i, int j, int k) -> Vec {
        return cell_center(tree[first + b], i, j, k);
    };
    double amplitude = 1., worst = 0.;
    auto compare = [&](double a, double b) {
        const double e = std::abs(a - b);
        worst = std::isfinite(e) ? std::max(worst, e) : std::numeric_limits<double>::infinity();
    };
    mg::mesh_fields fields;
    fields.boundary_potential = [&](double x, double y, double z) {
        return amplitude * phi({x, y, z}, 0.);
    };
    fields.density = [&](std::size_t b, int i, int j, int k) {
        const auto [x, y, z] = position(b, i, j, k);
        const double h = tree[first + b].h;
        return quartic ? amplitude * (12 + 2 * (x * x + y * y) + 3 * z * z + 7 * h * h / 12) / four_pi
                       : 0.;
    };
    fields.stage_potential = [&](std::size_t b) { return stages.at(b).data(); };
    fields.store = [&](std::size_t b, int i, int j, int k, double u, const Vec& g) {
        const auto p = position(b, i, j, k);
        const double h = tree[first + b].h;
        compare(u, amplitude * phi(p, h));
        const auto ref = acceleration(p, h);
        for (int d = 0; d < 3; ++d)
            compare(g[d], amplitude * ref[d]);
    };
    mg::solve_options o;
    o.hanawa_mullen = true;
    o.cuda = cuda;
    o.spatial_order = 4;
    o.relative_tolerance = 1.e-13;
    o.absolute_tolerance = 1.e-11;
    mg::mesh_solver solver(MPI_COMM_WORLD, o, local, fields);
    bool ok = true;
    for (double scale : {1., 0.375}) {
        amplitude = scale;
        const auto r = solver.solve();
        ok &= r.converged;
        for (std::size_t b = 0; b < local.size(); ++b)
            if (!local[b].refined)
                for (int i = -3; i < n + 3; ++i)
                    for (int j = -3; j < n + 3; ++j)
                        for (int k = -3; k < n + 3; ++k)
                            compare(stages[b][((i + 3) * width + j + 3) * width + k + 3],
                                    scale * phi(position(b, i, j, k), tree[first + b].h));
    }
    MPI_Allreduce(MPI_IN_PLACE, &worst, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (!rank)
        std::cout << (adaptive ? "Adaptive " : "Uniform ") << (cuda ? "CUDA" : "CPU")
                  << " max error in volume potential, acceleration and three-layer stage cube: "
                  << worst << '\n';
    return ok && worst < 2.e-8;
}

bool isolated_stage(bool cuda, int rank, int ranks) {
    // One nonempty rank, isolated degree-zero boundary, then remove all mass.
    // Compare all 3 physical ghost layers with an independent 5-point rule.
    std::vector<mg::mesh_block> blocks;
    std::vector<double> out;
    if (rank == ranks - 1) {
        blocks.push_back({0, false});
        out.assign(width * width * width, std::numeric_limits<double>::quiet_NaN());
    }
    double rho = 1.;
    mg::mesh_fields fields;
    fields.density = [&](std::size_t, int, int, int) { return rho; };
    fields.stage_potential = [&](std::size_t) { return out.data(); };
    mg::solve_options o;
    o.hanawa_mullen = true;
    o.cuda = cuda;
    o.boundary_multipole_degree = 0;
    mg::mesh_solver solver(MPI_COMM_WORLD, o, blocks, fields);
    bool ok = solver.solve().converged;
    const double h = 2. / n;
    double worst = 0., quadrature_error = 0.;
    if (!out.empty())
        for (int i = -3; i < n + 3; ++i)
            for (int j = -3; j < n + 3; ++j)
                for (int k = -3; k < n + 3; ++k) {
                    if (i >= 0 && i < n && j >= 0 && j < n && k >= 0 && k < n)
                        continue;
                    const Vec p{-1+(i+.5)*h, -1+(j+.5)*h, -1+(k+.5)*h};
                    const double exact = -8 * boundary_test::monopole_mean(p, h);
                    const double value = out[((i + 3) * width + j + 3) * width + k + 3];
                    const double avg = boundary_test::average(p, h, [](const Vec& x) {
                        return -8/std::sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2]);
                    });
                    quadrature_error = std::max(quadrature_error, std::abs(avg - value));
                    const double diff = std::abs(value - exact);
                    worst = std::isfinite(diff) ? std::max(worst, diff)
                                                : std::numeric_limits<double>::infinity();
                }
    rho = 0.;
    const auto vacuum = solver.solve();
    for (double u : out)
        ok &= u == 0.;
    MPI_Allreduce(MPI_IN_PLACE, &worst, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &quadrature_error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (!rank)
        std::cout << "Isolated monopole stage cube analytic error " << worst
                  << ", quadrature error " << quadrature_error << '\n';
    return ok && vacuum.converged && vacuum.residual == 0 && worst < 2.e-12;
}

bool adaptive_isolated_stage(bool cuda, int rank, int ranks) {
    // Two interior sources, away from both the external and refinement
    // interfaces, so their deposited moments are exactly those of point masses.
    const auto tree = test_tree(true);
    const int first = rank * tree.size() / ranks, end = (rank + 1) * tree.size() / ranks;
    std::vector<mg::mesh_block> local;
    std::vector<std::vector<double>> stages(end - first);
    for (int b = first; b < end; ++b) {
        local.push_back(tree[b].mesh);
        if (!tree[b].mesh.refined)
            stages[b-first].assign(width*width*width, std::numeric_limits<double>::quiet_NaN());
    }
    const double a = (.5*n-1.5)/n, b = (.5*n-.5)/n;
    const std::array<boundary_test::Source, 2> source{{{1., {a,-b,-a}}, {2., {-a,b,a}}}};
    auto centered_source = source;
    Vec origin;
    for (int axis = 0; axis < 3; ++axis) {
        origin[axis] = (source[0].p[axis] + 2*source[1].p[axis])/3;
        for (auto& s : centered_source)
            s.p[axis] -= origin[axis];
    }
    mg::mesh_fields fields;
    fields.density = [&](std::size_t leaf, int i, int j, int k) {
        const auto& block = tree[first+leaf];
        const auto p = cell_center(block, i, j, k);
        for (const auto& s : source)
            if (std::abs(s.p[0]-p[0]) < .25*block.h && std::abs(s.p[1]-p[1]) < .25*block.h &&
                std::abs(s.p[2]-p[2]) < .25*block.h)
                return s.mass/(block.h*block.h*block.h);
        return 0.;
    };
    fields.stage_potential = [&](std::size_t leaf) { return stages[leaf].data(); };
    mg::solve_options options;
    options.hanawa_mullen = true;
    options.cuda = cuda;
    options.boundary_multipole_degree = 8;
    mg::mesh_solver solver(MPI_COMM_WORLD, options, local, fields);
    bool ok = solver.solve().converged;
    double worst = 0.;
    for (int leaf = first; leaf < end; ++leaf) {
        const auto& block = tree[leaf];
        if (block.mesh.refined) continue;
        for (int i = -3; i < n+3; ++i)
            for (int j = -3; j < n+3; ++j)
                for (int k = -3; k < n+3; ++k) {
                    auto p = cell_center(block, i, j, k);
                    if (std::max({std::abs(p[0]), std::abs(p[1]), std::abs(p[2])}) < 1.) continue;
                    for (int d = 0; d < 3; ++d) p[d] -= origin[d];
                    auto field = [&](const Vec& x) { return boundary_test::field(centered_source, x, 8); };
                    const double center = field(p);
                    // Independent seven-point fourth derivative along each axis.
                    // Samples are spaced by a fraction of |p| to limit cancellation.
                    const double delta = .004*std::sqrt(p[0]*p[0] + p[1]*p[1] + p[2]*p[2]);
                    double difference = 0.;
                    constexpr double coeff[] = {-6.5, 2., -1./6};
                    for (int axis = 0; axis < 3; ++axis)
                        for (int m = 1; m <= 3; ++m) {
                            auto left = p, right = p;
                            left[axis] -= m*delta;
                            right[axis] += m*delta;
                            difference += coeff[m-1]*((field(left)-center) + (field(right)-center));
                        }
                    const double ref = center - std::pow(block.h/delta, 4)*difference/2880;
                    const double value = stages[leaf-first][((i+3)*width+j+3)*width+k+3];
                    const double error = std::abs(value-ref);
                    ok &= std::isfinite(error);
                    worst = std::max(worst, error);
                }
    }
    MPI_Allreduce(MPI_IN_PLACE, &worst, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (!rank) std::cout << "Adaptive degree-8 exterior stage cube max error " << worst << '\n';
    return ok && worst < 1.e-9;
}
}
int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    int ok = 1;
    try {
        const bool cuda = argc == 2 && std::string_view(argv[1]) == "--cuda";
        if (argc != 1 && !cuda)
            throw std::invalid_argument("Expected optional --cuda");
        ok = test(false, cuda, rank, ranks);
        ok &= test(true, cuda, rank, ranks);
        ok &= isolated_stage(cuda, rank, ranks);
        if constexpr (n >= 8)
            ok &= adaptive_isolated_stage(cuda, rank, ranks);
        if (!rank) {
            ok &= boundary_test::deep_wall_monopole();
            ok &= boundary_test::row_convergence<0>();
            ok &= boundary_test::row_convergence<8>();
            ok &= boundary_test::row_convergence<mg::max_boundary_multipole_degree>();
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        ok = 0;
    }
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Finalize();
    return ok ? 0 : 1;
}
