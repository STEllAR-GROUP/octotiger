// Differentiate the n=3 radial reference at vertices and cell centers of the same mesh.
#include "polytrope.hpp"
#include <charconv>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace {
// The finest eighth-order errors are below double-precision differencing noise.
using Real = long double;
using ReferenceStar = Polytrope3<Real, 8192>;
using Errors = std::array<Real, 4>;

Errors gradient_errors(const ReferenceStar& star, int n, bool vertices) {
    const Real h = Real(2) / n;
    const int last = vertices ? n / 2 : n / 2 - 1;
    const auto coordinate = [h, vertices](int i) { return (vertices ? Real(i) : i + 0.5L) * h; };
    const auto weight = [last, vertices](int i) {
        return vertices && (i == 0 || i == last) ? 0.5 : 1.;
    };
    Real norm = 0.;
    Errors error{};
    // Reflection and permutation symmetry reduce the vector L2 norm to one
    // component in an octant, with j <= k. Boundary vertices get half weight.
    std::vector<Real> line;
    line.reserve(last + 9);
    for (int k = 0; k <= last; ++k) {
        for (int j = 0; j <= k; ++j) {
            const Real y = coordinate(j), z = coordinate(k), yz2 = y * y + z * z;
            const Real area = weight(j) * weight(k) * (j == k ? 1. : 2.);
            line.clear();
            for (int i = -4; i <= last + 4; ++i)
                line.push_back(star.field(yz2 + coordinate(i) * coordinate(i))[0]);
            for (int i = 0; i <= last; ++i) {
                const Real x = coordinate(i), w = area * weight(i);
                const Real exact = x * star.field(yz2 + x * x)[1];
                const Real* u = &line[i + 4];
                const Real d1 = u[1] - u[-1], d2 = u[2] - u[-2], d3 = u[3] - u[-3], d4 = u[4] - u[-4];
                const Errors gradient = {d1 / 2, (8 * d1 - d2) / 12, (45 * d1 - 9 * d2 + d3) / 60,
                                         (672 * d1 - 168 * d2 + 32 * d3 - 3 * d4) / 840};
                norm += w * exact * exact;
                for (int s = 0; s < 4; ++s) {
                    const Real diff = -gradient[s] / h - exact;
                    error[s] += w * diff * diff;
                }
            }
        }
    }
    for (Real& e : error)
        e = std::sqrt(e / norm);
    return error;
}
}

int main(int argc, char** argv) {
    int finest = 512;
    if (argc == 2) {
        const std::string_view arg(argv[1]);
        const auto value = std::from_chars(arg.data(), arg.data() + arg.size(), finest);
        if (value.ec != std::errc{} || value.ptr != arg.data() + arg.size())
            finest = 0;
    }
    if (argc > 2 || finest < 128 || (finest & (finest - 1)) != 0) {
        std::cerr << "Usage: multigrid_gravity_polytrope_gradients [finest power of two >= 128]\n";
        return 2;
    }
    const ReferenceStar star(0.6);
    bool passed = true;
    std::cout << "Cells/axis  relative L2 acceleration (orders 2, 4, 6, 8)  observed orders\n";
    for (bool vertices : {false, true}) {
        Errors previous{};
        for (int n = 64;; n *= 2) {
            const auto error = gradient_errors(star, n, vertices);
            std::cout << (vertices ? "Vertex " : "Cell ") << n << std::scientific
                      << std::setprecision(6);
            for (const Real e : error)
                std::cout << "  " << e;
            if (n > 64) {
                for (int s = 0; s < 4; ++s) {
                    const Real order = std::log2(previous[s] / error[s]);
                    std::cout << "  " << std::fixed << std::setprecision(3) << order;
                    // On the regression meshes the smooth core dominates the L2 norm.
                    // Finer optional meshes can reach the surface or roundoff limit.
                    passed &= std::isfinite(order) && (n > 256 || std::abs(order - 2 * (s + 1)) < 0.6);
                }
            }
            std::cout << std::endl;
            previous = error;
            if (n == finest)
                break;
        }
    }
    return passed ? 0 : 1;
}
