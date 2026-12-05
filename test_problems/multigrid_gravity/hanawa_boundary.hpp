// Independent references for the isolated, volume-averaged boundary.
#pragma once

#include "src/multigrid_gravity/poisson/hanawa_boundary_rows.hpp"
#include "src/multigrid_gravity/poisson/spherical_harmonics.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>

namespace boundary_test {
using Vec = std::array<double, 3>;
struct Source {
    double mass;
    Vec p;
};

// Closed form of (1 - h^4 sum_d D_d^4/2880)/r.
inline double monopole_mean(const Vec& p, double h) {
    const double inv_r = 1./std::hypot(p[0], p[1], p[2]);
    double sum4 = 0.;
    for (double x : p) sum4 += std::pow(x*inv_r, 4);
    return inv_r * (1. - std::pow(h*inv_r, 4)*(105.*sum4 - 63.)/2880.);
}

inline bool deep_wall_monopole() {
    namespace detail = octotiger::multigrid::detail;
    constexpr int degree = octotiger::multigrid::max_boundary_multipole_degree;
    constexpr double h = 0x1p-30;
    const std::array<double, (degree+1)*(degree+1)-4> moments{};
    // First two targets approach a wall source. The third is on the same
    // near-source row, many cell widths away; the last is on a distant plane.
    const Vec targets[] = {{0, 0, h}, {.5*h, -.25*h, h}, {.75, -.25*h, h}, {.36, -.47, .58}};
    double worst = 0.;
    for (double mass : {0x1p-950, 1., 0x1p850}) {
        const detail::hanawa_boundary_rows<degree> expansion(mass, moments.data(), h);
        for (int axis = 0; axis < 3; ++axis)
            for (const auto& p : targets) {
                const double actual = expansion.plane(axis, p[2]).line(p[1])(p[0]);
                const double relative = std::abs(actual/(mass*monopole_mean(p, h)) - 1.);
                if (!std::isfinite(relative)) return false;
                worst = std::max(worst, relative);
            }
    }
    std::cout << "Deep-wall degree " << degree << " monopole max relative error " << worst << '\n';
    return worst < 1.e-12;
}

// Sources and targets relative to the center of mass. Compute the truncated
// field from the Legendre addition theorem, independent of the (l,m) basis.
inline double field(const std::array<Source, 2>& sources, const Vec& p, int degree) {
    const double r2 = p[0]*p[0] + p[1]*p[1] + p[2]*p[2];
    double potential = 0.;
    for (const auto& [mass, s] : sources) {
        const double dot = (p[0]*s[0] + p[1]*s[1] + p[2]*s[2]) / r2;
        const double scale = (s[0]*s[0] + s[1]*s[1] + s[2]*s[2]) / r2;
        double prev = 1., term = dot, sum = degree == 0 ? 1. : 1. + dot;
        for (int l = 2; l <= degree; ++l) {
            const double next = ((2*l-1)*dot*term - (l-1)*scale*prev) / l;
            sum += next;
            prev = term;
            term = next;
        }
        potential -= mass * sum;
    }
    return potential / std::sqrt(r2);
}

template<class F>
double average(const Vec& center, double h, F f) {
    constexpr double q[] = {-.906179845938664, -.538469310105683, 0, .538469310105683, .906179845938664};
    constexpr double weight[] = {.118463442528095, .239314335249683, .284444444444444, .239314335249683, .118463442528095};
    double sum = 0.;
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j)
            for (int k = 0; k < 5; ++k)
                sum += weight[i]*weight[j]*weight[k] * f(Vec{center[0] + .5*h*q[i],
                    center[1] + .5*h*q[j], center[2] + .5*h*q[k]});
    return sum;
}

// Exercise every sweep direction and verify the correction against direct
// cell integration. Halving h should reduce the remaining error by 2^6.
template<int Degree>
bool row_convergence() {
    namespace detail = octotiger::multigrid::detail;
    const std::array<Source, 2> src{{{1., {.32, -.18, .22}}, {2., {-.16, .09, -.11}}}};
    std::array<double, Degree < 2 ? 0 : (Degree+1)*(Degree+1)-4> moments{};
    for (const auto& [mass, p] : src)
        detail::sfmm::spherical_regular_harmonic<double, Degree>(p[0], p[1], p[2], mass,
            [&](int index, double term) { moments[index-4] += term; });
    for (int l = 2; l <= Degree; ++l)
        for (int m = 1; m <= l; ++m) {
            moments[l*(l+1)+m-4] *= 2;
            moments[l*(l+1)-m-4] *= 2;
        }
    const Vec p{.71, -.33, .29};
    double previous = 0.;
    bool ok = true;
    std::cout << "Isolated degree " << Degree << " row errors";
    for (double h : {.1, .05, .025}) {
        const detail::hanawa_boundary_rows<Degree> expansion(3., moments.data(), h);
        const double ref = average(p, h, [&](const Vec& x) { return field(src, x, Degree); });
        double worst = 0.;
        for (int axis = 0; axis < 3; ++axis) {
            const auto plane = expansion.plane(axis, p[(axis+2)%3]);
            const auto row = plane.line(p[(axis+1)%3]);
            const double error = std::abs(-row(p[axis]) - ref);
            ok &= std::isfinite(error);
            worst = std::max(worst, error);
        }
        std::cout << ' ' << worst;
        if (previous > 0.)
            ok &= previous > 45*worst && previous < 85*worst;
        previous = worst;
    }
    std::cout << '\n';
    return ok;
}
} // namespace boundary_test
