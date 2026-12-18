// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/monopole_interactions/kernel/monopole_kernel_templates.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

namespace {
using namespace octotiger::fmm;

void expand(const double (&s)[16], double (&m)[20]) {
    std::copy_n(s, 9, m);
    m[9] = -s[4] - s[7];
    std::copy_n(s + 9, 5, m + 10);
    m[15] = -s[9] - s[12];
    m[16] = s[14];
    m[17] = s[15];
    m[18] = -s[10] - s[14];
    m[19] = -s[11] - s[15];
}

void compare(double compact, double cartesian, double unit, int component) {
    const auto error = std::abs(compact - cartesian) * unit;
    const auto scale = std::max(1.0, std::abs(cartesian) * unit);
    if (!(error <= 128 * std::numeric_limits<double>::epsilon() * scale)) {
        std::cerr << "Component " << component << ", direct " << compact
                  << ", Cartesian " << cartesian << ", scaled error " << error << '\n';
        throw std::runtime_error("STF interaction differs from Cartesian reference");
    }
}

template <bool Rho, int Size, int Planes>
void interact(double (&x)[3], double (&y)[3], double (&source)[Planes], double (&target)[Planes],
    double (&local)[Size], double (&correction)[3]) {
    auto max = [](double a, double b) { return std::max(a, b); };
    if constexpr (Size == 20 && Rho)
        multipole_interactions::compute_kernel_rho(x, y, source, local, correction, target, max);
    else if constexpr (Size == 20)
        multipole_interactions::compute_kernel_non_rho(x, y, source, local, max);
    else if constexpr (Rho)
        monopole_interactions::compute_kernel_p2m_rho(x, y, source, local, correction, max);
    else
        monopole_interactions::compute_kernel_p2m_non_rho(x, y, source, local, max);
}

template <bool Rho, int Size>
void check(double (&x)[3], double (&y)[3], double radius, double (&source)[16], double (&target)[16]) {
    double source20[20], target20[20];
    expand(source, source20);
    expand(target, target20);
    double direct[Size], reference[Size];
    double direct_c[3], reference_c[3];
    for (int d = 0; d < Size; ++d) direct[d] = reference[d] = 0.125;
    for (int d = 0; d < 3; ++d) direct_c[d] = reference_c[d] = -0.25;
    interact<Rho>(x, y, source, target, direct, direct_c);
    interact<Rho>(x, y, source20, target20, reference, reference_c);
    // Potential and its derivatives scale as 1/r, 1/r², 1/r³ and 1/r⁴.
    double unit = radius;
    for (int d = 0; d < Size; ++d) {
        if (d == 1 || d == 4 || d == 10) unit *= radius;
        compare(direct[d], reference[d], unit, d);
    }
    if constexpr (Rho) {
        for (int d = 0; d < 3; ++d) compare(direct_c[d], reference_c[d], radius * radius, d);
    }
}
} // namespace

int main() {
    std::mt19937 rng(32145);
    std::uniform_real_distribution<double> sample(-1.0, 1.0);
    for (double separation : {0.0, 1e-12, 1e-10, 3e-9, 0.75, 3.0}) {
        for (int trial = 0; trial < 100; ++trial) {
            double x[3], y[3];
            for (int d = 0; d < 3; ++d) {
                x[d] = separation * sample(rng);
                y[d] = separation * sample(rng);
            }
            const double radius = std::max(1e-10, std::hypot(x[0]-y[0], x[1]-y[1], x[2]-y[2]));
            double source[16], target[16];
            double unit = 1.0;
            for (int c = 0; c < 16; ++c) {
                if (c == 1 || c == 4 || c == 9) unit *= radius;
                source[c] = unit * sample(rng);
                target[c] = unit * sample(rng);
            }
            target[0] = 2.0 + sample(rng);
            check<true, 20>(x, y, radius, source, target);
            check<false, 20>(x, y, radius, source, target);
            check<true, 4>(x, y, radius, source, target);
            check<false, 4>(x, y, radius, source, target);
        }
    }
}
