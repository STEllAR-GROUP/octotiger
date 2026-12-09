// Scalar solid-harmonic kernels from Dominic Marcello's spherical_fmm,
// src/test.cpp (spherical_regular_harmonic and spherical_singular_harmonic),
// revision ecaf0e041ff3c3b1be8e4147b632034753b16d2e.
#pragma once

#include "octotiger/gravity/multigrid_options.hpp"

#include <array>
#include <cmath>
#include <cstddef>

namespace octotiger::multigrid::detail::sfmm {

// 1/(n²-m²) and 1/(2m) in the regular harmonic kernel. Keep division out
// of the per-cell recurrence even for compilers that do not unroll the loops.
template<class T>
inline constexpr auto inverse_integer = [] {
    std::array<T, max_boundary_multipole_degree * max_boundary_multipole_degree + 1> inv{};
    for (std::size_t k = 1; k < inv.size(); ++k) inv[k] = T(1) / T(k);
    return inv;
}();

// Both upstream kernels have the same (n,m) traversal. Keep the complex
// diagonal and two real recurrence terms for each column, streaming completed
// harmonics to the caller in place of a per-cell triangular complex array.
template<bool Singular, class T, int Degree, class Visit>
inline void solid_harmonics(T x, T y, T z, T r2, T diagonal_real, Visit visit) {
    static_assert(Degree >= 0 && Degree <= max_boundary_multipole_degree);
    T diagonal_imag = 0;
    for (int m = 0; m <= Degree; ++m) {
        if (m > 0) {
            const T factor = Singular ? T(2 * m - 1) : inverse_integer<T>[2 * m];
            const T real = (diagonal_real * x - diagonal_imag * y) * factor;
            diagonal_imag = (diagonal_real * y + diagonal_imag * x) * factor;
            diagonal_real = real;
        }
        auto emit = [&](int n, T value) {
            // Store Re at n(n+1)+m and Im at n(n+1)-m.
            if (n < 2) return; // mass and center of mass are already known
            const int center = n * (n + 1);
            visit(center + m, value * diagonal_real);
            if (m != 0) visit(center - m, value * diagonal_imag);
        };
        emit(m, T(1));
        if (m == Degree) break;
        T previous = 1;
        T current = Singular ? T(2 * m + 1) * z : z;
        emit(m + 1, current);
        for (int n = m + 2; n <= Degree; ++n) {
            T next;
            if constexpr (Singular) {
                next = T(2 * n - 1) * z * current
                    - T((n - 1) * (n - 1) - m * m) * r2 * previous;
            } else {
                next = inverse_integer<T>[n * n - m * m]
                    * (T(2 * n - 1) * z * current - r2 * previous);
            }
            emit(n, next);
            previous = current;
            current = next;
        }
    }
}

// Include the point source's weight in the initial regular harmonic.
template<class T, int Degree, class Visit>
inline void spherical_regular_harmonic(T x, T y, T z, T weight, Visit visit) {
    solid_harmonics<false, T, Degree>(x, y, z, x*x + y*y + z*z, weight, visit);
}

// The singular harmonics at the target use the inverted coordinates.
// Return the degree-zero harmonic separately for the known monopole.
template<class T, int Degree, class Visit>
inline T spherical_singular_harmonic(T x, T y, T z, Visit visit) {
    const T inverse_r2 = T(1) / (x*x + y*y + z*z);
    const T inverse_r = std::sqrt(inverse_r2);
    if constexpr (Degree >= 2) {
        solid_harmonics<true, T, Degree>(x * inverse_r2, y * inverse_r2,
            z * inverse_r2, inverse_r2, inverse_r, visit);
    }
    return inverse_r;
}

} // namespace octotiger::multigrid::detail::sfmm
