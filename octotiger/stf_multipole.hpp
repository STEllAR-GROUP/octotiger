// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/fmm_field.hpp"

#include <array>
#include <cstddef>

namespace stf {
// Taylor order with at most one z index: mass, x/y/z, xx/xy/xz/yy/yz,
// then xxx/xxy/xxz/xyy/xyz/yyy/yyz.
inline constexpr std::size_t component_count = 16;

struct component_terms {
    int first;
    int second;
};

// A pair denotes minus the sum of the two stored components (zero trace).
inline constexpr component_terms terms[20] = {
    {0,-1}, {1,-1}, {2,-1}, {3,-1}, {4,-1}, {5,-1}, {6,-1}, {7,-1}, {8,-1}, {4,7},
    {9,-1}, {10,-1}, {11,-1}, {12,-1}, {13,-1}, {9,12}, {14,-1}, {15,-1}, {10,14}, {11,15}
};

template <class Read>
inline auto cartesian_component(std::size_t raw, Read&& read) {
    const auto term = terms[raw];
    if (term.second < 0) return read(term.first);
    return -read(term.first) - read(term.second);
}

// Project m x_i x_j and m x_i x_j x_k directly for a leaf point mass.
template <class T>
inline void translate_point(std::array<T, component_count>& a, const std::array<T, 3>& x) {
    const T& mass = a[0];
    a[1] = mass * x[0];
    a[2] = mass * x[1];
    a[3] = mass * x[2];
    const T xx = a[1] * x[0];
    const T yy = a[2] * x[1];
    const T trace = xx + yy + a[3] * x[2];
    const T third = trace * (1.0 / 3.0);
    const T fifth = trace * (1.0 / 5.0);
    a[4] = xx - third;
    a[5] = a[1] * x[1];
    a[6] = a[1] * x[2];
    a[7] = yy - third;
    a[8] = a[2] * x[2];
    a[9] = x[0] * (xx - 3.0 * fifth);
    a[10] = x[1] * (xx - fifth);
    a[11] = x[2] * (xx - fifth);
    a[12] = x[0] * (yy - fifth);
    a[13] = x[2] * a[5];
    a[14] = x[1] * (yy - 3.0 * fifth);
    a[15] = x[2] * (yy - fifth);
}

// Translate STF moments in place. The cubic increment is the symmetric sum
// C_ij x_k + C_jk x_i + C_ki x_j, with C = Q + sym[(p + m x/3) x].
template <class T>
inline void translate_moments(std::array<T, component_count>& a, const std::array<T, 3>& x) {
    const T mass_third = a[0] * (1.0 / 3.0);
    const T mx = mass_third * x[0];
    const T my = mass_third * x[1];
    const T mz = mass_third * x[2];
    const T bx = a[1] + mx;
    const T by = a[2] + my;
    const T bz = a[3] + mz;
    const T bxx = bx * x[0];
    const T byy = by * x[1];
    const T bzz = bz * x[2];
    const T bxy = bx * x[1] + by * x[0];
    const T bxz = bx * x[2] + bz * x[0];
    const T byz = by * x[2] + bz * x[1];
    const T cxx = a[4] + bxx;
    const T cxy = a[5] + 0.5 * bxy;
    const T cxz = a[6] + 0.5 * bxz;
    const T cyy = a[7] + byy;
    const T cyz = a[8] + 0.5 * byz;
    const T czz = -a[4] - a[7] + bzz;
    const T trace = bxx + byy + bzz;
    // Trace the cubic increment once and subtract its three Kronecker terms.
    const T tx = (trace * x[0] + 2.0 * (cxx*x[0] + cxy*x[1] + cxz*x[2])) * 0.2;
    const T ty = (trace * x[1] + 2.0 * (cxy*x[0] + cyy*x[1] + cyz*x[2])) * 0.2;
    const T tz = (trace * x[2] + 2.0 * (cxz*x[0] + cyz*x[1] + czz*x[2])) * 0.2;
    a[9]  += 3.0 * (cxx * x[0] - tx);
    a[10] += cxx * x[1] + 2.0 * cxy * x[0] - ty;
    a[11] += cxx * x[2] + 2.0 * cxz * x[0] - tz;
    a[12] += cyy * x[0] + 2.0 * cxy * x[1] - tx;
    a[13] += cxy * x[2] + cxz * x[1] + cyz * x[0];
    a[14] += 3.0 * (cyy * x[1] - ty);
    a[15] += cyy * x[2] + 2.0 * cyz * x[1] - tz;

    const T xx = mx * x[0];
    const T yy = my * x[1];
    const T quadrupole_trace = (2.0 * trace + xx + yy + mz * x[2]) * (1.0 / 3.0);
    a[4] += 2.0 * bxx + xx - quadrupole_trace;
    a[5] += bxy + mx * x[1];
    a[6] += bxz + mx * x[2];
    a[7] += 2.0 * byy + yy - quadrupole_trace;
    a[8] += byz + my * x[2];
    a[1] += a[0] * x[0];
    a[2] += a[0] * x[1];
    a[3] += a[0] * x[2];
}
} // namespace stf

inline real multipole_component(const multipole_field& field, std::size_t raw, std::size_t cell) {
    if (field.components() == 20 || field.components() == 29 || field.components() == 40) return field(raw, cell);
    return stf::cartesian_component(raw, [&](std::size_t c) { return field(c, cell); });
}
