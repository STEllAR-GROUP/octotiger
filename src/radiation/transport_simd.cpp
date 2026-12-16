// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/radiation/transport.hpp"
#include "octotiger/defs.hpp"
#include "octotiger/common_kernel/kokkos_simd.hpp"
#include "octotiger/unitiger/safe_real.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <memory>
#include <vector>
#include "octotiger/unitiger/cell_geometry.hpp"

#if !defined(HPX_COMPUTE_DEVICE_CODE)
namespace octotiger { namespace radiation {
namespace {
using geometry = cell_geometry<NDIM, INX>;
static_assert(geometry::H_NX == RAD_NX && NDIM == 3 && NRF == 4);
using SIMD_NAMESPACE::any_of;
using SIMD_NAMESPACE::choose;
using SIMD_NAMESPACE::max;
using SIMD_NAMESPACE::min;
using SIMD_NAMESPACE::sqrt;
constexpr SIMD_NAMESPACE::element_aligned_tag unaligned{};
constexpr int lo = RAD_BW, hi = RAD_BW + INX;
using primitives = std::array<const double*, NRF>;
template<class V> using moments = std::array<V, NRF>;

// Only the final partial row of z faces needs strided lanes. Keep the
// ordinary unit-stride loads and stores on the rest of the block.
template<int spacing, class V>
inline V load_lanes(const double* p) {
    if constexpr (spacing == 1) {
        return V(p, unaligned);
    } else {
        double lanes[V::size()];
        for (int i = 0; i < V::size(); ++i) lanes[i] = p[i * spacing];
        return V(lanes, unaligned);
    }
}

template<int spacing, class V>
inline void store_lanes(double* p, const V& value) {
    if constexpr (spacing == 1) {
        value.copy_to(p, unaligned);
    } else {
        double lanes[V::size()];
        value.copy_to(lanes, unaligned);
        for (int i = 0; i < V::size(); ++i) p[i * spacing] = lanes[i];
    }
}

// minmod(2a, 2b, (a+b)/2), including stencils with a flat side.
template<class V>
inline V slope(V a, V b) {
    const V mid = 0.5 * (a + b);
    return max(V(0.), min(2. * min(a, b), mid)) + min(V(0.), max(2. * max(a, b), mid));
}

// Return both parabolic endpoints. The first is in direction d, the
// second in direction 26-d. Use the scalar limiter's ordering for ties.
template<int spacing, class V>
inline void reconstruct(const primitives& u, int i, int d, moments<V>& near, moments<V>& far) {
    const int step = geometry::direction()[d];
    for (int f = 0; f < NRF; ++f) {
        const auto* p = u[f] + i;
        const V mm = load_lanes<spacing, V>(p + 2 * step);
        const V m = load_lanes<spacing, V>(p + step);
        const V q = load_lanes<spacing, V>(p);
        const V a = load_lanes<spacing, V>(p - step);
        const V aa = load_lanes<spacing, V>(p - 2 * step);
        const V center = slope(m - q, q - a);
        const V l = 0.5 * (q + m) + (1. / 6.) * (center - slope(mm - m, m - q));
        const V r = 0.5 * (a + q) + (1. / 6.) * (slope(q - a, a - aa) - center);
        const auto below = d < 13 ? r < q : l < q;
        const auto above = d < 13 ? q < l : q < r;
        const auto flat = (below && !above) || (!below && above);
        const V delta = r - l;
        const V limit = delta * delta / 6.;
        const V curve = delta * (q - 0.5 * (r + l));
        near[f] = choose(flat, q, choose(limit < curve, 3. * q - 2. * r, l));
        far[f] = choose(flat, q, choose(curve < -limit, 3. * q - 2. * l, r));
    }
}

template<class V>
inline void conserve(moments<V>& q, double c) {
    // This right fold matches the vector bound on the scalar F/E traces.
    const V norm2 = q[1] * q[1] + (q[2] * q[2] + q[3] * q[3]);
    const auto outside = V(c * c) < norm2;
    if (any_of(outside)) {
        const V cap = (1. - 2. * std::numeric_limits<double>::epsilon()) * c;
        const V factor = choose(outside, cap / sqrt(choose(outside, norm2, V(1.))), V(1.));
        for (int f = 1; f < NRF; ++f) q[f] *= factor;
    }
    for (int f = 1; f < NRF; ++f) q[f] *= q[0];
}

template<int spacing, class V>
inline V dissipation(const transport_block& b, int l, int r, V el, V er) {
    const V tau = b.tau ? min(load_lanes<spacing, V>(b.tau + l), load_lanes<spacing, V>(b.tau + r))
                        : V(b.uniform_tau);
    const auto thick = V(1.) < tau;
    if (!any_of(thick)) return V(1.);
    const V faint = min(el, er);
    const V cap = b.c * faint;
    V f2 = 0.;
    for (int f = 1; f < NRF; ++f) {
        const V flux = choose(er < el, load_lanes<spacing, V>(b.u[f] + l), load_lanes<spacing, V>(b.u[f] + r));
        f2 += flux * flux;
    }
    const auto resolved = !(18. * faint < max(el, er) - faint) && !(cap * cap < f2);
    const V inv = V(1.) / choose(thick && resolved, tau, V(1.));
    return inv * inv;
}

template<class V> struct physical_flux {
    moments<V> flux;
    V minus, plus;
};

template<int axis, class V>
inline physical_flux<V> m1(const moments<V>& q, V vg, double c) {
    const V inv = V(1.) / (c * q[0]);
    V f2 = 0.;
    for (int f = 1; f < NRF; ++f) {
        const V x = q[f] * inv;
        f2 += x * x;
    }
    const V fn = q[axis + 1] * inv;
    const V s = sqrt(4. - 3. * min(f2, V(1.)));
    const V beta = 3. * fn / (2. + s);
    const V spread = sqrt(max((2. / 3.) * (s - 1.) * (s - fn * beta), V(0.)));
    const V speed = c / s;
    physical_flux<V> p;
    p.minus = speed * (fn - spread) - vg;
    p.plus = speed * (fn + spread) - vg;
    p.flux[0] = q[axis + 1] - vg * q[0];
    for (int f = 1; f < NRF; ++f) p.flux[f] = (c * beta - vg) * q[f];
    p.flux[axis + 1] += c * c * q[0] * ((s - 1.) / 3.);
    return p;
}

template<int axis, class V>
inline void accumulate(moments<V>& sum, const moments<V>& left, const moments<V>& right,
    V el, V er, V viscosity, V vg, double c, double weight) {
    const auto l = m1<axis>(left, vg, c);
    const auto r = m1<axis>(right, vg, c);
    const V plus = max(max(r.plus, l.plus), V(0.));
    const V minus = min(min(r.minus, l.minus), V(0.));
    const V product = plus * minus;
    const V gap = plus - minus;
    const auto tangent = gap == V(0.);
    const V denominator = choose(tangent, V(1.), gap);
    for (int f = 0; f < NRF; ++f) {
        const V central = plus * l.flux[f] - minus * r.flux[f];
        const V jump = right[f] - left[f];
        V flux = (central + product * (f == 0 ? viscosity * jump : jump)) / denominator;
        flux = choose(tangent, 0.5 * (l.flux[f] + r.flux[f]), flux);
        if (f == 0) {
            const V budget = 0.5 * max(plus, -minus);
            const V lower = -budget * er, upper = budget * el;
            const auto cap = (viscosity < V(1.)) && (minus < V(0.)) && (V(0.) < plus)
                && ((flux < lower) || (upper < flux));
            if (any_of(cap)) {
                const V hll = (central + product * jump) / denominator;
                flux = choose(cap, min(max(flux, min(lower, hll)), max(upper, hll)), flux);
            }
        }
        sum[f] += weight * flux;
    }
}

// For x and y, carry each outgoing trace to the next face, reversing
// its two transverse offsets.
// For z, the two neighbors are in overlapping packs, so reconstruct
// directly on each side. Never materialize the 27-direction grid.
template<int axis, class V, int spacing = 1>
void sweep(const transport_block& b, const primitives& u, int start) {
    constexpr int stride = geometry::H_DN[axis];
    constexpr int points = geometry::NFACEDIR;
    constexpr int count = axis == 2 ? 1 : INX + 1;
    std::array<moments<V>, points> carry;
    if constexpr (axis != 2) {
        for (int p = 0; p < points; ++p) {
            moments<V> unused;
            const int d = geometry::face_pts()[axis][p];
            reconstruct<spacing>(u, start - stride, d, unused, carry[p == 0 ? 0 : points - p]);
        }
    }
    for (int n = 0; n < count; ++n) {
        const int i = start + n * stride;
        const V el = load_lanes<spacing, V>(b.u[0] + i - stride);
        const V er = load_lanes<spacing, V>(b.u[0] + i);
        const V viscosity = dissipation<spacing>(b, i - stride, i, el, er);
        moments<V> sum{V(0.), V(0.), V(0.), V(0.)};
        for (int p = 0; p < points; ++p) {
            const int d = geometry::face_pts()[axis][p];
            moments<V> left, right;
            if constexpr (axis == 2) {
                moments<V> unused;
                reconstruct<spacing>(u, i - stride, d + 18, left, unused);
                reconstruct<spacing>(u, i, d, right, unused);
            } else {
                // Alternate the storage order to reuse each slot immediately.
                const int slot = (n % 2 && p) ? points - p : p;
                left = carry[slot];
                reconstruct<spacing>(u, i, d, right, carry[slot]);
            }
            conserve(left, b.c);
            conserve(right, b.c);
            V vg = 0.;
            if constexpr (axis != 2) {
                const V x = load_lanes<spacing, V>(b.x[1 - axis] + i);
                vg = (axis == 0 ? -b.omega : b.omega) * (x + 0.5 * geometry::xloc()[d][1 - axis] * b.dx);
            }
            accumulate<axis>(sum, left, right, el, er, viscosity, vg, b.c, geometry::face_weight()[p]);
        }
        for (int f = 0; f < NRF; ++f) store_lanes<spacing>(b.flux[axis][f] + i, sum[f]);
    }
}

template<int axis, int count = INX, int spacing = 1>
void row(const transport_block& b, const primitives& u, int start) {
    constexpr int lanes = host_simd_t::size();
    constexpr int vector_end = count - count % lanes;
    for (int i = 0; i < vector_end; i += lanes)
        sweep<axis, host_simd_t, spacing>(b, u, start + i * spacing);
    for (int i = vector_end; i < count; ++i)
        sweep<axis, device_simd_t>(b, u, start + i * spacing);
}
} // namespace

void simd_transport(const transport_block& b) {
    // Scratch is local to this synchronous call on the worker. Borrow E and
    // convert just the other three fields once for all stencils and axes.
    static thread_local std::unique_ptr<double[]> ratios(new double[3 * RAD_N3]);
#ifndef NDEBUG
    std::fill_n(ratios.get(), 3 * RAD_N3, std::numeric_limits<double>::signaling_NaN());
#endif
    using V = host_simd_t;
    constexpr int vector_end = RAD_N3 - RAD_N3 % V::size();
    for (int i = 0; i < vector_end; i += V::size()) {
        const V inv = V(1.) / V(b.u[0] + i, unaligned);
        for (int f = 0; f < 3; ++f) {
            (V(b.u[f + 1] + i, unaligned) * inv).copy_to(ratios.get() + f * RAD_N3 + i, unaligned);
        }
    }
    for (int i = vector_end; i < RAD_N3; ++i) {
        const double inv = 1. / b.u[0][i];
        for (int f = 0; f < 3; ++f) ratios[f * RAD_N3 + i] = b.u[f + 1][i] * inv;
    }
    const primitives u{b.u[0], ratios.get(), ratios.get() + RAD_N3, ratios.get() + 2 * RAD_N3};
    for (int j = lo; j < hi; ++j) {
        row<0>(b, u, rindex(lo, j, lo));
        row<1>(b, u, rindex(j, lo, lo));
        // Pack complete z vectors first. For the leftover z faces, group
        // adjacent y rows so even the last face uses a full vector.
        constexpr int packed = INX + 1 - (INX + 1) % V::size();
        for (int y = lo; y < hi; ++y) row<2, packed>(b, u, rindex(j, y, lo));
        for (int z = lo + packed; z <= hi; ++z)
            row<2, INX, geometry::H_DNY>(b, u, rindex(j, lo, z));
    }
}
}} // namespace octotiger::radiation
#endif
