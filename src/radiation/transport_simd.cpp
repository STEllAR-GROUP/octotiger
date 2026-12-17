// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/radiation/transport.hpp"
#include "octotiger/defs.hpp"
#include "octotiger/common_kernel/kokkos_simd.hpp"

#include <array>
#include <limits>

#if !defined(HPX_COMPUTE_DEVICE_CODE)
namespace octotiger { namespace radiation {
namespace {
static_assert(RAD_BW >= 2 && NDIM == 3 && NRF == 4);
using SIMD_NAMESPACE::any_of;
using SIMD_NAMESPACE::choose;
using SIMD_NAMESPACE::max;
using SIMD_NAMESPACE::min;
using SIMD_NAMESPACE::sqrt;
constexpr SIMD_NAMESPACE::element_aligned_tag unaligned{};
constexpr int lo = RAD_BW, hi = RAD_BW + INX;
template<class V> using moments = std::array<V, NRF>;

// A packet advances along parallel lines. Lanes are contiguous in z
// except for the z sweep, where they span adjacent y rows.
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

template<int spacing, class V>
inline moments<V> primitives(const transport_block& b, int i) {
    moments<V> q;
    q[0] = load_lanes<spacing, V>(b.u[0] + i);
    const V inv = V(1.) / q[0];
    for (int f = 1; f < NRF; ++f) q[f] = load_lanes<spacing, V>(b.u[f] + i) * inv;
    return q;
}

// Half of the van Leer harmonic slope. At extrema and flat sides the
// slope vanishes. Keep the division valid for every inactive SIMD lane.
template<class V>
inline V half_slope(V a, V b) {
    const auto same = ((V(0.) < a) && (V(0.) < b)) || ((a < V(0.)) && (b < V(0.)));
    if (!any_of(same)) return V(0.);
    return choose(same, (a * b) / choose(same, a + b, V(1.)), V(0.));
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
inline physical_flux<V> m1(const moments<V>& q, V vg, double c, V pressure_energy) {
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
    p.flux[axis + 1] += c * c * pressure_energy * ((s - 1.) / 3.);
    return p;
}

template<int axis, int spacing, class V>
inline void hll(const transport_block& b, int i, const moments<V>& left, const moments<V>& right,
    V el, V er, V viscosity, V vg) {
    const double c = b.c;
    // Recover the centered pressure gradient as optical depth grows.
    // Limiting E at a smooth maximum otherwise biases the implicit drag.
    const V center = 0.5 * (el + er);
    const V thick = 1. - viscosity;
    const auto l = m1<axis>(left, vg, c, left[0] + thick * (center - left[0]));
    const auto r = m1<axis>(right, vg, c, right[0] + thick * (center - right[0]));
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
                const V base = (central + product * jump) / denominator;
                flux = choose(cap, min(max(flux, min(lower, base)), max(upper, base)), flux);
            }
        }
        store_lanes<spacing>(b.flux[axis][f] + i, flux);
    }
}

// Slide along the face normal, converting each cell to (E, F/E) once
// per line and sharing its two PLM traces between successive faces.
// Only the two normal ghost layers are touched, never edges or corners.
template<int axis, class V>
void sweep(const transport_block& b, int start, int line, int offset) {
    constexpr int face_stride = axis == 0 ? INX * INX : axis == 1 ? INX : 1;
    constexpr int face_spacing = axis == 2 ? INX + 1 : 1;
    const int first = axis == 0 ? line * INX + offset :
        line * INX * (INX + 1) + offset * face_spacing;
    constexpr int stride = axis == 0 ? RAD_NX * RAD_NX : axis == 1 ? RAD_NX : 1;
    constexpr int spacing = axis == 2 && V::size() > 1 ? RAD_NX : 1;
    V vg = 0.;
    if constexpr (axis != 2) {
        // At face center the normal grid velocity is constant on this line.
        vg = (axis == 0 ? -b.omega : b.omega) * b.x[1 - axis][line];
    }

    const auto outer = primitives<spacing, V>(b, start - 2 * stride);
    const auto inner = primitives<spacing, V>(b, start - stride);
    auto q = primitives<spacing, V>(b, start);
    moments<V> backward, left;
    for (int f = 0; f < NRF; ++f) {
        backward[f] = q[f] - inner[f];
        left[f] = inner[f] + half_slope(inner[f] - outer[f], backward[f]);
    }
    V el = inner[0];
    for (int n = 0; n <= INX; ++n) {
        const int i = start + n * stride;
        const auto next = primitives<spacing, V>(b, i + stride);
        moments<V> right, carry;
        for (int f = 0; f < NRF; ++f) {
            const V forward = next[f] - q[f];
            const V delta = half_slope(backward[f], forward);
            right[f] = q[f] - delta;
            carry[f] = q[f] + delta;
            backward[f] = forward;
        }
        // At extreme contrast subtraction can round the dimmer trace
        // to zero. Bound it by the smaller of the two cell averages.
        const V er = q[0], faint = min(el, er);
        left[0] = max(left[0], faint);
        right[0] = max(right[0], faint);
        conserve(left, b.c);
        conserve(right, b.c);
        const V viscosity = dissipation<spacing>(b, i - stride, i, el, er);
        hll<axis, face_spacing>(b, first + n * face_stride, left, right, el, er, viscosity, vg);
        el = er;
        q = next;
        left = carry;
    }
}

template<int axis, class V>
inline void row(const transport_block& b, int start, int line) {
    constexpr int lanes = V::size();
    constexpr int spacing = axis == 2 ? RAD_NX : 1;
    constexpr int vector_end = INX - INX % lanes;
    for (int i = 0; i < vector_end; i += lanes)
        sweep<axis, V>(b, start + i * spacing, line, i);
    for (int i = vector_end; i < INX; ++i)
        sweep<axis, device_simd_t>(b, start + i * spacing, line, i);
}

template<class V>
void transport(const transport_block& b) {
    for (int j = lo; j < hi; ++j) {
        row<0, V>(b, rindex(lo, j, lo), j - lo);
        row<1, V>(b, rindex(j, lo, lo), j - lo);
        row<2, V>(b, rindex(j, lo, lo), j - lo);
    }
}
} // namespace

void scalar_transport(const transport_block& b) {
    static_assert(device_simd_t::size() == 1);
    transport<device_simd_t>(b);
}

void simd_transport(const transport_block& b) {
    transport<host_simd_t>(b);
}
}} // namespace octotiger::radiation
#endif
