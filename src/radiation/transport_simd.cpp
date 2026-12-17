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
inline moments<V> load(const transport_block& b, int i) {
    moments<V> u;
    for (int f = 0; f < NRF; ++f) u[f] = load_lanes<spacing, V>(b.u[f] + i);
    return u;
}

template<class V>
inline moments<V> primitives(moments<V> q) {
    const V inv = V(1.) / q[0];
    for (int f = 1; f < NRF; ++f) q[f] *= inv;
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
inline V dissipation(const transport_block& b, int l, int r, const moments<V>& ul, const moments<V>& ur) {
    const V tau = b.tau ? min(load_lanes<spacing, V>(b.tau + l), load_lanes<spacing, V>(b.tau + r))
                        : V(b.uniform_tau);
    const auto thick = V(1.) < tau;
    if (!any_of(thick)) return V(1.);
    const V el = ul[0], er = ur[0], faint = min(el, er);
    const V cap = b.c * faint;
    V f2 = 0.;
    for (int f = 1; f < NRF; ++f) {
        const V flux = choose(er < el, ul[f], ur[f]);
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

template<int axis, bool waves = true, class V>
inline auto m1(const moments<V>& q, V vg, double c, V pressure_energy) {
    const V inv = V(1.) / (c * q[0]);
    V f2 = 0.;
    for (int f = 1; f < NRF; ++f) {
        const V x = q[f] * inv;
        f2 += x * x;
    }
    const V fn = q[axis + 1] * inv;
    const V s = sqrt(4. - 3. * min(f2, V(1.)));
    const V beta = 3. * fn / (2. + s);
    moments<V> flux;
    flux[0] = q[axis + 1] - vg * q[0];
    for (int f = 1; f < NRF; ++f) flux[f] = (c * beta - vg) * q[f];
    flux[axis + 1] += c * c * pressure_energy * ((s - 1.) / 3.);
    if constexpr (waves) {
        const V spread = sqrt(max((2. / 3.) * (s - 1.) * (s - fn * beta), V(0.)));
        const V speed = c / s;
        return physical_flux<V>{flux, speed * (fn - spread) - vg, speed * (fn + spread) - vg};
    } else {
        return flux;
    }
}

template<int axis, class V>
inline moments<V> hll(const moments<V>& left, const moments<V>& right,
    V el, V er, V viscosity, V vg, double c) {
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
    moments<V> h;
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
        h[f] = flux;
    }
    return h;
}

// For S = dx/(3 dt), the six packets S U +/- (G - 2 H) sum to
// 6 S times the forward Euler update. G is the cell-centered physical
// flux. Keep the shared HLL flux H wherever both packets are realizable.
template<class V>
inline void split_face(moments<V>& h, const moments<V>& ul, const moments<V>& ur,
    const moments<V>& gl, const moments<V>& gr, double speed, double c) {
    moments<V> a, b;
    V a2 = 0., b2 = 0.;
    for (int f = 0; f < NRF; ++f) {
        a[f] = speed * ul[f] + gl[f];
        b[f] = speed * ur[f] - gr[f];
        if (f > 0) {
            const V x = a[f] - 2. * h[f], y = b[f] + 2. * h[f];
            a2 += x * x;
            b2 += y * y;
        }
    }
    const V ea = c * (a[0] - 2. * h[0]), eb = c * (b[0] + 2. * h[0]);
    const auto unsafe = (ea < V(0.)) || (eb < V(0.)) || (ea * ea < a2) || (eb * eb < b2);
    if (!any_of(unsafe)) return;

    // Split a+b in proportion to the two remaining energies. Solve
    // for H using the smaller fraction to avoid subtracting two large
    // nearly equal terms next to a faint cell. A zero sum gives H=0.
    const V l = max(a[0], V(0.)), r = max(b[0], V(0.));
    const V z = min(l, max(-r, 2. * h[0]));
    const V x = l - z, y = r + z, total = l + r;
    const auto nonzero = V(0.) < total;
    const V fraction = min(x, y) / choose(nonzero, total, V(1.));
    const auto right = y < x;
    h[0] = choose(unsafe, choose(nonzero, 0.5 * z, V(0.)), h[0]);
    for (int f = 1; f < NRF; ++f) {
        const V part = fraction * (a[f] + b[f]);
        const V twice = choose(right, part - b[f], a[f] - part);
        h[f] = choose(unsafe, choose(nonzero, 0.5 * twice, V(0.)), h[f]);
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

    const auto outer = primitives(load<spacing, V>(b, start - 2 * stride));
    auto ul = load<spacing, V>(b, start - stride);
    auto ur = load<spacing, V>(b, start);
    const auto inner = primitives(ul);
    auto q = primitives(ur);
    moments<V> backward, left;
    for (int f = 0; f < NRF; ++f) {
        backward[f] = q[f] - inner[f];
        left[f] = inner[f] + half_slope(inner[f] - outer[f], backward[f]);
    }
    const double speed = b.packet_speed;
    moments<V> gl;
    if (speed > 0.) gl = m1<axis, false>(ul, vg, b.c, ul[0]);
    for (int n = 0; n <= INX; ++n) {
        const int i = start + n * stride;
        const auto after = load<spacing, V>(b, i + stride);
        const auto next = primitives(after);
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
        const V faint = min(ul[0], ur[0]);
        left[0] = max(left[0], faint);
        right[0] = max(right[0], faint);
        conserve(left, b.c);
        conserve(right, b.c);
        const V viscosity = dissipation<spacing>(b, i - stride, i, ul, ur);
        auto h = hll<axis>(left, right, ul[0], ur[0], viscosity, vg, b.c);
        if (speed > 0.) {
            // The next face uses this same cell flux, including grid motion.
            const auto gr = m1<axis, false>(ur, vg, b.c, ur[0]);
            split_face(h, ul, ur, gl, gr, speed, b.c);
            gl = gr;
        }
        for (int f = 0; f < NRF; ++f)
            store_lanes<face_spacing>(b.flux[axis][f] + first + n * face_stride, h[f]);
        ul = ur;
        ur = after;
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
