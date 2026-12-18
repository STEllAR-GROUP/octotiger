// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#pragma once

#include <cfloat>
#include <cmath>

#ifdef OCTOTIGER_M1_SOURCE_DEVICE
#define M1_LOCAL __device__ __forceinline__
#else
#define M1_LOCAL inline
#endif

namespace octotiger::radiation { class cuda_buffer; }
namespace octotiger::radiation::source {

// Structure of arrays, one vector on the host or one batch on the GPU.
// The five outputs replace the first five inputs. The raw heat is retained
// on the host for the mean gas state in the PD-ARS predictor.
enum field { energy, fx, fy, fz, vx, vy, vz, heat, kp, kf, density, rhoc2, temp, inputs };
enum output { new_energy, new_fx, new_fy, new_fz, new_heat, outputs };

struct constants {
    double planck, emission;
    bool marshak;
};

// Vector overloads of these functions come from the project's SIMD library.
M1_LOCAL bool any_of(bool value) { return value; }
M1_LOCAL double choose(bool mask, double yes, double no) { return mask ? yes : no; }

template <typename T>
struct trial {
    T F[3], internal;
    decltype(T(0.) < T(1.)) converged;
};

// Allow roundoff at the streaming boundary. This check runs only on
// candidate solutions, never on intermediate points of the bracket.
template <typename T>
M1_LOCAL auto causal(T E, const trial<T>& y) {
    return y.F[0]*y.F[0] + y.F[1]*y.F[1] + y.F[2]*y.F[2] < (1. + 2.e-12)*E*E;
}

// Differentiate the converged momentum equation with respect to E in
// units of rho*c^2. q is the normalized flux and beta' = -q'. Only the
// two projections u = beta.q' and x = (q/W).q' are needed. They determine
// W', (beta.q)', gamma' and heat' without a per-cell 4x4 matrix.
template <typename T>
M1_LOCAL T energy_jacobian(T kp_in, T kf_in, T de, T E, T q2, T v2, T g,
    T gamma, T W, T s, T t, T b, T internal, T exchange) {
    using std::abs;
    const T zero(0.), one(1.);
    // The streaming extension used for off-cone bracket probes is not
    // smooth. Use bisection there and near singular momentum Jacobians.
    const auto smooth = (zero < W) && !(E*E < q2);
    const T inv_w = one / choose(smooth, W, one);
    const T r = g * inv_w, f2 = (q2 * inv_w) * inv_w;
    const T lambda = W / choose(smooth, s, one);
    const T K = kf_in * gamma * t;
    const T inv = one / (one + K + (K * W + de));
    // q' = beta (d0 - d1 x) + (beta - q/W) (m0 + m1 x - m2 u).
    const T z = kf_in * inv, j = z * gamma;
    const T d1 = lambda * K * inv, d0 = inv + 2. * d1;
    const T m0 = 2. * lambda * r * j, m1 = (W - lambda * r) * j;
    const T m2 = j + W * z * t;
    const T p = v2 - r, q = r - f2;
    const T a11 = one + p * m2, a12 = v2 * d1 - p * m1;
    const T a21 = q * m2, a22 = one + r * d1 - q * m1;
    const T rhs1 = v2 * d0 + p * m0, rhs2 = r * d0 + q * m0;
    const T det = a11 * a22 - a12 * a21;
    const auto valid = smooth && (32. * DBL_EPSILON *
        (one + abs(a11*a22) + abs(a12*a21)) < abs(det));
    const T idet = one / choose(valid, det, one);
    const T u = (rhs1 * a22 - rhs2 * a12) * idet;
    const T x = (rhs2 * a11 - rhs1 * a21) * idet;
    const T dw = lambda * (2. - x), dg = u - W * x;
    const T dshift = (one + v2) * ((r * dw - dg) * (r - v2)
        + t * (dg - v2 * dw + 2. * W * u)) - 2. * u * t * (g - W * v2);
    // Internal energy changes by u-1. Both opacity means are frozen.
    const T db = 4. * b * (u - one) / choose(zero < internal, internal, one);
    const T dr = one - u * exchange
        + gamma * (kp_in * (one - db - dg - dshift) + kf_in * dshift);
    return choose(valid, dr, zero);
}

// Mixed-frame four-force, He, Wibking & Krumholz (2024), eqs. 3-4.
// E and F are in units of rho*c^2 and rho*c^3. For Levermore M1,
// P = p I + FF/W, W = E+p. Factoring the boost in terms of F-W(v/c)
// preserves uniform moving LTE even for very different opacity means.
template <int max_iterations = 16, bool skip_converged = false, typename T>
M1_LOCAL T residual(const T* a, constants pc, T E, trial<T>& y, T* jacobian = nullptr) {
    using std::abs;
    using std::sqrt;
    const T de = E - a[energy];
    const T zero(0.), one(1.);
    T drag = a[kf], advect = (4. / 3.) * drag * E;
    T work(0.), udotF(0.), gamma(1.), shift(0.);
    T flux2, beta2, W, s, t;
    auto active = zero == zero;
    y.converged = active;
    // With beta = v/c the implicit momentum equation reads
    // (1 + drag) F = F_in + advect beta. Eliminate beta using
    // beta + F = beta_in + F_in and iterate the two coefficients.
    // Freeze completed SIMD lanes.
    for (int n = 0; ; ++n) {
        const T inv = one / (one + drag + advect);
        flux2 = zero;
        for (int d = 0; d < 3; ++d) {
            y.F[d] = (a[fx+d] + advect * (a[vx+d] + a[fx+d])) * inv;
            flux2 += y.F[d] * y.F[d];
        }
        beta2 = zero;
        work = udotF = zero;
        for (int d = 0; d < 3; ++d) {
            const T du = a[fx+d] - y.F[d];
            const T v = a[vx+d] + du;
            work += du * (a[vx+d] + 0.5 * du);
            udotF += y.F[d] * v;
            beta2 += v * v;
        }
        // The Marshak benchmark prescribes stationary material.
        if (pc.marshak) break;
        // Bracket trials can put E below |F|. Extend just the angular
        // closure to the streaming boundary. Never change y.F or the gas
        // impulse to evaluate a trial. Check the accepted moments separately.
        const auto outside = E * E < flux2;
        if (any_of(outside))
            udotF *= choose(outside, E / sqrt(choose(outside, flux2, one)), one);
        s = sqrt(4. * E * E - 3. * choose(outside, E * E, flux2));
        W = (2. * E + s) / 3.;
        t = one - udotF / choose(zero < W, W, one);
        // Expand the Lorentz factors through second order. Factoring
        // before expanding avoids subtracting two large scattering rates.
        gamma = one + 0.5 * beta2;
        shift = (one + beta2) * t * (udotF - W * beta2);
        const T next_drag = a[kf] * gamma * t;
        const T next_advect = next_drag * W + de;
        const T scale_E = choose(zero < E, E, a[energy]);
        const T correction = abs(next_drag - drag) * E + abs(next_advect - advect) * sqrt(beta2);
        active = active && (1.e-12 * (one + next_drag) * scale_E < correction);
        if (!any_of(active) || n + 1 == max_iterations) {
            y.converged = !active;
            break;
        }
        drag = choose(active, next_drag, drag);
        advect = choose(active, next_advect, advect);
    }
    y.internal = a[heat] - (de + work);
    const T e = choose(y.internal < zero, zero, y.internal) * a[rhoc2];
    T B;
    if (pc.marshak) {
        B = pc.emission * e;
    } else {
        const T t = a[temp] * (e / a[density]);
        B = pc.emission * t * t * t * t;
    }
    const T b = pc.planck * B / a[rhoc2];
    if (pc.marshak) {
        if (jacobian) {
            const T c = ((4. / 3.) * drag) / (one + drag + advect);
            const T db = choose(zero < y.internal, T(pc.planck * pc.emission) * (c * beta2 - one), zero);
            *jacobian = one + a[kp] * (one - db)
                + (a[kf] - 2. * a[kp]) * c * (beta2 - udotF);
        }
        return de + (a[kp] * (E - b) + (a[kf] - 2. * a[kp]) * udotF);
    }
    // E_com = E - v.F - shift. Only the flux mean includes scattering.
    const T exchange = a[kp] * ((E - b) - udotF - shift) + a[kf] * shift;
    const T f = de + gamma * exchange;
    if (jacobian && (!skip_converged || any_of(1.e-9 * choose(E < a[heat], E, a[heat]) < abs(f))))
        *jacobian = energy_jacobian(a[kp], a[kf], de, E, flux2, beta2, udotF,
            gamma, W, s, t, b, y.internal, exchange);
    return f;
}

// The stiff residual is nearly linear in radiation energy when the
// material heat reservoir is large. Interpolate from the nearer endpoint
// to retain small roots. Fall back to bisection for nonlinear cells.
template <typename T>
M1_LOCAL T trial_energy(T lo, T hi, T flo, T fhi, int iteration, bool interpolate) {
    const T width = hi - lo;
    const T mid = lo + 0.5 * width;
    // Endpoint interpolation is reserved for the static sphere problem.
    if (!interpolate || iteration >= 8) return mid;
    const auto lower = -flo < fhi;
    const T near_E = choose(lower, lo, hi);
    const T denom = fhi - flo;
    const T delta = width * (choose(lower, -flo, fhi) / choose(T(0.) < denom, denom, T(1.)));
    // A root between floating-point neighbors may never pass the
    // residual test. Tighten the bracket by one or two ulps in that case.
    const T step = choose(delta < DBL_EPSILON * near_E, DBL_EPSILON * near_E, delta);
    const T next = near_E + choose(lower, step, -step);
    return choose((lo < next) && (next < hi), next, mid);
}

// In thin cells E can greatly exceed rho c^2. Start close to the
// incident state so a remote trial does not imply relativistic gas motion.
// The stationary Marshak benchmark uses its original full interval.
template <typename T>
M1_LOCAL T bracket_end(T E, T gas, T initial, bool local) {
    using std::abs;
    const T zero(0.);
    const auto absorb = zero < initial;
    const T top = E + gas;
    if (!local) return choose(absorb, zero, top);
    const T delta = 2. * abs(initial);
    const T floor = 4. * DBL_EPSILON * E;
    const T distance = choose(delta < floor, floor, delta);
    return choose(absorb, choose(distance < E, E - distance, zero),
        choose(distance < gas, E + distance, top));
}

// Start Newton at the incident energy. Keep signed bounds as they become
// available. A failed step permanently switches just that lane to bisection.
// Defer evaluating the far endpoint until a fallback actually needs it.
template <int momentum_iterations = 16, int newton_steps = 8, typename T>
M1_LOCAL T solve(const T* a, constants pc, trial<T>& y) {
    using std::abs;
    const T E = a[energy], e = a[heat], zero(0.), one(1.);
    const T gas = e + 0.5 * (a[vx]*a[vx] + a[vy]*a[vy] + a[vz]*a[vz]);
    T root = E, lo = zero, hi = E + gas, flo = zero, fhi = zero;
    auto live = zero == zero;
    auto use_newton = live;
    auto failed = !live;
    for (int n = 0; n < 96; ++n) {
        T slope(0.);
        const bool linearize = n < newton_steps && any_of(use_newton);
        const T f = residual<momentum_iterations, true>(a, pc, root, y, linearize ? &slope : nullptr);
        failed = failed || (live && (!y.converged || !(abs(f) < T(HUGE_VAL))));
        live = live && !failed && (1.e-9 * choose(root < e, root, e) < abs(f));
        if (!any_of(live)) break;

        const auto below = f < zero;
        if (n == 0) {
            const T end = bracket_end(E, gas, f, !pc.marshak);
            lo = choose(below, E, end);
            hi = choose(below, end, E);
        }
        lo = choose(live && below, root, lo);
        flo = choose(live && below, f, flo);
        hi = choose(live && !below, root, hi);
        fhi = choose(live && !below, f, fhi);
        const auto bracketed = (flo < zero) && (zero < fhi);
        // A collapsed interval without a sign change needs the wider host search.
        failed = failed || (live && !(lo < hi));
        const T mid = lo + 0.5 * (hi - lo);
        const auto stuck = bracketed && ((mid == lo) || (mid == hi));
        T next = choose(bracketed, mid, choose(below, hi, lo));
        if (linearize) {
            const auto good = (zero < slope) && (slope < T(HUGE_VAL));
            const T dx = f / choose(good, slope, one);
            // Probe the adjacent representable value when Newton rounds
            // back to its starting point in an extremely stiff cell.
            const T ulp = DBL_EPSILON * root;
            const T step = choose(abs(dx) < ulp, choose(below, -ulp, ulp), dx);
            // In nearly complete absorption E - f/f' can round to zero
            // even though the root is positive. Limit this cancellation
            // to half the significand and relinearize at the smaller E.
            const T floor = std::sqrt(DBL_EPSILON) * root;
            const T candidate = choose((lo == zero) && (root - step < floor)
                && (step < root + 8. * ulp), floor, root - step);
            use_newton = use_newton && live && good && (lo < candidate) && (candidate < hi);
            next = choose(use_newton, candidate, next);
        }
        next = choose(stuck, choose(-flo < fhi, lo, hi), next);
        if (!any_of(live && !failed && (!stuck || !(next == root)))) break;
        root = choose(live && !failed, next, root);
        live = live && !failed && !stuck;
        // Recompute at the better endpoint when bisection runs out of
        // representable values. Park accepted SIMD lanes at their root.
        if (n == 95) failed = failed || live || stuck;
    }
    return choose(failed || !y.converged || !causal(root, y), T(-1.), root);
}

#if defined(OCTOTIGER_HAVE_RADIATION_CUDA) || defined(__CUDACC__)
constexpr int cuda_source_limit = 8;
struct cuda_packet {
    double* host;
    cuda_buffer* workspace;
    int stride; // Interior cells across all blocks, in doubles between fields.
};
cuda_packet prepare_cuda(int count = 1, int driver = -1);
void solve_cuda(cuda_packet, constants);
#endif

} // namespace octotiger::radiation::source
#undef M1_LOCAL
