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

// Structure of arrays, one vector on the host or one block on the GPU.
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

// Mixed-frame four-force, He, Wibking & Krumholz (2024), eqs. 3-4.
// E and F are in units of rho*c^2 and rho*c^3. For Levermore M1,
// P = p I + FF/W, W = E+p. Factoring the boost in terms of F-W(v/c)
// preserves uniform moving LTE even for very different opacity means.
template <int max_iterations = 16, typename T>
M1_LOCAL T residual(const T* a, constants pc, T E, trial<T>& y) {
    using std::abs;
    using std::sqrt;
    const T de = E - a[energy];
    const T zero(0.), one(1.);
    T drag = a[kf], advect = (4. / 3.) * drag * E;
    T work(0.), udotF(0.), gamma(1.), shift(0.);
    auto active = zero == zero;
    y.converged = active;
    // With beta = v/c the implicit momentum equation reads
    // (1 + drag) F = F_in + advect beta. Eliminate beta using
    // beta + F = beta_in + F_in and iterate the two coefficients.
    // Freeze completed SIMD lanes.
    for (int n = 0; ; ++n) {
        const T inv = one / (one + drag + advect);
        T flux2(0.);
        for (int d = 0; d < 3; ++d) {
            y.F[d] = (a[fx+d] + advect * (a[vx+d] + a[fx+d])) * inv;
            flux2 += y.F[d] * y.F[d];
        }
        T beta2(0.);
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
        const T W = (2. * E + sqrt(4. * E * E - 3. * choose(outside, E * E, flux2))) / 3.;
        const T t = one - udotF / choose(zero < W, W, one);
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
    if (pc.marshak)
        return de + (a[kp] * (E - b) + (a[kf] - 2. * a[kp]) * udotF);
    // E_com = E - v.F - shift. Only the flux mean includes scattering.
    return de + gamma * (a[kp] * ((E - b) - udotF - shift) + a[kf] * shift);
}

// The stiff residual is nearly linear in radiation energy when the
// material heat reservoir is large. Interpolate from the nearer endpoint
// to retain small roots. Fall back to bisection for nonlinear cells.
template <typename T>
M1_LOCAL T trial_energy(T lo, T hi, T flo, T fhi, int iteration, bool interpolate) {
    const T width = hi - lo;
    const T mid = lo + 0.5 * width;
    // Preserve the stationary Marshak benchmark's bisection sequence.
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

// Each independent cell accepts its own first converged iterate.
// A negative marker asks the host to use the full scalar bracket search
// for this cell only, including bracket expansion and diagnostic handling.
template <typename T>
M1_LOCAL T solve(const T* a, constants pc, trial<T>& y) {
    using std::abs;
    const T E = a[energy], e = a[heat], zero(0.);
    const T initial = residual(a, pc, E, y);
    // A trial with unconverged momentum cannot determine the sign of
    // the energy residual. Retry its entire bracket in the scalar solve.
    auto failed = !y.converged || !(abs(initial) < T(HUGE_VAL));
    auto live = !failed && (1.e-9 * choose(E < e, E, e) < abs(initial));
    if (!any_of(live)) return choose(failed || !causal(E, y), T(-1.), E);

    const auto absorb = zero < initial;
    const T gas = e + 0.5 * (a[vx]*a[vx] + a[vy]*a[vy] + a[vz]*a[vz]);
    const T end = choose(live, bracket_end(E, gas, initial, !pc.marshak), E);
    const T other = residual(a, pc, end, y);
    T lo = choose(absorb, end, E), hi = choose(absorb, E, end);
    T flo = choose(absorb, other, initial), fhi = choose(absorb, initial, other);
    failed = failed || (live && (!y.converged || !(abs(other) < T(HUGE_VAL)) || zero < flo || fhi < zero));
    T root = choose(failed, E, end);
    live = live && !failed && !(other == zero);
    for (int n = 0; n < 96 && any_of(live); ++n) {
        // Park finished lanes at their accepted state while neighbors iterate.
        const T mid = choose(live, trial_energy(lo, hi, flo, fhi, n, !pc.marshak), root);
        const auto stuck = (mid == lo) || (mid == hi);
        const T f = residual(a, pc, mid, y);
        const T best = choose(-flo < fhi, lo, hi);
        root = choose(live, choose(stuck, best, mid), root);
        failed = failed || (live && (!y.converged || !(abs(f) < T(HUGE_VAL))));
        live = live && !failed && !stuck && (1.e-9 * choose(mid < e, mid, e) < abs(f));
        const auto below = f < zero;
        lo = choose(below, mid, lo);
        flo = choose(below, f, flo);
        hi = choose(below, hi, mid);
        fhi = choose(below, fhi, f);
    }
    failed = failed || live;
    root = choose(failed, E, root);
    residual(a, pc, root, y);
    return choose(failed || !y.converged || !causal(root, y), T(-1.), root);
}

#if defined(OCTOTIGER_HAVE_RADIATION_CUDA) || defined(__CUDACC__)
struct cuda_packet {
    double* host;
    cuda_buffer* workspace;
};
cuda_packet prepare_cuda();
void solve_cuda(cuda_packet, constants);
#endif

} // namespace octotiger::radiation::source
#undef M1_LOCAL
