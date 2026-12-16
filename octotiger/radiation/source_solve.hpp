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
// The six outputs replace the first six inputs. The raw heat is retained
// on the host for the mean gas state in the PD-ARS predictor.
enum field { energy, fx, fy, fz, vx, vy, vz, heat, kp, kr, density, rhoc2, temp, inputs };
enum output { new_energy, new_fx, new_fy, new_fz, new_heat, scale, outputs };

struct constants {
    double planck, emission;
    bool marshak;
};

// Vector overloads of these functions come from the project's SIMD library.
M1_LOCAL bool any_of(bool value) { return value; }
M1_LOCAL double choose(bool mask, double yes, double no) { return mask ? yes : no; }

template <typename T>
struct trial {
    T F[3], internal, limiter;
};

// Match the scalar residual's operation order, including the conversion
// back to physical units inside B_p and the flux-limiter recoil.
template <typename T>
M1_LOCAL T residual(const T* a, constants pc, T E, trial<T>& y) {
    using std::sqrt;
    const T de = E - a[energy];
    const T drag = (4. / 3.) * a[kr] * E;
    const T inv = 1. / (1. + a[kr] + drag);
    T flux2(0.);
    for (int d = 0; d < 3; ++d) {
        y.F[d] = (a[fx+d] + drag * (a[vx+d] + a[fx+d])) * inv;
        flux2 += y.F[d] * y.F[d];
    }
    T recoil(0.);
    y.limiter = T(1.);
    const auto limited = E * E < flux2;
    if (any_of(limited)) {
        constexpr double margin = 1. - 8. * DBL_EPSILON;
        // Avoid dividing by zero in lanes whose flux needs no limiting.
        y.limiter = choose(limited, margin * E / sqrt(choose(limited, flux2, T(1.))), T(1.));
        for (int d = 0; d < 3; ++d) {
            const T before = a[vx+d] + (a[fx+d] - y.F[d]);
            const T kick = (1. - y.limiter) * y.F[d];
            recoil += kick * (before + 0.5 * kick);
            y.F[d] *= y.limiter;
        }
    }
    T work(0.), udotF(0.);
    for (int d = 0; d < 3; ++d) {
        const T du = a[fx+d] - y.F[d];
        work += du * (a[vx+d] + 0.5 * du);
        udotF += y.F[d] * (a[vx+d] + du);
    }
    y.internal = a[heat] - (de + work);
    const T e = choose(y.internal < T(0.), T(0.), y.internal) * a[rhoc2];
    T B;
    if (pc.marshak) {
        B = pc.emission * e;
    } else {
        const T t = a[temp] * (e / a[density]);
        B = pc.emission * t * t * t * t;
    }
    const T b = pc.planck * B / a[rhoc2];
    return (de + recoil) + (a[kp] * (E - b) + (a[kr] - 2. * a[kp]) * udotF);
}

// Each independent cell accepts its own first converged bisection iterate.
// A negative marker asks the host to use the full scalar bracket search
// for this cell only, including nonmonotone recoil and diagnostic handling.
template <typename T>
M1_LOCAL T solve(const T* a, constants pc, trial<T>& y) {
    using std::abs;
    const T E = a[energy], e = a[heat], zero(0.);
    const T initial = residual(a, pc, E, y);
    auto live = 1.e-9 * choose(E < e, E, e) < abs(initial);
    auto failed = !(abs(initial) < T(HUGE_VAL));
    if (!any_of(live)) return choose(failed, T(-1.), E);

    const auto absorb = zero < initial;
    const T gas = e + 0.5 * (a[vx]*a[vx] + a[vy]*a[vy] + a[vz]*a[vz]);
    const T end = choose(live, choose(absorb, zero, E + gas), E);
    const T other = residual(a, pc, end, y);
    T lo = choose(absorb, end, E), hi = choose(absorb, E, end);
    T flo = choose(absorb, other, initial), fhi = choose(absorb, initial, other);
    failed = failed || (live && (!(abs(other) < T(HUGE_VAL)) || zero < flo || fhi < zero));
    T root = choose(failed, E, end);
    live = live && !failed && !(other == zero);
    for (int n = 0; n < 96 && any_of(live); ++n) {
        // Park finished lanes at their accepted state while neighbors iterate.
        const T mid = choose(live, lo + 0.5 * (hi - lo), root);
        const auto stuck = (mid == lo) || (mid == hi);
        const T f = residual(a, pc, mid, y);
        const T best = choose(-flo < fhi, lo, hi);
        root = choose(live, choose(stuck, best, mid), root);
        failed = failed || (live && !(abs(f) < T(HUGE_VAL)));
        live = live && !stuck && (1.e-9 * choose(mid < e, mid, e) < abs(f));
        const auto below = f < zero;
        lo = choose(below, mid, lo);
        flo = choose(below, f, flo);
        hi = choose(below, hi, mid);
        fhi = choose(below, fhi, f);
    }
    failed = failed || live;
    root = choose(failed, E, root);
    residual(a, pc, root, y);
    return choose(failed, T(-1.), root);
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
