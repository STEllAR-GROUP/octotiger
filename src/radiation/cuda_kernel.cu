// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/radiation/cuda_buffer.hpp"
#include "octotiger/radiation/transport.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>

namespace octotiger::radiation {
namespace {
constexpr int n = RADIATION_INX;
constexpr int halo = 2;
constexpr int pitch = n + 2 * halo;
constexpr int plane = n * n;
constexpr int interior = n * plane;
constexpr int depths = interior + 6 * plane;
constexpr int cells = interior + halo * 6 * plane;
constexpr int faces = (n + 1) * plane;
constexpr int outputs = 3 * 4 * faces;

// Host indices relative to the interior. PLM only reads face neighbors.
constexpr int cell(int i, int j, int k) {
    return ((i + halo) * pitch + j + halo) * pitch + k + halo;
}

// Common indices for moments and depths: the interior, then six planes
// per ghost layer, nearest first. No edges or corners cross the PCIe bus.
template<int layers>
void pack(const double* src, double* dst) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const int p = i * n + j;
            std::copy_n(src + cell(i, j, 0), n, dst + p * n);
            for (int d = 0; d < layers; ++d) {
                double* h = dst + interior + d * 6 * plane + p;
                h[0 * plane] = src[cell(-1 - d, i, j)];
                h[1 * plane] = src[cell(n + d, i, j)];
                h[2 * plane] = src[cell(i, -1 - d, j)];
                h[3 * plane] = src[cell(i, n + d, j)];
                h[4 * plane] = src[cell(i, j, -1 - d)];
                h[5 * plane] = src[cell(i, j, n + d)];
            }
        }
    }
}

// Compact face arrays follow the host's z-fastest order, with just the
// normal dimension one cell wider than the interior.
struct face {
    int i, j, k;
    __device__ face(int dim, int index) {
        const int ij = dim == 2 ? index / (n + 1) : index / n;
        i = dim == 1 ? ij / (n + 1) : ij / n;
        j = ij - i * (n + (dim == 1));
        k = index - ij * (n + (dim == 2));
    }
};

struct moments {
    double e, x, y, z;
};

__device__ moments load(const double* u, int i) {
    return {u[i], u[cells + i], u[2 * cells + i], u[3 * cells + i]};
}

// Use the original moments here, before conversion to F/E.
__device__ double viscosity(moments l, moments r, double tau, double c) {
    if (tau <= 1.) return 1.;
    const moments bright = l.e > r.e ? l : r;
    const double faint = fmin(l.e, r.e);
    const double cap = c * faint;
    if (bright.e - faint > 18. * faint ||
        bright.x * bright.x + bright.y * bright.y + bright.z * bright.z > cap * cap) return 1.;
    const double inv = 1. / tau;
    return inv * inv;
}

__device__ moments primitives(moments u) {
    const double inv = 1. / u.e;
    return {u.e, u.x * inv, u.y * inv, u.z * inv};
}

// Half the van Leer slope. Sign comparisons avoid underflow in the test.
__device__ double slope(double a, double b) {
    return (a > 0. && b > 0.) || (a < 0. && b < 0.) ? a * b / (a + b) : 0.;
}

__device__ void reconstruct(double before, double& l, double& r, double after) {
    const double jump = r - l;
    l += slope(l - before, jump);
    r -= slope(jump, after - r);
}

__device__ moments conserve(moments q, double floor, double c) {
    // The trace can round to zero when one cell is much brighter.
    const double e = fmax(q.e, floor);
    double x = q.x, y = q.y, z = q.z;
    const double norm = x * x + (y * y + z * z);
    if (norm > c * c) {
        const double scale = (1. - 2. * DBL_EPSILON) * c / sqrt(norm);
        x *= scale;
        y *= scale;
        z *= scale;
    }
    return {e, x * e, y * e, z * e};
}

struct wave {
    moments flux;
    double minus, plus;
};

__device__ wave physical_flux(moments u, int dim, double c, double vg, double pressure_energy) {
    const double inv = 1. / (c * u.e);
    const double x = u.x * inv, y = u.y * inv, z = u.z * inv;
    const double f2 = x * x + y * y + z * z;
    const double normal = dim == 0 ? u.x : dim == 1 ? u.y : u.z;
    const double fn = normal * inv;
    const double s = sqrt(4. - 3. * fmin(f2, 1.));
    const double beta = 3. * fn / (2. + s);
    const double spread = sqrt(fmax((2. / 3.) * (s - 1.) * (s - fn * beta), 0.));
    const double speed = c / s;
    const double v = c * beta - vg;
    const double pressure = c * c * pressure_energy * ((s - 1.) / 3.);
    moments f{normal - vg * u.e, v * u.x, v * u.y, v * u.z};
    if (dim == 0) f.x += pressure;
    if (dim == 1) f.y += pressure;
    if (dim == 2) f.z += pressure;
    return {f, speed * (fn - spread) - vg, speed * (fn + spread) - vg};
}

__device__ moments hll(moments l, moments r, int dim, double c, double vg,
        double viscosity, double el, double er) {
    const double center = 0.5 * (el + er), thick = 1. - viscosity;
    const auto a = physical_flux(l, dim, c, vg, l.e + thick * (center - l.e));
    const auto b = physical_flux(r, dim, c, vg, r.e + thick * (center - r.e));
    const double ap = fmax(fmax(a.plus, b.plus), 0.);
    const double am = fmin(fmin(a.minus, b.minus), 0.);
    // Divide each component as in scalar HLL. Reusing a reciprocal here
    // changes rounding and measurably perturbs the long DWD evolution.
    const auto solve = [=](double fl, double fr, double jump) {
        return ap == am ? (fl + fr) / 2. : (ap * fl - am * fr + ap * am * jump) / (ap - am);
    };
    double energy = solve(a.flux.e, b.flux.e, (r.e - l.e) * viscosity);
    if (viscosity < 1. && am < 0. && ap > 0.) {
        const double budget = 0.5 * fmax(ap, -am);
        const double lo = -budget * er, hi = budget * el;
        if (energy < lo || energy > hi) {
            const double base = solve(a.flux.e, b.flux.e, r.e - l.e);
            energy = fmin(fmax(energy, fmin(lo, base)), fmax(hi, base));
        }
    }
    return {energy, solve(a.flux.x, b.flux.x, r.x - l.x),
        solve(a.flux.y, b.flux.y, r.y - l.y), solve(a.flux.z, b.flux.z, r.z - l.z)};
}

struct geometry {
    double vx[n], vy[n];
    double c, uniform_tau;
};

// One thread owns one face center. Keep the entire four-cell PLM stencil
// in registers, including the original moments needed by the AP correction.
__global__ void integrate(const double* __restrict__ u, const double* __restrict__ tau,
        double* __restrict__ out, geometry g) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= faces) return;
    const int dim = blockIdx.y;
    const face a(dim, index);
    const int normal = dim == 0 ? a.i : dim == 1 ? a.j : a.k;
    const int step = dim == 0 ? plane : dim == 1 ? n : 1;
    const int row = (dim == 0 ? a.j : a.i) * n + (dim == 2 ? a.j : a.k);
    const int low = interior + 2 * dim * plane + row, high = low + plane;
    const int i = (a.i * n + a.j) * n + a.k;
    const int lm = normal >= 2 ? i - 2 * step : low + (normal == 0) * 6 * plane;
    const int l = normal > 0 ? i - step : low;
    const int r = normal < n ? i : high;
    const int rp = normal < n - 1 ? i + step : high + (normal == n) * 6 * plane;
    const moments ul = load(u, l), ur = load(u, r);
    const double t = tau ? fmin(tau[l], tau[r]) : g.uniform_tau;
    const double weight = viscosity(ul, ur, t, g.c);
    const moments before = primitives(load(u, lm)), after = primitives(load(u, rp));
    moments left = primitives(ul), right = primitives(ur);
    reconstruct(before.e, left.e, right.e, after.e);
    reconstruct(before.x, left.x, right.x, after.x);
    reconstruct(before.y, left.y, right.y, after.y);
    reconstruct(before.z, left.z, right.z, after.z);
    const double floor = fmin(ul.e, ur.e);
    const double vg = dim == 0 ? g.vx[a.j] : dim == 1 ? g.vy[a.i] : 0.;
    const auto f = hll(conserve(left, floor, g.c), conserve(right, floor, g.c),
        dim, g.c, vg, weight, ul.e, ur.e);
    out += dim * 4 * faces;
    out[index] = f.e;
    out[faces + index] = f.x;
    out[2 * faces + index] = f.y;
    out[3 * faces + index] = f.z;
}
} // namespace

void cuda_transport(const transport_block& b) {
    const int inputs = 4 * cells + (b.tau ? depths : 0);
    auto& buffer = cuda_workspace(inputs + outputs, std::max(inputs, outputs));
    double* host = buffer.host();
    for (int f = 0; f < 4; ++f) pack<halo>(b.u[f], host + f * cells);
    if (b.tau) pack<1>(b.tau, host + 4 * cells);
    buffer.upload(inputs);
    geometry g;
    for (int i = 0; i < n; ++i) {
        g.vx[i] = -b.omega * b.x[1][i];
        g.vy[i] = b.omega * b.x[0][i];
    }
    g.c = b.c;
    g.uniform_tau = b.uniform_tau;
    double* u = buffer.device();
    constexpr int threads = 64;
    integrate<<<dim3((faces + threads - 1) / threads, 3), threads, 0, buffer.stream()>>>(
        u, b.tau ? u + 4 * cells : nullptr, u + inputs, g);
    cuda_check(cudaGetLastError(), "face integration");
    buffer.download(outputs, inputs);
    for (int d = 0; d < 3; ++d) {
        for (int f = 0; f < 4; ++f) {
            const double* src = host + (d * 4 + f) * faces;
            const int row = n + (d == 2);
            for (int i = 0; i < n + (d == 0); ++i)
                for (int j = 0; j < n + (d == 1); ++j) {
                    std::copy_n(src, row, b.flux[d][f] + cell(i, j, 0));
                    src += row;
                }
        }
    }
}

} // namespace octotiger::radiation
