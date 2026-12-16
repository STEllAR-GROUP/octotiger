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
constexpr int pitch = n + 6;
constexpr int cells = pitch * pitch * pitch;
constexpr int plane = n * n;
constexpr int interior = n * plane;
constexpr int depths = interior + 6 * plane;
constexpr int faces = (n + 1) * plane;
constexpr int outputs = 3 * 4 * faces;

// Interior-relative indices, with three ghost layers on each side.
__host__ __device__ constexpr int cell(int i, int j, int k) {
    return ((i + 3) * pitch + j + 3) * pitch + k + 3;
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

__device__ int stride(int dim) {
    return dim == 0 ? pitch * pitch : dim == 1 ? pitch : 1;
}

// Depths are transmitted as the interior followed by six face planes.
// No other ghost depths are defined.
__device__ int depth_index(int i, int j, int k) {
    if (static_cast<unsigned>(i) >= n) return interior + (i == n) * plane + j * n + k;
    if (static_cast<unsigned>(j) >= n) return interior + (2 + (j == n)) * plane + i * n + k;
    if (static_cast<unsigned>(k) >= n) return interior + (4 + (k == n)) * plane + i * n + j;
    return (i * n + j) * n + k;
}

// Test the original moments before conversion to F/E. Temporarily use
// the energy output slots for the face viscosity, avoiding a scratch grid.
__global__ void face_viscosity(const double* u, const double* tau, double uniform_tau,
        double c, double* out) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= faces) return;
    const int dim = blockIdx.y;
    const face a(dim, index);
    double t = uniform_tau;
    if (tau) {
        const int r = depth_index(a.i, a.j, a.k);
        const int l = depth_index(a.i - (dim == 0), a.j - (dim == 1), a.k - (dim == 2));
        t = fmin(tau[r], tau[l]);
    }
    double weight = 1.;
    if (t > 1.) {
        const int r = cell(a.i, a.j, a.k);
        const int l = r - stride(dim);
        const int bright = u[l] > u[r] ? l : r;
        const double faint = fmin(u[l], u[r]);
        const double cap = c * faint;
        const double x = u[cells + bright], y = u[2 * cells + bright], z = u[3 * cells + bright];
        if (u[bright] - faint <= 18. * faint && x * x + y * y + z * z <= cap * cap) {
            const double inv = 1. / t;
            weight = inv * inv;
        }
    }
    out[dim * 4 * faces + index] = weight;
}

__global__ void to_primitives(double* u) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < cells) {
        const double inv = 1. / u[idx];
        u[cells + idx] *= inv;
        u[2 * cells + idx] *= inv;
        u[3 * cells + idx] *= inv;
    }
}

// minmod(2a, 2b, (a+b)/2) with a single sign test.
__device__ double slope(double a, double b) {
    const double bound = 2. * fmin(fabs(a), fabs(b));
    return (copysign(0.5, a) + copysign(0.5, b)) * fmin(bound, fabs(0.5 * (a + b)));
}

// The scalar PPM sweep orders each opposite pair by the direction's
// ternary index. Keep the same ordering in the monotonicity comparisons,
// including the case of an edge equal to its cell average.
__device__ double trace(const double* u, int d, bool upper) {
    const double a = u[-2 * d], b = u[-d], m = u[0], e = u[d], f = u[2 * d];
    const double s = slope(e - m, m - b);
    const double left = 0.5 * (m + e) + (1. / 6.) * (s - slope(f - e, e - m));
    const double right = 0.5 * (b + m) + (1. / 6.) * (slope(m - b, b - a) - s);
    if ((right < m) != (m < left)) return m;
    const double delta = right - left;
    const double bound = delta * delta / 6.;
    const double test = delta * (m - 0.5 * (right + left));
    if (upper) return -bound > test ? 3. * m - 2. * left : right;
    return test > bound ? 3. * m - 2. * right : left;
}

struct moments {
    double e, x, y, z;
};

__device__ moments reconstruct(const double* u, int ray, bool upper, double c) {
    const int d = upper ? -ray : ray;
    const double e = trace(u, d, upper);
    double x = trace(u + cells, d, upper);
    double y = trace(u + 2 * cells, d, upper);
    double z = trace(u + 3 * cells, d, upper);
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

__device__ wave physical_flux(moments u, int dim, double c, double vg) {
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
    const double pressure = c * c * u.e * ((s - 1.) / 3.);
    moments f{normal - vg * u.e, v * u.x, v * u.y, v * u.z};
    if (dim == 0) f.x += pressure;
    if (dim == 1) f.y += pressure;
    if (dim == 2) f.z += pressure;
    return {f, speed * (fn - spread) - vg, speed * (fn + spread) - vg};
}

__device__ moments hll(moments l, moments r, int dim, double c, double vg,
        double viscosity, double el, double er) {
    const auto a = physical_flux(l, dim, c, vg);
    const auto b = physical_flux(r, dim, c, vg);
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
    double x[n], y[n];
    double dx, omega, c;
};

// Each warp evaluates one quadrature point on 32 consecutive faces.
// Fuse PPM and HLL in registers, retaining only this tile's weighted fluxes.
// Four warps then sum each field in the scalar quadrature order.
constexpr int lanes = 32;
__global__ void integrate(const double* __restrict__ u, double* out, geometry g, bool attenuate) {
    __shared__ double samples[4][9][lanes];
    const int dim = blockIdx.y, lane = threadIdx.x, point = threadIdx.y;
    const int index = blockIdx.x * lanes + lane;
    out += dim * 4 * faces;
    if (index < faces) {
        const face a(dim, index);
        const int dn = stride(dim);
        const int r = cell(a.i, a.j, a.k), l = r - dn;
        // Center first, then the remaining 3x3 face points in ternary order.
        const int q = point == 0 ? 4 : point <= 4 ? point - 1 : point;
        const int s = q % 3 - 1, t = q / 3 - 1;
        const int tangent = s * (dim == 0 ? pitch : pitch * pitch) + t * (dim == 2 ? pitch : 1);
        const int order = s * (dim == 0 ? 3 : 1) + t * (dim == 2 ? 3 : 9);
        const int normal = dim == 0 ? 1 : dim == 1 ? 3 : 9;
        const double vg = dim == 0 ? -g.omega * (g.y[a.j] + 0.5 * s * g.dx) :
            dim == 1 ? g.omega * (g.x[a.i] + 0.5 * s * g.dx) : 0.;
        const double viscosity = attenuate ? out[index] : 1.;
        const auto left = reconstruct(u + l, tangent + dn, order + normal > 0, g.c);
        const auto right = reconstruct(u + r, tangent - dn, order - normal > 0, g.c);
        const auto f = hll(left, right, dim, g.c, vg, viscosity, u[l], u[r]);
        const double w = point == 0 ? 16. / 36. : s && t ? 1. / 36. : 4. / 36.;
        samples[0][point][lane] = w * f.e;
        samples[1][point][lane] = w * f.x;
        samples[2][point][lane] = w * f.y;
        samples[3][point][lane] = w * f.z;
    }
    __syncthreads();
    if (point < 4 && index < faces) {
        double sum = 0.;
#pragma unroll
        for (int q = 0; q < 9; ++q) sum += samples[point][q][lane];
        out[point * faces + index] = sum;
    }
}
} // namespace

void cuda_transport(const transport_block& b) {
    const int inputs = 4 * cells + (b.tau ? depths : 0);
    auto& buffer = cuda_workspace(inputs + outputs, std::max(inputs, outputs));
    double* host = buffer.host();
    for (int f = 0; f < 4; ++f) std::copy_n(b.u[f], cells, host + f * cells);
    if (b.tau) {
        double* tau = host + 4 * cells;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                const int p = i * n + j;
                std::copy_n(b.tau + cell(i, j, 0), n, tau + p * n);
                double* halo = tau + interior + p;
                halo[0 * plane] = b.tau[cell(-1, i, j)];
                halo[1 * plane] = b.tau[cell(n, i, j)];
                halo[2 * plane] = b.tau[cell(i, -1, j)];
                halo[3 * plane] = b.tau[cell(i, n, j)];
                halo[4 * plane] = b.tau[cell(i, j, -1)];
                halo[5 * plane] = b.tau[cell(i, j, n)];
            }
        }
    }
    buffer.upload(inputs);
    geometry g;
    for (int i = 0; i < n; ++i) {
        g.x[i] = b.x[0][cell(i, 0, 0)];
        g.y[i] = b.x[1][cell(0, i, 0)];
    }
    g.dx = b.dx;
    g.omega = b.omega;
    g.c = b.c;
    double* u = buffer.device();
    double* out = u + inputs;
    const auto stream = buffer.stream();
    const bool attenuate = b.tau || b.uniform_tau > 1.;
    constexpr int threads = 128;
    if (attenuate) {
        face_viscosity<<<dim3((faces + threads - 1) / threads, 3), threads, 0, stream>>>(
            u, b.tau ? u + 4 * cells : nullptr, b.uniform_tau, b.c, out);
        cuda_check(cudaGetLastError(), "face viscosity");
    }
    to_primitives<<<(cells + threads - 1) / threads, threads, 0, stream>>>(u);
    cuda_check(cudaGetLastError(), "moment conversion");
    integrate<<<dim3((faces + lanes - 1) / lanes, 3), dim3(lanes, 9), 0, stream>>>(u, out, g, attenuate);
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
