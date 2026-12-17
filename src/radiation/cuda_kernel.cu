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

template<bool waves = true>
__device__ auto physical_flux(moments u, int dim, double c, double vg, double pressure_energy) {
    const double inv = 1. / (c * u.e);
    const double x = u.x * inv, y = u.y * inv, z = u.z * inv;
    const double f2 = x * x + y * y + z * z;
    const double normal = dim == 0 ? u.x : dim == 1 ? u.y : u.z;
    const double fn = normal * inv;
    const double s = sqrt(4. - 3. * fmin(f2, 1.));
    const double beta = 3. * fn / (2. + s);
    const double v = c * beta - vg;
    const double pressure = c * c * pressure_energy * ((s - 1.) / 3.);
    moments f{normal - vg * u.e, v * u.x, v * u.y, v * u.z};
    if (dim == 0) f.x += pressure;
    if (dim == 1) f.y += pressure;
    if (dim == 2) f.z += pressure;
    if constexpr (waves) {
        const double spread = sqrt(fmax((2. / 3.) * (s - 1.) * (s - fn * beta), 0.));
        const double speed = c / s;
        return wave{f, speed * (fn - spread) - vg, speed * (fn + spread) - vg};
    } else {
        return f;
    }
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

// As in the CPU sweep, test both outgoing updates before changing
// the shared face flux. Only the original cell moments enter G.
__device__ moments split_face(moments h, moments ul, moments ur, int dim,
        double c, double vg, double speed) {
    const auto gl = physical_flux<false>(ul, dim, c, vg, ul.e);
    const auto gr = physical_flux<false>(ur, dim, c, vg, ur.e);
    const moments a{speed * ul.e + gl.e, speed * ul.x + gl.x,
        speed * ul.y + gl.y, speed * ul.z + gl.z};
    const moments b{speed * ur.e - gr.e, speed * ur.x - gr.x,
        speed * ur.y - gr.y, speed * ur.z - gr.z};
    const auto norm2 = [](double x, double y, double z) { return x * x + y * y + z * z; };
    const double a2 = norm2(a.x - 2. * h.x, a.y - 2. * h.y, a.z - 2. * h.z);
    const double b2 = norm2(b.x + 2. * h.x, b.y + 2. * h.y, b.z + 2. * h.z);
    const double ea = c * (a.e - 2. * h.e), eb = c * (b.e + 2. * h.e);
    if (!(ea < 0. || eb < 0. || ea * ea < a2 || eb * eb < b2)) return h;

    const double l = fmax(a.e, 0.), r = fmax(b.e, 0.), total = l + r;
    if (total == 0.) return {0., 0., 0., 0.};
    const double z = fmin(l, fmax(-r, 2. * h.e));
    const double x = l - z, y = r + z;
    const double fraction = fmin(x, y) / total;
    const auto split = [=](double left, double right) {
        const double part = fraction * (left + right);
        return 0.5 * (y < x ? part - right : left - part);
    };
    return {0.5 * z, split(a.x, b.x), split(a.y, b.y), split(a.z, b.z)};
}

// Per-block grid velocities and constants follow the packed moments
// and depths. A uniform opacity needs just one depth in the same slot.
constexpr int geometry = 2 * n + 2;

// One thread owns one face center. Keep the entire four-cell PLM stencil
// in registers, including the original moments needed by the AP correction.
__global__ void integrate(const double* __restrict__ u, double* __restrict__ out,
        int inputs) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= faces) return;
    u += blockIdx.z * inputs;
    const double* g = u + inputs - geometry;
    const double c = g[2 * n];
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
    const double* tau = u + 4 * cells;
    const double t = inputs == 4 * cells + 1 + geometry ? tau[0] : fmin(tau[l], tau[r]);
    const double weight = viscosity(ul, ur, t, c);
    const moments before = primitives(load(u, lm)), after = primitives(load(u, rp));
    moments left = primitives(ul), right = primitives(ur);
    reconstruct(before.e, left.e, right.e, after.e);
    reconstruct(before.x, left.x, right.x, after.x);
    reconstruct(before.y, left.y, right.y, after.y);
    reconstruct(before.z, left.z, right.z, after.z);
    const double floor = fmin(ul.e, ur.e);
    const double vg = dim == 0 ? g[a.j] : dim == 1 ? g[n + a.i] : 0.;
    auto f = hll(conserve(left, floor, c), conserve(right, floor, c),
        dim, c, vg, weight, ul.e, ur.e);
    const double speed = g[2 * n + 1];
    if (speed > 0.) f = split_face(f, ul, ur, dim, c, vg, speed);
    out += blockIdx.z * outputs + dim * 4 * faces;
    out[index] = f.e;
    out[faces + index] = f.x;
    out[2 * faces + index] = f.y;
    out[3 * faces + index] = f.z;
}
} // namespace

void cuda_transport_batch(const transport_block* const* blocks, int count, int driver) {
    assert(count > 0 && count <= cuda_transport_limit);
    const int inputs = 4 * cells + (blocks[0]->tau ? depths : 1) + geometry;
    const auto device_size = count * (inputs + outputs);
    const auto host_size = count * std::max(inputs, outputs);
    // Drivers migrate between workers. Keep at most two batch allocations
    // per layout, independent of the number of HPX workers on this GPU.
    auto& buffer = [&]() -> cuda_buffer& {
        if (driver < 0) return cuda_workspace(device_size, host_size);
        assert(driver < 2);
        static cuda_buffer slots[2][2];
        auto& slot = slots[blocks[0]->tau != nullptr][driver];
        slot.reserve(device_size, host_size);
        return slot;
    }();
    for (int j = 0; j < count; ++j) {
        const auto& b = *blocks[j];
        assert(bool(b.tau) == bool(blocks[0]->tau));
        double* host = buffer.host() + j * inputs;
        for (int f = 0; f < 4; ++f) pack<halo>(b.u[f], host + f * cells);
        if (b.tau) pack<1>(b.tau, host + 4 * cells);
        else host[4 * cells] = b.uniform_tau;
        double* g = host + inputs - geometry;
        for (int i = 0; i < n; ++i) {
            g[i] = -b.omega * b.x[1][i];
            g[n + i] = b.omega * b.x[0][i];
        }
        g[2 * n] = b.c;
        g[2 * n + 1] = b.packet_speed;
    }
    buffer.upload(count * inputs);
    double* u = buffer.device();
    constexpr int threads = 64;
    integrate<<<dim3((faces + threads - 1) / threads, 3, count), threads, 0, buffer.stream()>>>(
        u, u + count * inputs, inputs);
    cuda_check(cudaGetLastError(), "face integration");
    buffer.download(count * outputs, count * inputs);
    for (int j = 0; j < count; ++j)
        for (int d = 0; d < 3; ++d)
            for (int f = 0; f < 4; ++f)
                std::copy_n(buffer.host() + j * outputs + (d * 4 + f) * faces,
                    faces, blocks[j]->flux[d][f]);
}

void cuda_transport(const transport_block& b) {
    const transport_block* single = &b;
    cuda_transport_batch(&single, 1);
}

} // namespace octotiger::radiation
