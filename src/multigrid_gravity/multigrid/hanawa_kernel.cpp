#include "hanawa_kernel.hpp"
#include <cstring>
#include <stdexcept>

namespace octotiger::multigrid::detail {
namespace {
constexpr int n = OCTOTIGER_GRIDDIM, w = n + 4;
inline double flux(const double* p, int s, double scale) {
    return ((p[s] - p[-2 * s]) - 15 * (p[0] - p[-s])) * scale;
}
// Compact centered second difference in one direction. Constants cancel
// before multiplication, including in the far field of a compact source.
inline double second(const double* p, int s) {
    return 16 * ((p[s] - p[0]) + (p[-s] - p[0])) - ((p[2 * s] - p[0]) + (p[-2 * s] - p[0]));
}
template <int axis> void face_rows(const HanawaBlock& b, double* target) {
    constexpr int stride = axis == 0 ? 1 : axis == 1 ? w : w * w;
    constexpr int nx = n + (axis == 0), ny = n + (axis == 1), nz = n + (axis == 2);
    const double scale = b.inverse_h / 12;
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j) {
            const auto* in = b.phi + 2 + w * ((j + 2) + w * (k + 2));
            auto* out =
                target + (axis == 0 ? 1 + (n + 2) * ((j + 1) + (n + 2) * (k + 1)) : nx * (j + ny * k));
#pragma omp simd
            for (int i = 0; i < nx; ++i)
                out[i] = flux(in + i, stride, scale);
        }
}
}

double hanawa_face(const double* p, int s, double inverse_h) { return flux(p, s, inverse_h / 12); }

namespace {
void baseline_rows(const HanawaBlock& b, bool faces) {
    if (faces) {
        face_rows<0>(b, b.fx);
        face_rows<1>(b, b.fy);
        face_rows<2>(b, b.fz);
        return;
    }
    const double scale = b.inverse_h * b.inverse_h / 12;
    for (int k = 0; k < n; ++k)
        for (int j = 0; j < n; ++j) {
            const auto* in = b.phi + 2 + w * ((j + 2) + w * (k + 2));
            auto* out = b.fz + n * (j + n * k);
#pragma omp simd
            for (int i = 0; i < n; ++i)
                out[i] = scale * (second(in + i, 1) + second(in + i, w) + second(in + i, w * w));
        }
}

constexpr int plane = w * w;

inline const double* phi_at(const HanawaBlock& b, int i, int j, int k) {
    return b.phi + i + 2 + w * (j + 2 + w * (k + 2));
}

template <int axis> double* face_at(const HanawaBlock& b, int i, int j, int k) {
    if constexpr (axis == 0)
        return b.fx + i + 1 + (n + 2) * (j + 1 + (n + 2) * (k + 1));
    if constexpr (axis == 1)
        return b.fy + i + n * (j + (n + 1) * k);
    return b.fz + i + n * (j + n * k);
}

// Fused interior passes share a single read of the center among the three
// lower faces. Each direction also needs its own positive boundary face.
template <int axis> void upper_faces(const HanawaBlock& b, double scale) {
    constexpr int stride = axis == 0 ? 1 : axis == 1 ? w : plane;
    for (int k = axis == 2 ? n : 0; k < n + (axis == 2); ++k)
        for (int j = axis == 1 ? n : 0; j < n + (axis == 1); ++j) {
            const auto* in = phi_at(b, 0, j, k);
            auto* out = face_at<axis>(b, 0, j, k);
#pragma omp simd
            for (int i = axis == 0 ? n : 0; i < n + (axis == 0); ++i)
                out[i] = flux(in + i, stride, scale);
        }
}

// A pack spans a contiguous part of a physical row. Choosing a divisor of
// n keeps every load inside that row, including on the smallest MPI blocks.
#if defined(__GNUC__) || defined(__clang__)
#if defined(__AVX512F__) && (OCTOTIGER_GRIDDIM % 8 == 0)
using Pack = double __attribute__((vector_size(64)));
#elif defined(__AVX__) && (OCTOTIGER_GRIDDIM % 4 == 0)
using Pack = double __attribute__((vector_size(32)));
#elif (defined(__SSE2__) || defined(__aarch64__)) && (OCTOTIGER_GRIDDIM % 2 == 0)
using Pack = double __attribute__((vector_size(16)));
#else
using Pack = double;
#endif
#else
using Pack = double;
#endif
constexpr int lanes = sizeof(Pack) / sizeof(double);

inline Pack load_pack(const double* p) {
    Pack v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}
inline void store_pack(double* p, Pack v) { std::memcpy(p, &v, sizeof(v)); }

inline Pack packed_second(Pack c, Pack lo, Pack hi, Pack lo2, Pack hi2) {
    return 16.0 * ((hi - c) + (lo - c)) - ((hi2 - c) + (lo2 - c));
}
inline Pack packed_flux(Pack lo2, Pack lo, Pack c, Pack hi) {
    return (hi - lo2) - 15.0 * (c - lo);
}

inline Pack packed_shell(const double* p, Pack c, int d) {
    return ((load_pack(p - d) - c) + (load_pack(p + d) - c)) +
           ((load_pack(p - w * d) - c) + (load_pack(p + w * d) - c)) +
           ((load_pack(p - plane * d) - c) + (load_pack(p + plane * d) - c));
}
template <int stride> inline Pack row_flux(const double* p, Pack c) {
    return packed_flux(load_pack(p - 2 * stride), load_pack(p - stride), c, load_pack(p + stride));
}

// Visit the three orientations in one z slab. Writing a full slab to one
// face array at a time avoids three concurrent streams of partial-line stores.
template <int axis> void face_slab(const HanawaBlock& b, int k, double scale) {
    constexpr int stride = axis == 0 ? 1 : axis == 1 ? w : plane;
    for (int j = 0; j < n + (axis == 1); ++j) {
        const auto* row = phi_at(b, 0, j, k);
        auto* out = face_at<axis>(b, 0, j, k);
        for (int i = 0; i < n; i += lanes)
            store_pack(out + i, scale * row_flux<stride>(row + i, load_pack(row + i)));
        if constexpr (axis == 0)
            out[n] = flux(row + n, 1, scale);
    }
}

template <bool faces> void fused_rows(const HanawaBlock& b) {
    const double scale = faces ? b.inverse_h / 12 : b.inverse_h * b.inverse_h / 12;
    for (int k = 0; k < n; ++k) {
        if constexpr (faces) {
            face_slab<0>(b, k, scale);
            face_slab<1>(b, k, scale);
            face_slab<2>(b, k, scale);
        } else {
            for (int j = 0; j < n; ++j) {
                const auto* row = phi_at(b, 0, j, k);
                auto* out = face_at<2>(b, 0, j, k);
                for (int i = 0; i < n; i += lanes) {
                    const auto* p = row + i;
                    const auto c = load_pack(p);
                    store_pack(out + i, scale * (16.0 * packed_shell(p, c, 1) - packed_shell(p, c, 2)));
                }
            }
        }
    }
    if constexpr (faces)
        face_slab<2>(b, n, scale);
}

template <bool faces> void rolling_planes(const HanawaBlock& b) {
    const double scale = faces ? b.inverse_h / 12 : b.inverse_h * b.inverse_h / 12;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; i += lanes) {
            const auto* p = phi_at(b, i, j, 0);
            auto zm2 = load_pack(p - 2 * plane), zm1 = load_pack(p - plane);
            auto c = load_pack(p), zp1 = load_pack(p + plane);
            for (int k = 0; k < n; ++k) {
                const auto zp2 = load_pack(p + 2 * plane);
                if constexpr (faces) {
                    store_pack(face_at<0>(b, i, j, k),
                               scale * packed_flux(load_pack(p - 2), load_pack(p - 1), c, load_pack(p + 1)));
                    store_pack(face_at<1>(b, i, j, k), scale * packed_flux(
                        load_pack(p - 2 * w), load_pack(p - w), c, load_pack(p + w)));
                    store_pack(face_at<2>(b, i, j, k), scale * packed_flux(zm2, zm1, c, zp1));
                } else {
                    const auto xx = packed_second(c, load_pack(p - 1), load_pack(p + 1),
                                                  load_pack(p - 2), load_pack(p + 2));
                    const auto yy = packed_second(c, load_pack(p - w), load_pack(p + w),
                                                  load_pack(p - 2 * w), load_pack(p + 2 * w));
                    const auto zz = packed_second(c, zm1, zp1, zm2, zp2);
                    store_pack(face_at<2>(b, i, j, k), scale * (xx + yy + zz));
                }
                zm2 = zm1;
                zm1 = c;
                c = zp1;
                zp1 = zp2;
                p += plane;
            }
            if constexpr (faces)
                store_pack(face_at<2>(b, i, j, n), scale * packed_flux(zm2, zm1, c, zp1));
        }
    if constexpr (faces) {
        upper_faces<0>(b, scale);
        upper_faces<1>(b, scale);
    }
}

// In first differences d[i] = phi[i]-phi[i-1], the face numerator is
// d[i-1] - 14*d[i] + d[i+1]. Successive transverse faces reuse two of
// these slopes. Their negative divergence gives the Poisson operator.
inline Pack difference_flux(Pack left, Pack middle, Pack right) {
    return (left + right) - 14.0 * middle;
}

template <bool faces> void x_differences(const HanawaBlock& b, double scale) {
    for (int k = 0; k < n; ++k)
        for (int j = 0; j < n; ++j) {
            const auto* row = phi_at(b, 0, j, k);
            auto* out = faces ? face_at<0>(b, 0, j, k) : face_at<2>(b, 0, j, k);
            for (int i = 0; i < n; i += lanes) {
                const auto* p = row + i;
                const auto prev = load_pack(p - 1), c = load_pack(p), next = load_pack(p + 1);
                const auto dm = prev - load_pack(p - 2), d = c - prev, dp = next - c;
                const auto lower = difference_flux(dm, d, dp);
                if constexpr (faces) {
                    store_pack(out + i, lower * scale);
                } else {
                    const auto upper = difference_flux(d, dp, load_pack(p + 2) - next);
                    store_pack(out + i, (lower - upper) * scale);
                }
            }
            if constexpr (faces)
                out[n] = flux(row + n, 1, scale);
        }
}

template <int axis, bool faces> void transverse_differences(const HanawaBlock& b, double scale) {
    constexpr int stride = axis == 1 ? w : plane;
    constexpr int out_stride = axis == 1 ? n : n * n;
    for (int line = 0; line < n; ++line)
        for (int i = 0; i < n; i += lanes) {
            const int j = axis == 1 ? 0 : line, k = axis == 1 ? line : 0;
            const auto* p = phi_at(b, i, j, k);
            auto* out = faces ? face_at<axis>(b, i, j, k) : face_at<2>(b, i, j, k);
            const auto m1 = load_pack(p - stride), c = load_pack(p);
            auto last = load_pack(p + stride);
            auto d = c - m1, dp = last - c;
            auto lower = difference_flux(m1 - load_pack(p - 2 * stride), d, dp);
            if constexpr (faces)
                store_pack(out, lower * scale);
            for (int t = 0; t < n; ++t) {
                const auto next = load_pack(p + (t + 2) * stride);
                const auto dpp = next - last;
                const auto upper = difference_flux(d, dp, dpp);
                if constexpr (faces)
                    store_pack(out + (t + 1) * out_stride, upper * scale);
                else
                    store_pack(out + t * out_stride, load_pack(out + t * out_stride) + (lower - upper) * scale);
                d = dp;
                dp = dpp;
                lower = upper;
                last = next;
            }
        }
}

template <bool faces> void difference_sweeps(const HanawaBlock& b) {
    const double scale = faces ? b.inverse_h / 12 : b.inverse_h * b.inverse_h / 12;
    x_differences<faces>(b, scale);
    transverse_differences<1, faces>(b, scale);
    transverse_differences<2, faces>(b, scale);
}
}

void hanawa_cpu(const HanawaBlock* blocks, std::size_t count, bool faces) {
    auto apply = [&](auto kernel) {
        for (std::size_t i = 0; i < count; ++i)
            kernel(blocks[i]);
    };
    if constexpr (n == 8 && (lanes == 4 || lanes == 8)) {
        if (count == 1 && faces)
            return rolling_planes<true>(*blocks);
        if constexpr (lanes == 4) {
            if (count == 1)
                return rolling_planes<false>(*blocks);
        } else if (!faces) {
            // The first-difference sweeps revisit the output while it fits in cache.
            if (count <= 64)
                return apply(difference_sweeps<false>);
            return apply(fused_rows<false>);
        }
    }
    apply([faces](const HanawaBlock& b) { baseline_rows(b, faces); });
}

#ifdef OCTOTIGER_MG_BENCHMARK
void hanawa_cpu_variant(const HanawaBlock& b, bool faces, int variant) {
    switch (variant) {
    case 0: return baseline_rows(b, faces);
    case 1: return faces ? fused_rows<true>(b) : fused_rows<false>(b);
    case 2: return faces ? rolling_planes<true>(b) : rolling_planes<false>(b);
    case 3: return faces ? difference_sweeps<true>(b) : difference_sweeps<false>(b);
    default: throw std::invalid_argument("Unknown Hanawa-Mullen CPU stencil variant");
    }
}
#endif
}
