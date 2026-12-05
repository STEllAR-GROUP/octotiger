// Shared packed Hanawa-Mullen stencils for compiler vectors and Kokkos simd-math.
#pragma once

#include "hanawa_kernel.hpp"

namespace octotiger::multigrid::detail::hanawa_stencil {
constexpr int n = OCTOTIGER_GRIDDIM, w = n + 4, plane = w * w;

inline double flux(const double* p, int s, double scale) {
    return ((p[s] - p[-2 * s]) - 15 * (p[0] - p[-s])) * scale;
}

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

// Access supplies one row pack, including a bounded final pack when needed.
template <class Access> struct Kernels {
    using Pack = typename Access::pack;
    static constexpr int lanes = Access::lanes;
    static Pack packed_second(Pack c, Pack lo, Pack hi, Pack lo2, Pack hi2) {
        return 16.0 * ((hi - c) + (lo - c)) - ((hi2 - c) + (lo2 - c));
    }
    static Pack packed_flux(Pack lo2, Pack lo, Pack c, Pack hi) {
        return (hi - lo2) - 15.0 * (c - lo);
    }

    static Pack packed_shell(const Access& mem, const double* p, Pack c, int d) {
        return ((mem.load(p - d) - c) + (mem.load(p + d) - c)) +
               ((mem.load(p - w * d) - c) + (mem.load(p + w * d) - c)) +
               ((mem.load(p - plane * d) - c) + (mem.load(p + plane * d) - c));
    }
    template <int stride> static Pack row_flux(const Access& mem, const double* p, Pack c) {
        return packed_flux(mem.load(p - 2 * stride), mem.load(p - stride), c, mem.load(p + stride));
    }

    // Visit the three orientations in one z slab. Writing a full slab to one
    // face array at a time avoids three concurrent streams of partial-line stores.
    template <int axis> static void face_slab(const HanawaBlock& b, int k, double scale) {
        constexpr int stride = axis == 0 ? 1 : axis == 1 ? w : plane;
        for (int j = 0; j < n + (axis == 1); ++j) {
            const auto* row = phi_at(b, 0, j, k);
            auto* out = face_at<axis>(b, 0, j, k);
            for (int i = 0; i < n; i += lanes) {
                const Access mem(i);
                mem.store(out + i, scale * row_flux<stride>(mem, row + i, mem.load(row + i)));
            }
            if constexpr (axis == 0)
                out[n] = flux(row + n, 1, scale);
        }
    }

    template <bool faces> static void fused_rows(const HanawaBlock& b) {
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
                        const Access mem(i);
                        const auto* p = row + i;
                        const auto c = mem.load(p);
                        mem.store(out + i, scale * (16.0 * packed_shell(mem, p, c, 1) - packed_shell(mem, p, c, 2)));
                    }
                }
            }
        }
        if constexpr (faces)
            face_slab<2>(b, n, scale);
    }

    template <bool faces> static void rolling_planes(const HanawaBlock& b) {
        const double scale = faces ? b.inverse_h / 12 : b.inverse_h * b.inverse_h / 12;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; i += lanes) {
                const Access mem(i);
                const auto* p = phi_at(b, i, j, 0);
                auto zm2 = mem.load(p - 2 * plane), zm1 = mem.load(p - plane);
                auto c = mem.load(p), zp1 = mem.load(p + plane);
                for (int k = 0; k < n; ++k) {
                    const auto zp2 = mem.load(p + 2 * plane);
                    if constexpr (faces) {
                        mem.store(face_at<0>(b, i, j, k),
                                   scale * packed_flux(mem.load(p - 2), mem.load(p - 1), c, mem.load(p + 1)));
                        mem.store(face_at<1>(b, i, j, k), scale * packed_flux(
                            mem.load(p - 2 * w), mem.load(p - w), c, mem.load(p + w)));
                        mem.store(face_at<2>(b, i, j, k), scale * packed_flux(zm2, zm1, c, zp1));
                    } else {
                        const auto xx = packed_second(c, mem.load(p - 1), mem.load(p + 1),
                                                      mem.load(p - 2), mem.load(p + 2));
                        const auto yy = packed_second(c, mem.load(p - w), mem.load(p + w),
                                                      mem.load(p - 2 * w), mem.load(p + 2 * w));
                        const auto zz = packed_second(c, zm1, zp1, zm2, zp2);
                        mem.store(face_at<2>(b, i, j, k), scale * (xx + yy + zz));
                    }
                    zm2 = zm1;
                    zm1 = c;
                    c = zp1;
                    zp1 = zp2;
                    p += plane;
                }
                if constexpr (faces)
                    mem.store(face_at<2>(b, i, j, n), scale * packed_flux(zm2, zm1, c, zp1));
            }
        if constexpr (faces) {
            upper_faces<0>(b, scale);
            upper_faces<1>(b, scale);
        }
    }

    // In first differences d[i] = phi[i]-phi[i-1], the face numerator is
    // d[i-1] - 14*d[i] + d[i+1]. Successive transverse faces reuse two of
    // these slopes. Their negative divergence gives the Poisson operator.
    static Pack difference_flux(Pack left, Pack middle, Pack right) {
        return (left + right) - 14.0 * middle;
    }

    template <bool faces> static void x_differences(const HanawaBlock& b, double scale) {
        for (int k = 0; k < n; ++k)
            for (int j = 0; j < n; ++j) {
                const auto* row = phi_at(b, 0, j, k);
                auto* out = faces ? face_at<0>(b, 0, j, k) : face_at<2>(b, 0, j, k);
                for (int i = 0; i < n; i += lanes) {
                    const Access mem(i);
                    const auto* p = row + i;
                    const auto prev = mem.load(p - 1), c = mem.load(p), next = mem.load(p + 1);
                    const auto dm = prev - mem.load(p - 2), d = c - prev, dp = next - c;
                    const auto lower = difference_flux(dm, d, dp);
                    if constexpr (faces) {
                        mem.store(out + i, lower * scale);
                    } else {
                        const auto upper = difference_flux(d, dp, mem.load(p + 2) - next);
                        mem.store(out + i, (lower - upper) * scale);
                    }
                }
                if constexpr (faces)
                    out[n] = flux(row + n, 1, scale);
            }
    }

    template <int axis, bool faces> static void transverse_differences(const HanawaBlock& b, double scale) {
        constexpr int stride = axis == 1 ? w : plane;
        constexpr int out_stride = axis == 1 ? n : n * n;
        for (int line = 0; line < n; ++line)
            for (int i = 0; i < n; i += lanes) {
                const Access mem(i);
                const int j = axis == 1 ? 0 : line, k = axis == 1 ? line : 0;
                const auto* p = phi_at(b, i, j, k);
                auto* out = faces ? face_at<axis>(b, i, j, k) : face_at<2>(b, i, j, k);
                const auto m1 = mem.load(p - stride), c = mem.load(p);
                auto last = mem.load(p + stride);
                auto d = c - m1, dp = last - c;
                auto lower = difference_flux(m1 - mem.load(p - 2 * stride), d, dp);
                if constexpr (faces)
                    mem.store(out, lower * scale);
                for (int t = 0; t < n; ++t) {
                    const auto next = mem.load(p + (t + 2) * stride);
                    const auto dpp = next - last;
                    const auto upper = difference_flux(d, dp, dpp);
                    if constexpr (faces)
                        mem.store(out + (t + 1) * out_stride, upper * scale);
                    else
                        mem.store(out + t * out_stride, mem.load(out + t * out_stride) + (lower - upper) * scale);
                    d = dp;
                    dp = dpp;
                    lower = upper;
                    last = next;
                }
            }
    }

    template <bool faces> static void difference_sweeps(const HanawaBlock& b) {
        const double scale = faces ? b.inverse_h / 12 : b.inverse_h * b.inverse_h / 12;
        x_differences<faces>(b, scale);
        transverse_differences<1, faces>(b, scale);
        transverse_differences<2, faces>(b, scale);
    }

    // The streaming native winner writes one complete face field at a time.
    template <int axis> static void directional_faces(const HanawaBlock& b) {
        const double scale = b.inverse_h / 12;
        for (int k = 0; k < n + (axis == 2); ++k)
            face_slab<axis>(b, k, scale);
    }

    static void faces_by_axis(const HanawaBlock& b) {
        directional_faces<0>(b);
        directional_faces<1>(b);
        directional_faces<2>(b);
    }

    // SIMD translation of the native baseline's three centered differences.
    static void centered_rows(const HanawaBlock& b) {
        const double scale = b.inverse_h * b.inverse_h / 12;
        for (int k = 0; k < n; ++k)
            for (int j = 0; j < n; ++j) {
                const auto* row = phi_at(b, 0, j, k);
                auto* out = face_at<2>(b, 0, j, k);
                for (int i = 0; i < n; i += lanes) {
                    const Access mem(i);
                    const auto* p = row + i;
                    const auto c = mem.load(p);
                    const auto axis = [&](int s) {
                        return packed_second(c, mem.load(p - s), mem.load(p + s),
                            mem.load(p - 2 * s), mem.load(p + 2 * s));
                    };
                    mem.store(out + i, scale * (axis(1) + axis(w) + axis(plane)));
                }
            }
    }

    template <class Baseline> static void apply(const HanawaBlock* blocks, std::size_t count, bool faces, Baseline baseline) {
        auto batch = [&](auto kernel) {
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
                    return batch(difference_sweeps<false>);
                return batch(fused_rows<false>);
            }
        }
        batch([&](const HanawaBlock& b) { baseline(b, faces); });
    }
};
}
