#include "hanawa_stencil.hpp"
#include <cstring>
#include <stdexcept>

namespace octotiger::multigrid::detail {
namespace {
constexpr int n = OCTOTIGER_GRIDDIM, w = n + 4;
using hanawa_stencil::flux;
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
struct NativeAccess {
    using pack = Pack;
    static constexpr int lanes = sizeof(Pack) / sizeof(double);
    explicit NativeAccess(int) {}
    static Pack load(const double* p) {
        Pack v;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }
    static void store(double* p, Pack v) { std::memcpy(p, &v, sizeof(v)); }
};
using NativeKernels = hanawa_stencil::Kernels<NativeAccess>;

}

void hanawa_cpu(const HanawaBlock* blocks, std::size_t count, bool faces) {
    NativeKernels::apply(blocks, count, faces, baseline_rows);
}

#ifdef OCTOTIGER_MG_BENCHMARK
void hanawa_cpu_variant(const HanawaBlock& b, bool faces, int variant) {
    switch (variant) {
    case 0: return baseline_rows(b, faces);
    case 1: return faces ? NativeKernels::fused_rows<true>(b) : NativeKernels::fused_rows<false>(b);
    case 2: return faces ? NativeKernels::rolling_planes<true>(b) : NativeKernels::rolling_planes<false>(b);
    case 3: return faces ? NativeKernels::difference_sweeps<true>(b) : NativeKernels::difference_sweeps<false>(b);
    default: throw std::invalid_argument("Unknown Hanawa-Mullen CPU stencil variant");
    }
}
#endif
}
