#include "hanawa_kernel.hpp"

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

void hanawa_cpu(const HanawaBlock& b, bool faces) {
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
}
