// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/common_kernel/amr_gravity.hpp"

namespace octotiger::fmm::amr_gravity {

// One descriptor per contact. Links and weights stay resident on each device.
struct device_boundary {
    const std::uint32_t* offsets;
    const link* links;
    std::size_t mass_offset, output_offset;
    std::uint32_t targets;
    bool fine;
};

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline void evaluate_target(const device_boundary& b, unsigned t, const double* weights,
    const double* masses, double inv_leaf_dx, double* output) {
    if (t >= b.targets) return;
    const unsigned row = b.fine ? t / NCHILD : t;
    masses += b.mass_offset;
    double sum[4]{};
    for (auto i = b.offsets[row]; i < b.offsets[row + 1]; ++i) {
        const auto entry = b.links[i];
        const auto* w = weights + (std::size_t(entry.weight) * NCHILD) * 4;
        if (b.fine) {
            w += (t % NCHILD) * 4;
            const double m = masses[entry.source];
            for (int d = 0; d < 4; ++d) sum[d] += m * w[d];
        } else {
            for (int c = 0; c < NCHILD; ++c) {
                const double m = masses[NCHILD * entry.source + c];
                for (int d = 0; d < 4; ++d) sum[d] += m * w[c * 4 + d];
            }
        }
    }
    const double inv_dx = b.fine ? 0.5 * inv_leaf_dx : inv_leaf_dx;
    const double grad = (b.fine ? -inv_dx : inv_dx) * inv_dx;
    double* result = output + 4 * (b.output_offset + t);
    result[0] = sum[0] * inv_dx;
    for (int d = 1; d < 4; ++d) result[d] = sum[d] * grad;
}

} // namespace octotiger::fmm::amr_gravity
