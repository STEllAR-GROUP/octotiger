// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/common_kernel/quartic_terms.hpp"
#include <cstdint>

namespace octotiger::fmm::quartic {
struct contact {
    const std::uint32_t* offsets;
    const std::uint16_t* sources;
    std::uint32_t first;
    bool point;
};

#if defined(__CUDACC__) || defined(__HIPCC__)
#define OCTO_QUARTIC_HD __host__ __device__
#else
#define OCTO_QUARTIC_HD
#endif
// Each source record contains its three coordinates followed by mass or by
// all (Degree+1)² harmonic moments. The first contact also supplies the target records.
template<int Degree, bool TargetPoint, bool SourcePoint, bool Correct>
OCTO_QUARTIC_HD inline void accumulate(const contact& block, unsigned cell, const double* sources,
    const double* target, double* local, double* correction) {
    sources += block.first;
    for (auto i = block.offsets[cell]; i < block.offsets[cell + 1]; ++i) {
        const auto* source = sources + (SourcePoint ? 4 : 3 + (Degree+1)*(Degree+1)) * block.sources[i];
        const double x = target[0] - source[0], y = target[1] - source[1], z = target[2] - source[2];
        const double inv = 1.0 / sqrt(x*x + y*y + z*z);
        if constexpr (TargetPoint && SourcePoint) {
            const double m_over_r = source[3] * inv;
            const double grad = m_over_r * inv * inv;
            local[0] -= m_over_r;
            local[1] += x * grad;
            local[2] += y * grad;
            local[3] += z * grad;
        } else {
            interact<Degree,TargetPoint,SourcePoint,Correct>(local, correction, target+3, source+3, x,y,z,inv);
        }
    }
}

template<int Degree, bool Point, bool Correct>
OCTO_QUARTIC_HD inline void evaluate(unsigned cell, const contact* blocks, unsigned count,
    const double* sources, double* out) {
    constexpr int width = Point ? 4 : 4 + (Degree+1)*(Degree+1);
    double local[width]{}, correction[3]{};
    const double* target = sources + (Point ? 4 : 3 + (Degree+1)*(Degree+1))*cell;
    for (unsigned i = 0; i < count; ++i) {
        if (blocks[i].point) accumulate<Degree,Point,true,Correct>(blocks[i],cell,sources,target,local,correction);
        else accumulate<Degree,Point,false,Correct>(blocks[i],cell,sources,target,local,correction);
    }
    out += cell * (width + (Correct ? 3 : 0));
    for (int i = 0; i < width; ++i) out[i] = local[i];
    if constexpr (Correct) for (int i = 0; i < 3; ++i) out[width+i] = correction[i];
}
#undef OCTO_QUARTIC_HD
}
