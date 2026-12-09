// Hanawa & Mullen fourth-order finite-volume Poisson operator.
#pragma once
#include <cstddef>
#include <memory>

namespace octotiger::multigrid::detail {
struct HanawaBlock {
    const double* phi; // x contiguous, two ghosts per side
    double* fx;        // x faces alias a one-ghost correction grid
    double* fy;        // dense N x (N+1) x N
    double* fz;        // dense N x N x (N+1), or N^3 Laplacian
    double inverse_h;
};
void hanawa_cpu(const HanawaBlock*, std::size_t blocks, bool faces);
#ifdef OCTOTIGER_MG_KOKKOS_SIMD
void hanawa_kokkos(const HanawaBlock*, std::size_t blocks, bool faces);
int hanawa_kokkos_lanes();
#endif
#ifdef OCTOTIGER_MG_BENCHMARK
// 0 selects the original row-vectorized operator; 1 through 3 select alternatives.
void hanawa_cpu_variant(const HanawaBlock&, bool faces, int variant);
#endif
double hanawa_face(const double* positive, int stride, double inverse_h);

#ifdef OCTOTIGER_MG_CUDA
class HanawaCuda {
    struct Impl;
    std::unique_ptr<Impl> impl_;

public:
    HanawaCuda(std::size_t blocks, bool faces, int local_rank);
    ~HanawaCuda();
    void apply(const HanawaBlock*, std::size_t blocks);
#ifdef OCTOTIGER_MG_BENCHMARK
    HanawaCuda(std::size_t blocks, bool faces, int local_rank, int variant);
    double benchmark_device(const HanawaBlock*, std::size_t blocks, int repeats);
#endif
};
#endif
}
