// The same host pack and simd-math ABI selected for the Octo-Tiger hydro kernels.
#include "hanawa_stencil.hpp"
#include <simd.hpp>
#if defined(OCTOTIGER_KOKKOS_SIMD_SVE) || \
    (defined(OCTOTIGER_KOKKOS_SIMD_AUTOMATIC_DISCOVERY) && defined(__ARM_FEATURE_SVE))
#include <vector_size.hpp>
#endif
#include <algorithm>

namespace octotiger::multigrid::detail {
namespace {
// Match Octo-Tiger's explicit host SIMD choice, even when the compiler's
// default native width is larger. These types live in pinned kokkos/simd-math.
namespace abi = SIMD_NAMESPACE::simd_abi;
#if defined(OCTOTIGER_KOKKOS_SIMD_SCALAR)
using HostAbi = abi::scalar;
#elif defined(OCTOTIGER_KOKKOS_SIMD_AVX)
using HostAbi = abi::avx;
#elif defined(OCTOTIGER_KOKKOS_SIMD_AVX512)
using HostAbi = abi::avx512;
#elif defined(OCTOTIGER_KOKKOS_SIMD_VSX)
using HostAbi = abi::vsx;
#elif defined(OCTOTIGER_KOKKOS_SIMD_SVE) || \
    (defined(OCTOTIGER_KOKKOS_SIMD_AUTOMATIC_DISCOVERY) && defined(__ARM_FEATURE_SVE))
using HostAbi = abi::vector_size<64>;
#elif defined(OCTOTIGER_KOKKOS_SIMD_NEON)
using HostAbi = abi::neon;
#else
using HostAbi = abi::native;
#endif

struct KokkosAccess {
    using pack = SIMD_NAMESPACE::simd<double, HostAbi>;
    static constexpr int lanes = pack::size(), tail = hanawa_stencil::n % lanes;
    static constexpr SIMD_NAMESPACE::element_aligned_tag alignment{};
    const bool partial;

    explicit KokkosAccess(int i) : partial(tail && i == hanawa_stencil::n - tail) {}

    pack load(const double* p) const {
        // The pinned simd-math API has no masked memory operation. Copy only
        // valid lanes at a short row end, zeroing the inactive arithmetic lanes.
        if constexpr (tail) {
            if (partial) {
                typename pack::storage_type values;
                std::copy_n(p, tail, values.data());
                std::fill_n(values.data() + tail, lanes - tail, 0.);
                return pack(values);
            }
        }
        return pack(p, alignment);
    }

    void store(double* p, const pack& v) const {
        if constexpr (tail) {
            if (partial) {
                const typename pack::storage_type values(v);
                std::copy_n(values.data(), tail, p);
                return;
            }
        }
        v.copy_to(p, alignment);
    }
};
using KokkosKernels = hanawa_stencil::Kernels<KokkosAccess>;
}

int hanawa_kokkos_lanes() { return KokkosAccess::lanes; }

void hanawa_kokkos(const HanawaBlock* blocks, std::size_t count, bool faces) {
    KokkosKernels::apply(blocks, count, faces, [](const HanawaBlock& b, bool face_output) {
        if (face_output)
            KokkosKernels::faces_by_axis(b);
        else
            KokkosKernels::centered_rows(b);
    });
}
}
