// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/ppm4_cpu.hpp"
#if defined(OCTOTIGER_HAVE_KOKKOS) && !defined(OCTOTIGER_HAVE_STD_EXPERIMENTAL_SIMD)
#include "octotiger/unitiger/hydro_impl/hydro_performance_counters.hpp"
#endif
#if OCTOTIGER_PPM4_CPU_KERNEL == 0
#include "octotiger/unitiger/ppm4_block.hpp"
#else
#include "octotiger/unitiger/ppm4_cpu_candidates.hpp"
#endif

timestep_t launch_ppm4_cpu(const hydro::state_type& u, const hydro::x_type& x, double omega,
        std::vector<hydro_state_t<std::vector<safe_real>>>& flux, interaction_host_kernel_type host_type) {
    timestep_t step{};
#if OCTOTIGER_PPM4_CPU_KERNEL == 0
    octotiger::ppm4::block_flux<INX,H_BW,physics<NDIM>>(u,x,omega,flux,step);
#else
#if defined(OCTOTIGER_HAVE_KOKKOS) && !defined(OCTOTIGER_HAVE_STD_EXPERIMENTAL_SIMD)
    if (host_type==interaction_host_kernel_type::KOKKOS) {
        octotiger::ppm4::block_flux_kokkos<OCTOTIGER_PPM4_CPU_KERNEL,INX,H_BW,physics<NDIM>>(
            u,x,omega,flux,step);
        octotiger::hydro::hydro_kokkos_cpu_subgrids_processed.fetch_add(1,std::memory_order_relaxed);
        return step;
    }
#endif
    octotiger::ppm4::block_flux_candidate<OCTOTIGER_PPM4_CPU_KERNEL,INX,H_BW,physics<NDIM>>(
        u,x,omega,flux,step);
#endif
    return step;
}
