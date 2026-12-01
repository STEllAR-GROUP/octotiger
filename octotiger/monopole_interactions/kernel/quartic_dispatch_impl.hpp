// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/monopole_interactions/kernel/gravity_device_runtime.hpp"
#include "octotiger/common_kernel/quartic_dispatch.hpp"
#include "octotiger/common_kernel/quartic_kernel.hpp"

namespace octotiger::fmm::quartic {
namespace {
template<class Runtime, int Degree, bool Point, bool Correct>
bool try_device(const input* inputs, unsigned count, const fmm_field<1>& sources, fmm_field<1>& output) {
    using executor = typename Runtime::executor_type;
    using pool = round_robin_pool<executor>;
    const auto id = stream_pool::get_next_device_id<executor,pool>(opts().number_gpus);
    const auto host_type = Point ? opts().monopole_host_kernel_type : opts().multipole_host_kernel_type;
    if (host_type != interaction_host_kernel_type::DEVICE_ONLY &&
        !stream_pool::interface_available<executor,pool>(opts().max_gpu_executor_queue_length,id)) return false;
    stream_pool::select_device<executor,pool>(id);
    Runtime rt(id);
    auto& cache = gravity_device::geometry_cache<Runtime>::instance();
    const auto header = count * sizeof(contact), bytes = header + sources.size()*sizeof(double);
    const auto result_bytes = output.size()*sizeof(double);
    static_assert(sizeof(contact) % alignof(double) == 0);
    typename Runtime::pinned host(std::max(bytes,result_bytes));
    typename Runtime::buffer in(id,bytes), out(id,result_bytes);
#ifndef NDEBUG
    rt.upload(out.data(),output.data(),result_bytes);
    rt.finish_upload();
    std::memset(host.data(), 0xff, bytes);
#endif
    for (unsigned i = 0; i < count; ++i) {
        const auto& b = inputs[i];
        const auto& rows = *b.pairs;
        contact c{cache.get(rt,id,rows.offsets),
            rows.sources.empty() ? nullptr : cache.get(rt,id,rows.sources), b.first,b.point};
        std::memcpy(host.data()+i*sizeof(c),&c,sizeof(c));
    }
    std::memcpy(host.data()+header,sources.data(),bytes-header);
    rt.upload(in.data(),host.data(),bytes);
    const auto* blocks = reinterpret_cast<const contact*>(in.data());
    const auto* masses = reinterpret_cast<const double*>(in.data()+header);
    auto* result = reinterpret_cast<double*>(out.data());
#if defined(OCTOTIGER_HAVE_CUDA) || defined(OCTOTIGER_HAVE_HIP)
    if constexpr (std::is_same_v<Runtime,gravity_device::native_runtime>)
        launch_native(rt.stream,Degree,Point,Correct,blocks,count,masses,result);
#endif
#ifdef OCTOTIGER_FMM_KOKKOS_DEVICE
    if constexpr (std::is_same_v<Runtime,gravity_device::kokkos_runtime>) {
        using space = std::decay_t<decltype(rt.stream.interface.instance())>;
        Kokkos::parallel_for("Higher-order gravity",Kokkos::RangePolicy<space>(rt.stream.interface.instance(),0,G_N3),
            KOKKOS_LAMBDA(int i) { evaluate<Degree,Point,Correct>(i,blocks,count,masses,result); });
    }
#endif
    rt.download(host.data(),out.data(),result_bytes);
    std::memcpy(output.data(),host.data(),result_bytes);
    return true;
}

template<int Degree, bool Point, bool Correct>
void dispatch(const input* inputs, unsigned count, bool root, const fmm_field<1>& sources, fmm_field<1>& output) {
    const auto device = root && !opts().root_node_on_device ? interaction_device_kernel_type::OFF : Point ? opts().monopole_device_kernel_type : opts().multipole_device_kernel_type;
#if defined(OCTOTIGER_HAVE_CUDA) || defined(OCTOTIGER_HAVE_HIP)
    if ((device == interaction_device_kernel_type::CUDA || device == interaction_device_kernel_type::HIP) &&
        try_device<gravity_device::native_runtime,Degree,Point,Correct>(inputs,count,sources,output)) return;
#endif
#ifdef OCTOTIGER_FMM_KOKKOS_DEVICE
    if ((device == interaction_device_kernel_type::KOKKOS_CUDA || device == interaction_device_kernel_type::KOKKOS_HIP ||
            device == interaction_device_kernel_type::KOKKOS_SYCL) &&
        try_device<gravity_device::kokkos_runtime,Degree,Point,Correct>(inputs,count,sources,output)) return;
#endif
    std::array<contact,geo::direction::count()+1> blocks;
    for (unsigned i=0; i<count; ++i) {
        const auto& b = inputs[i];
        blocks[i] = {b.pairs->offsets.data(),b.pairs->sources.data(),b.first,b.point};
    }
    for (unsigned i=0; i<G_N3; ++i) evaluate<Degree,Point,Correct>(i,blocks.data(),count,sources.data(),output.data());
}
template<int Degree>
void solve_degree(const input* inputs, unsigned count, bool point, bool correct, bool root,
        const fmm_field<1>& sources, fmm_field<1>& output) {
    if (point) {
        if (correct) dispatch<Degree,true,true>(inputs,count,root,sources,output);
        else dispatch<Degree,true,false>(inputs,count,root,sources,output);
    } else {
        if (correct) dispatch<Degree,false,true>(inputs,count,root,sources,output);
        else dispatch<Degree,false,false>(inputs,count,root,sources,output);
    }
}
} // namespace
void solve(const input* inputs, unsigned count, bool point, bool correct, bool root,
        const fmm_field<1>& sources, fmm_field<1>& output) {
    if (opts().fmm_expansion_degree == 5) solve_degree<5>(inputs,count,point,correct,root,sources,output);
    else solve_degree<4>(inputs,count,point,correct,root,sources,output);
}
} // namespace octotiger::fmm::quartic
