// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/common_kernel/amr_gravity_dispatch.hpp"
#include "octotiger/common_kernel/amr_gravity_device.hpp"
#include "octotiger/options.hpp"

#if defined(OCTOTIGER_HAVE_CUDA) || defined(OCTOTIGER_HAVE_HIP)
#include "octotiger/monopole_interactions/legacy/monopole_cuda_kernel.hpp"
#ifdef OCTOTIGER_HAVE_CUDA
#include <cuda_buffer_util.hpp>
#else
#include <hip_buffer_util.hpp>
#endif
#endif
#if defined(OCTOTIGER_HAVE_KOKKOS) && (defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL))
#include "octotiger/common_kernel/kokkos_util.hpp"
#define OCTOTIGER_FMM_KOKKOS_DEVICE
#endif

#include <hpx/modules/synchronization.hpp>
#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stream_manager.hpp>
#include <type_traits>

namespace octotiger::fmm::gravity_device {
using amr_gravity::device_boundary;

#if defined(OCTOTIGER_HAVE_CUDA) || defined(OCTOTIGER_HAVE_HIP)
struct native_runtime {
    using executor_type = hpx::cuda::experimental::cuda_executor;
    stream_interface<executor_type, round_robin_pool<executor_type>> stream;
    explicit native_runtime(std::size_t id) : stream(id) {}

#ifdef OCTOTIGER_HAVE_CUDA
    using memory = recycler::cuda_device_buffer<unsigned char>;
    using pinned_allocator = recycler::recycle_allocator_cuda_host<unsigned char>;
#else
    using memory = recycler::hip_device_buffer<unsigned char>;
    using pinned_allocator = recycler::recycle_allocator_hip_host<unsigned char>;
#endif
    using pinned = std::vector<unsigned char, boost::noinit_adaptor<pinned_allocator>>;
    struct buffer : memory {
        buffer(std::size_t id, std::size_t bytes) : memory(bytes, id) {}
        unsigned char* data() { return this->device_side_buffer; }
    };
    void upload(unsigned char* dst, const void* src, std::size_t size) {
#ifdef OCTOTIGER_HAVE_CUDA
        hpx::apply(stream.interface, cudaMemcpyAsync, dst, src, size, cudaMemcpyHostToDevice);
#else
        hpx::apply(stream.interface, hipMemcpyAsync, dst, src, size, hipMemcpyHostToDevice);
#endif
    }
    void finish_upload() { stream.interface.get_future().get(); }
    void download(unsigned char* dst, const unsigned char* src, std::size_t size) {
#ifdef OCTOTIGER_HAVE_CUDA
        hpx::async(stream.interface, cudaMemcpyAsync, dst, src, size, cudaMemcpyDeviceToHost).get();
#else
        hpx::async(stream.interface, hipMemcpyAsync, dst, src, size, hipMemcpyDeviceToHost).get();
#endif
    }
    void launch(unsigned count, unsigned max_targets, const device_boundary* boundaries,
        const double* weights, const double* masses, double inv_dx, double* output) {
        amr_gravity::launch_native_boundaries(stream, count, max_targets, boundaries, weights, masses, inv_dx, output);
    }
};
#endif

#ifdef OCTOTIGER_FMM_KOKKOS_DEVICE
struct kokkos_runtime {
    using executor_type = kokkos_device_executor;
    using pinned = host_buffer<unsigned char>;
    using buffer = device_buffer<unsigned char>;
    stream_interface<executor_type, round_robin_pool<executor_type>> stream;
    explicit kokkos_runtime(std::size_t id) : stream(id) {}
    void upload(unsigned char* dst, const void* src, std::size_t size) {
        Kokkos::deep_copy(stream.interface.instance(), kokkos_um_device_array<unsigned char>(dst, size),
            kokkos_um_array<const unsigned char>(static_cast<const unsigned char*>(src), size));
    }
    void finish_upload() { stream.interface.instance().fence(); }
    void download(unsigned char* dst, const unsigned char* src, std::size_t size) {
        hpx::kokkos::deep_copy_async(stream.interface.instance(), kokkos_um_pinned_array<unsigned char>(dst, size),
            kokkos_um_device_array<const unsigned char>(src, size)).get();
    }
    void launch(unsigned count, unsigned max_targets, const device_boundary* boundaries,
        const double* weights, const double* masses, double inv_dx, double* output) {
        using space = std::decay_t<decltype(stream.interface.instance())>;
        const Kokkos::MDRangePolicy<space, Kokkos::Rank<2>> policy(stream.interface.instance(),
            {0, 0}, {static_cast<int>(count), static_cast<int>(max_targets)});
        Kokkos::parallel_for("AMR gravity boundary pairs", policy, KOKKOS_LAMBDA(int contact, int target) {
            amr_gravity::evaluate_target(boundaries[contact], target, weights, masses, inv_dx, output);
        });
    }
};
#endif

template <typename Runtime>
struct geometry_cache {
    using buffer = typename Runtime::buffer;
    struct entry {
        hpx::once_flag ready;
        std::unique_ptr<buffer> storage;
    };
    hpx::mutex mutex;
    // Each key points to an immutable vector in the process-wide AMR plan cache.
    std::map<std::size_t, std::map<const void*, entry>> devices;
    static geometry_cache& instance() { static geometry_cache cache; return cache; }

    template <typename Values>
    auto get(Runtime& runtime, std::size_t device, const Values& values) {
        using T = typename Values::value_type;
        entry* cached;
        {
            std::lock_guard<hpx::mutex> lock(mutex);
            cached = &devices[device][values.data()];
        }
        hpx::call_once(cached->ready, [&] {
            const std::size_t bytes = values.size() * sizeof(T);
            auto storage = std::make_unique<buffer>(device, bytes);
            runtime.upload(storage->data(), values.data(), bytes);
            // Other streams may read the geometry as soon as initialization returns.
            runtime.finish_upload();
            cached->storage = std::move(storage);
        });
        return reinterpret_cast<const T*>(cached->storage->data());
    }
};

} // namespace octotiger::fmm::gravity_device
