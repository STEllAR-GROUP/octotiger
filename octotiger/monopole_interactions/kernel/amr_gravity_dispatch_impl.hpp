// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/monopole_interactions/kernel/gravity_device_runtime.hpp"

namespace octotiger::fmm::amr_gravity {
using namespace gravity_device;
namespace {
template <typename Runtime>
bool try_device(const std::vector<boundary_input>& inputs, real leaf_dx, fmm_field<20>& local) {
    using executor = typename Runtime::executor_type;
    using pool = round_robin_pool<executor>;
    const auto id = stream_pool::get_next_device_id<executor, pool>(opts().number_gpus);
    if (opts().monopole_host_kernel_type != interaction_host_kernel_type::DEVICE_ONLY &&
        !stream_pool::interface_available<executor, pool>(opts().max_gpu_executor_queue_length, id))
        return false;
    stream_pool::select_device<executor, pool>(id);
    Runtime runtime(id);

    std::size_t mass_count = 0, target_count = 0, max_targets = 0;
    for (const auto& input : inputs) {
        const auto& p = *input.pairs;
        const auto n = input.target_is_fine ? p.fine_cells.size() : p.coarse_cells.size();
        mass_count += input.target_is_fine ? p.coarse_cells.size() : p.fine_cells.size();
        target_count += n;
        max_targets = std::max(max_targets, n);
    }
    if (target_count == 0) return true;
    static_assert(sizeof(device_boundary) % alignof(double) == 0);
    const auto header_bytes = inputs.size() * sizeof(device_boundary);
    const auto input_bytes = header_bytes + mass_count * sizeof(double);
    const auto output_bytes = target_count * 4 * sizeof(double);
    typename Runtime::pinned host(std::max(input_bytes, output_bytes));
    typename Runtime::buffer device_input(id, input_bytes), device_output(id, output_bytes);
#ifndef NDEBUG
    // Mark untouched output rows with signaling NaNs and fresh input bytes with all bits set.
    const double unset = std::numeric_limits<double>::signaling_NaN();
    for (std::size_t i = 0; i < output_bytes; i += sizeof(unset))
        std::memcpy(host.data() + i, &unset, sizeof(unset));
    runtime.upload(device_output.data(), host.data(), output_bytes);
    runtime.finish_upload();
    std::memset(host.data(), 0xff, input_bytes);
#endif
    auto& cache = geometry_cache<Runtime>::instance();
    static_assert(sizeof(child_weights) == sizeof(double) * NCHILD * 4);
    const auto* weights = reinterpret_cast<const double*>(cache.get(runtime, id, get_weights()));
    std::size_t mass_offset = 0, target_offset = 0;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto& input = inputs[i];
        const auto& p = *input.pairs;
        const auto& rows = input.target_is_fine ? p.fine : p.coarse;
        const auto sources = input.target_is_fine ? p.coarse_cells.size() : p.fine_cells.size();
        const auto targets = input.target_is_fine ? p.fine_cells.size() : p.coarse_cells.size();
        device_boundary descriptor{nullptr, nullptr, mass_offset, target_offset,
            static_cast<std::uint32_t>(targets), input.target_is_fine};
        if (targets) {
            descriptor.offsets = cache.get(runtime, id, rows.offsets);
            descriptor.links = cache.get(runtime, id, rows.links);
            std::memcpy(host.data() + header_bytes + mass_offset * sizeof(double),
                input.packed_masses, sources * sizeof(double));
        }
        std::memcpy(host.data() + i * sizeof(descriptor), &descriptor, sizeof(descriptor));
        mass_offset += sources;
        target_offset += targets;
    }

    // Every contact owns disjoint output rows. The single return transfer can reuse the
    // staging buffer after the input copy in this stream. Adding rows in neighbor order
    // gives reproducible results even when several faces contribute to the same cell.
    runtime.upload(device_input.data(), host.data(), input_bytes);
    runtime.launch(inputs.size(), max_targets, reinterpret_cast<const device_boundary*>(device_input.data()),
        weights, reinterpret_cast<const double*>(device_input.data() + header_bytes), 1.0 / leaf_dx,
        reinterpret_cast<double*>(device_output.data()));
    runtime.download(host.data(), device_output.data(), output_bytes);
    std::size_t offset = 0;
    for (const auto& input : inputs) {
        const auto& cells = input.target_is_fine ? input.pairs->fine_cells : input.pairs->coarse_cells;
        for (const auto cell : cells) {
            double row[4];
            std::memcpy(row, host.data() + offset, sizeof(row));
            for (int d = 0; d < 4; ++d) local(d, cell) += row[d];
            offset += sizeof(row);
        }
    }
    return true;
}

} // namespace

void apply_boundaries(const std::vector<boundary_input>& inputs, real leaf_dx, fmm_field<20>& local) {
    if (inputs.empty()) return;
#if defined(OCTOTIGER_HAVE_CUDA) || defined(OCTOTIGER_HAVE_HIP)
    if ((opts().monopole_device_kernel_type == interaction_device_kernel_type::CUDA ||
            opts().monopole_device_kernel_type == interaction_device_kernel_type::HIP) &&
        try_device<native_runtime>(inputs, leaf_dx, local)) return;
#endif
#ifdef OCTOTIGER_FMM_KOKKOS_DEVICE
    if ((opts().monopole_device_kernel_type == interaction_device_kernel_type::KOKKOS_CUDA ||
            opts().monopole_device_kernel_type == interaction_device_kernel_type::KOKKOS_HIP ||
            opts().monopole_device_kernel_type == interaction_device_kernel_type::KOKKOS_SYCL) &&
        try_device<kokkos_runtime>(inputs, leaf_dx, local)) return;
#endif
    for (const auto& input : inputs) {
        const real coarse_dx = input.target_is_fine ? 2 * leaf_dx : leaf_dx;
        apply(*input.pairs, input.target_is_fine, input.packed_masses, coarse_dx, local);
    }
}

void clear_device_plans() {
#if defined(OCTOTIGER_HAVE_CUDA) || defined(OCTOTIGER_HAVE_HIP)
    geometry_cache<native_runtime>::instance().devices.clear();
#endif
#ifdef OCTOTIGER_FMM_KOKKOS_DEVICE
    geometry_cache<kokkos_runtime>::instance().devices.clear();
#endif
}

} // namespace octotiger::fmm::amr_gravity
