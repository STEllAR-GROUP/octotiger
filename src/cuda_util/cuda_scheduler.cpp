//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#if defined(OCTOTIGER_HAVE_CUDA) || defined(OCTOTIGER_HAVE_HIP)
#include "octotiger/cuda_util/cuda_scheduler.hpp"
#include "octotiger/monopole_interactions/legacy/monopole_cuda_kernel.hpp"
#include "octotiger/monopole_interactions/legacy/cuda_stencil.hpp"
#include "octotiger/monopole_interactions/util/calculate_stencil.hpp"
#include "octotiger/multipole_interactions/legacy/multipole_cuda_kernel.hpp"
#include "octotiger/multipole_interactions/util/calculate_stencil.hpp"

#include "octotiger/options.hpp"
#include "octotiger/real.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iostream>
#include <memory>
#include <utility>
#include <vector>

namespace octotiger {
namespace fmm {
    namespace {
        bool native_kernel(interaction_device_kernel_type kernel) {
            return kernel == interaction_device_kernel_type::CUDA ||
                kernel == interaction_device_kernel_type::HIP;
        }

        std::unique_ptr<bool[]> unpack_mask(const std::vector<bool>& mask) {
            std::unique_ptr<bool[]> values(new bool[mask.size()]);
            std::copy(mask.begin(), mask.end(), values.get());
            return values;
        }
    }

    void init_fmm_constants() {
        const bool monopoles = native_kernel(opts().monopole_device_kernel_type);
        const bool multipoles = native_kernel(opts().multipole_device_kernel_type);
        if (!opts().gravity || opts().number_gpus == 0 || (!monopoles && !multipoles))
            return;

        std::unique_ptr<bool[]> p2p_mask, multipole_mask, inner_mask;
        std::vector<std::array<real, 4>> four_constants;
        if (monopoles) {
            monopole_interactions::check_native_stencil_size();
            auto data = monopole_interactions::calculate_stencil_masks(
                monopole_interactions::calculate_stencil().first);
            p2p_mask = unpack_mask(data.first);
            four_constants = std::move(data.second);
        }
        if (multipoles) {
            const auto masks = multipole_interactions::calculate_stencil_masks(
                multipole_interactions::calculate_stencil());
            multipole_mask = unpack_mask(masks.first);
            inner_mask = unpack_mask(masks.second);
        }

        for (std::size_t gpu_id = 0; gpu_id < opts().number_gpus; ++gpu_id) {
            std::cout << "Init FMM GPU constants on device " << gpu_id << " ..." << std::endl;
            if (monopoles) {
                static_assert(sizeof(std::array<real, 4>) == 4 * sizeof(double));
                monopole_interactions::init_stencil(
                    gpu_id, p2p_mask.get(), four_constants.front().data());
            }
            if (multipoles) {
                multipole_interactions::init_stencil(gpu_id, multipole_mask.get(), inner_mask.get());
            }
#if defined(OCTOTIGER_HAVE_CUDA)
            check_cuda_error(cudaDeviceSynchronize());
#else
            check_cuda_error(hipDeviceSynchronize());
#endif
        }
    }

}    // namespace fmm
}    // namespace octotiger
#endif
