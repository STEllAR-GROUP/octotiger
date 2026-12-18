//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#if defined(OCTOTIGER_HAVE_CUDA) || defined(OCTOTIGER_HAVE_HIP)
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "octotiger/cuda_util/cuda_scheduler.hpp"
#include "octotiger/monopole_interactions/legacy/monopole_cuda_kernel.hpp"
#include "octotiger/monopole_interactions/util/calculate_stencil.hpp"
#include "octotiger/multipole_interactions/legacy/multipole_cuda_kernel.hpp"
#include "octotiger/multipole_interactions/util/calculate_stencil.hpp"
#include "octotiger/options.hpp"
#include "octotiger/real.hpp"

namespace octotiger {
namespace fmm {
#ifdef OCTOTIGER_HAVE_CUDA
    void cuda_error(cudaError_t err) {
        if (err != cudaSuccess) {
            std::stringstream temp;
            temp << "CUDA function returned error code " << cudaGetErrorString(err);
            throw std::runtime_error(temp.str());
        }
    }
#endif
    void init_fmm_constants() {
        std::size_t gpu_count = opts().number_gpus;
        // Create necessary data and add padding
        two_phase_stencil const stencil = multipole_interactions::calculate_stencil();
        auto p2p_stencil_pair = monopole_interactions::calculate_stencil();

        // new p2p stencil stuff
        auto p2p_stencil_mask_pair =
            monopole_interactions::calculate_stencil_masks(p2p_stencil_pair.first);
        auto p2p_stencil_mask = p2p_stencil_mask_pair.first;
        auto p2p_four_constants = p2p_stencil_mask_pair.second;

        // new multipole stencil
        auto multipole_stencil_pair = multipole_interactions::calculate_stencil_masks(stencil);
        auto multipole_stencil = multipole_stencil_pair.first;
        auto multipole_inner_stencil = multipole_stencil_pair.second;

        // Move data to constant memory, once per gpu
        for (std::size_t gpu_id = 0; gpu_id < gpu_count; ++gpu_id) {
            std::cout << "Init FMM GPU constants on device " << gpu_id << " ..." << std::endl;
            // Stuff to move to constant memory
            std::unique_ptr<std::uint8_t[]> stencil_masks(new std::uint8_t[FULL_STENCIL_SIZE]);
            std::unique_ptr<real[]> four_constants_tmp(new real[4 * FULL_STENCIL_SIZE]);
#ifndef NDEBUG
            std::fill_n(stencil_masks.get(), FULL_STENCIL_SIZE,
                std::numeric_limits<std::uint8_t>::max());
            std::fill_n(four_constants_tmp.get(), 4 * FULL_STENCIL_SIZE,
                std::numeric_limits<real>::signaling_NaN());
#endif
            for (auto i = 0; i < FULL_STENCIL_SIZE; ++i) {
                four_constants_tmp[i * 4 + 0] = p2p_four_constants[i][0];
                four_constants_tmp[i * 4 + 1] = p2p_four_constants[i][1];
                four_constants_tmp[i * 4 + 2] = p2p_four_constants[i][2];
                four_constants_tmp[i * 4 + 3] = p2p_four_constants[i][3];
                stencil_masks[i] = p2p_stencil_mask[i];
            }
            monopole_interactions::init_stencil(
                gpu_id, std::move(stencil_masks), std::move(four_constants_tmp));

            std::unique_ptr<bool[]> multipole_stencil_masks =
                std::make_unique<bool[]>(FULL_STENCIL_SIZE);
            std::unique_ptr<bool[]> multipole_inner_stencil_masks =
                std::make_unique<bool[]>(FULL_STENCIL_SIZE);
            for (auto i = 0; i < FULL_STENCIL_SIZE; ++i) {
                if (multipole_inner_stencil[i]) {
                    multipole_inner_stencil_masks[i] = true;
                } else {
                    multipole_inner_stencil_masks[i] = false;
                }
                if (multipole_stencil[i]) {
                    multipole_stencil_masks[i] = true;
                } else {
                    multipole_stencil_masks[i] = false;
                }
            }
            multipole_interactions::init_stencil(gpu_id, std::move(multipole_stencil_masks),
                std::move(multipole_inner_stencil_masks));
            cudaDeviceSynchronize();
        }
    }

}    // namespace fmm
}    // namespace octotiger
#endif
