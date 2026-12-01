//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#if defined(OCTOTIGER_HAVE_CUDA) || defined(OCTOTIGER_HAVE_HIP)
#include "octotiger/multipole_interactions/legacy/cuda_multipole_interaction_interface.hpp"
#include "octotiger/multipole_interactions/legacy/multipole_cuda_kernel.hpp"
#include "octotiger/multipole_interactions/util/calculate_stencil.hpp"

#include "octotiger/common_kernel/fmm_results.hpp"
#include "octotiger/defs.hpp"
#include "octotiger/options.hpp"

#include <algorithm>
#include <array>
#include <boost/core/noinit_adaptor.hpp>
#include <limits>
#include <vector>

#include <buffer_manager.hpp>
#if defined(OCTOTIGER_HAVE_CUDA)
#include <cuda_buffer_util.hpp>
#include <cuda_runtime.h>
#elif defined(OCTOTIGER_HAVE_HIP)
#include <hip/hip_runtime.h>
#include <hip_buffer_util.hpp>
#endif
#include <stream_manager.hpp>

#if defined(OCTOTIGER_HAVE_CUDA)
template <typename T>
using device_buffer_t = recycler::cuda_device_buffer<T>;
template <typename T>
using host_buffer_t = std::vector<T, boost::noinit_adaptor<recycler::recycle_allocator_cuda_host<T>>>;
using executor_t = hpx::cuda::experimental::cuda_executor;
#elif defined(OCTOTIGER_HAVE_HIP)
template <typename T>
using device_buffer_t = recycler::hip_device_buffer<T>;
template <typename T>
using host_buffer_t = std::vector<T, boost::noinit_adaptor<recycler::recycle_allocator_hip_host<T>>>;
using executor_t = hpx::cuda::experimental::cuda_executor;

#define cudaLaunchKernel hipLaunchKernel
#define cudaMemcpy hipMemcpy
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyAsync hipMemcpyAsync

#endif

namespace octotiger {
namespace fmm {
    namespace multipole_interactions {

        static host_buffer_t<double> make_pinned_buffer(size_t size) {
            host_buffer_t<double> values(size);
#ifndef NDEBUG
            std::fill(values.begin(), values.end(), std::numeric_limits<double>::signaling_NaN());
#endif
            return values;
        }

        cuda_multipole_interaction_interface::cuda_multipole_interaction_interface()
          : multipole_interaction_interface()
          , theta(opts().theta) {}

        void cuda_multipole_interaction_interface::compute_multipole_interactions(
            std::vector<real>& monopoles, const multipole_field& M_ptr,
            const std::vector<std::shared_ptr<fmm_field<3>>>& com_ptr,
            std::vector<neighbor_gravity_type>& neighbors, gsolve_type type, real dx,
            std::array<bool, geo::direction::count()>& is_direction_empty,
            std::array<real, NDIM> xbase, const bool use_root_stencil) {
            bool avail = true;
            size_t device_id =
                stream_pool::get_next_device_id<hpx::cuda::experimental::cuda_executor,
                    pool_strategy>(opts().number_gpus);
            if (m2m_type != interaction_host_kernel_type::DEVICE_ONLY) {
                avail = stream_pool::interface_available<hpx::cuda::experimental::cuda_executor,
                    pool_strategy>(opts().max_gpu_executor_queue_length, device_id);
            }
            // if (!avail || m2m_type == interaction_host_kernel_type::LEGACY ||
            //     (use_root_stencil && !opts().root_node_on_device)) {
            if (!avail || (use_root_stencil && !opts().root_node_on_device)) {
                // Run fallback CPU implementation
                multipole_interaction_interface::compute_multipole_interactions(monopoles, M_ptr,
                    com_ptr, neighbors, type, dx, is_direction_empty, xbase, use_root_stencil);
            } else {    // run on cuda device
                if (type == RHO)
                    cuda_launch_counter()++;
                else
                    cuda_launch_counter_non_rho()++;

                stream_interface<hpx::cuda::experimental::cuda_executor, pool_strategy> executor{device_id};

                const bool compact = M_ptr.components() == 16;
                const size_t multipole_values = M_ptr.components() *
                    (use_root_stencil ? INNER_CELLS : ENTRIES + SOA_PADDING);
                const size_t center_values = use_root_stencil ? 3 * INNER_CELLS : NUMBER_MASS_VALUES;
                auto halo_monopoles = make_pinned_buffer(use_root_stencil ? 0 : ENTRIES);
                auto halo_multipoles = make_pinned_buffer(use_root_stencil ? 0 : multipole_values);
                auto halo_centers = make_pinned_buffer(use_root_stencil ? 0 : center_values);
                auto expansions = make_pinned_buffer(NUMBER_POT_EXPANSIONS);
                auto corrections = make_pinned_buffer(type == RHO ? NUMBER_ANG_CORRECTIONS : 0);

                device_buffer_t<double> device_local_monopoles(use_root_stencil ? 1 : ENTRIES, device_id);
                device_buffer_t<double> device_local_expansions(multipole_values, device_id);
                device_buffer_t<double> device_centers(center_values, device_id);
                device_buffer_t<double> device_erg_exp(NUMBER_POT_EXPANSIONS, device_id);
                device_buffer_t<double> device_erg_corrs(type == RHO ? NUMBER_ANG_CORRECTIONS : 1, device_id);

                const double* moments = M_ptr.data();
                const double* positions = com_ptr[0]->data();
                if (!use_root_stencil) {
                    update_input(M_ptr, *com_ptr[0], neighbors, dx, xbase, halo_monopoles.data(),
                        halo_multipoles.data(), halo_centers.data(), *grid_ptr);
                    hpx::apply(static_cast<hpx::cuda::experimental::cuda_executor>(executor),
                        cudaMemcpyAsync, device_local_monopoles.device_side_buffer,
                        halo_monopoles.data(), local_monopoles_size, cudaMemcpyHostToDevice);
                    moments = halo_multipoles.data();
                    positions = halo_centers.data();
                }
                hpx::apply(static_cast<hpx::cuda::experimental::cuda_executor>(executor),
                    cudaMemcpyAsync, device_local_expansions.device_side_buffer,
                    moments, multipole_values * sizeof(double), cudaMemcpyHostToDevice);
                hpx::apply(static_cast<hpx::cuda::experimental::cuda_executor>(executor),
                    cudaMemcpyAsync, device_centers.device_side_buffer,
                    positions, center_values * sizeof(double), cudaMemcpyHostToDevice);
                int block_numbers = NUMBER_MULTIPOLE_BLOCKS * NUMBER_MULTIPOLE_BLOCKS;
                if (use_root_stencil) {
                    block_numbers = INX;
                }
                device_buffer_t<double> device_tmp_erg_exp(block_numbers * NUMBER_POT_EXPANSIONS, device_id);
                device_buffer_t<double> device_tmp_erg_corrs(type == RHO ? block_numbers * NUMBER_ANG_CORRECTIONS : 1, device_id);

                if (use_root_stencil) {
                    dim3 const grid_spec(INX, INX, 1);
                    dim3 const threads_per_block(1, INX, INX);
                    dim3 const grid_spec_sum_expansions(1, 20, INX);
                    dim3 const grid_spec_sum_corrections(1, 3, INX);
                    if (type == RHO) {
#if defined(OCTOTIGER_HAVE_CUDA)
                        void* args[] = {&(device_centers.device_side_buffer),
                            &(device_local_expansions.device_side_buffer),
                            &(device_tmp_erg_exp.device_side_buffer),
                            &(device_tmp_erg_corrs.device_side_buffer)};
                        launch_multipole_root_rho_cuda_kernel_post(
                            executor, grid_spec, threads_per_block, compact, args);

                        void* args_sum_expansions[] = {&block_numbers,
                            &(device_tmp_erg_exp.device_side_buffer),
                            &(device_erg_exp.device_side_buffer)};
                        void* args_sum_corrections[] = {&block_numbers,
                            &(device_tmp_erg_corrs.device_side_buffer), 
                            &(device_erg_corrs.device_side_buffer)};
                        launch_sum_multipole_potential_expansions_results_post(
                            executor, grid_spec_sum_expansions, threads_per_block, args_sum_expansions);
                        launch_sum_multipole_angular_corrections_results_post(
                            executor, grid_spec_sum_corrections, threads_per_block, args_sum_corrections);
#elif defined(OCTOTIGER_HAVE_HIP)
                        hip_multipole_interactions_kernel_root_rho_post(executor, grid_spec,
                            threads_per_block, compact, device_centers.device_side_buffer,
                            device_local_expansions.device_side_buffer,
                            device_tmp_erg_exp.device_side_buffer, device_tmp_erg_corrs.device_side_buffer);
                        hip_sum_multipole_potential_expansions_results_post(executor, grid_spec_sum_expansions,
                            threads_per_block, block_numbers,
                            device_tmp_erg_exp.device_side_buffer,
                            device_erg_exp.device_side_buffer);
                        hip_sum_multipole_angular_corrections_results_post(executor, grid_spec_sum_corrections,
                            threads_per_block, block_numbers,
                            device_tmp_erg_corrs.device_side_buffer, 
                            device_erg_corrs.device_side_buffer);
#endif
                        hpx::apply(static_cast<hpx::cuda::experimental::cuda_executor>(executor),
                            cudaMemcpyAsync, corrections.data(),
                            device_erg_corrs.device_side_buffer, angular_corrections_size,
                            cudaMemcpyDeviceToHost);
                    } else {
#if defined(OCTOTIGER_HAVE_CUDA)
                        void* args[] = {&(device_centers.device_side_buffer),
                            &(device_local_expansions.device_side_buffer),
                            &(device_tmp_erg_exp.device_side_buffer)};
                        launch_multipole_root_non_rho_cuda_kernel_post(
                            executor, grid_spec, threads_per_block, compact, args);

                        void* args_sum[] = {&block_numbers,
                            &(device_tmp_erg_exp.device_side_buffer),
                            &(device_erg_exp.device_side_buffer),};
                        launch_sum_multipole_potential_expansions_results_post(
                            executor, grid_spec_sum_expansions, threads_per_block, args_sum);
#elif defined(OCTOTIGER_HAVE_HIP)
                        hip_multipole_interactions_kernel_root_non_rho_post(executor, grid_spec,
                            threads_per_block, compact, device_centers.device_side_buffer,
                            device_local_expansions.device_side_buffer,
                            device_tmp_erg_exp.device_side_buffer);
                        hip_sum_multipole_potential_expansions_results_post(executor, grid_spec_sum_expansions,
                            threads_per_block, block_numbers,
                            device_tmp_erg_exp.device_side_buffer,
                            device_erg_exp.device_side_buffer);
#endif
                    }
                } else {
                    // Launch kernel and queue copying of results
                    dim3 const grid_spec(INX, NUMBER_MULTIPOLE_BLOCKS, NUMBER_MULTIPOLE_BLOCKS);
                    dim3 const threads_per_block(1, INX, INX);
                    dim3 const grid_spec_sum_expansions(1, 20, INX);
                    dim3 const grid_spec_sum_corrections(1, 3, INX);

                    if (type == RHO) {
                        bool second_phase = false;
#if defined(OCTOTIGER_HAVE_CUDA)
                        void* args[] = {&(device_local_monopoles.device_side_buffer),
                            &(device_centers.device_side_buffer),
                            &(device_local_expansions.device_side_buffer),
                            &(device_tmp_erg_exp.device_side_buffer),
                            &(device_tmp_erg_corrs.device_side_buffer), &theta, &second_phase};
                        launch_multipole_rho_cuda_kernel_post(
                            executor, grid_spec, threads_per_block, compact, args);

                        void* args_sum_expansions[] = {&block_numbers,
                            &(device_tmp_erg_exp.device_side_buffer),
                            &(device_erg_exp.device_side_buffer)};
                        launch_sum_multipole_potential_expansions_results_post(
                            executor, grid_spec_sum_expansions, threads_per_block, args_sum_expansions);
                        void* args_sum_corrections[] = {&block_numbers,
                            &(device_tmp_erg_corrs.device_side_buffer), 
                            &(device_erg_corrs.device_side_buffer)};
                        launch_sum_multipole_angular_corrections_results_post(
                            executor, grid_spec_sum_corrections, threads_per_block, args_sum_corrections);
#elif defined(OCTOTIGER_HAVE_HIP)
                        hip_multipole_interactions_kernel_rho_post(executor, grid_spec,
                            threads_per_block, compact, device_local_monopoles.device_side_buffer,
                            device_centers.device_side_buffer,
                            device_local_expansions.device_side_buffer,
                            device_tmp_erg_exp.device_side_buffer, device_tmp_erg_corrs.device_side_buffer,
                            theta, second_phase);
                        hip_sum_multipole_potential_expansions_results_post(executor, grid_spec_sum_expansions,
                            threads_per_block, block_numbers,
                            device_tmp_erg_exp.device_side_buffer,
                            device_erg_exp.device_side_buffer);
                        hip_sum_multipole_angular_corrections_results_post(executor, grid_spec_sum_corrections,
                            threads_per_block, block_numbers,
                            device_tmp_erg_corrs.device_side_buffer, 
                            device_erg_corrs.device_side_buffer);
#endif
                        hpx::apply(static_cast<hpx::cuda::experimental::cuda_executor>(executor),
                            cudaMemcpyAsync, corrections.data(),
                            device_erg_corrs.device_side_buffer, angular_corrections_size,
                            cudaMemcpyDeviceToHost);
                    } else {
                        bool second_phase = false;
#if defined(OCTOTIGER_HAVE_CUDA)
                        void* args[] = {&(device_local_monopoles.device_side_buffer),
                            &(device_centers.device_side_buffer),
                            &(device_local_expansions.device_side_buffer),
                            &(device_tmp_erg_exp.device_side_buffer), &theta, &second_phase};
                        launch_multipole_non_rho_cuda_kernel_post(
                            executor, grid_spec, threads_per_block, compact, args);

                        void* args_sum[] = {&block_numbers,
                            &(device_tmp_erg_exp.device_side_buffer),
                            &(device_erg_exp.device_side_buffer),};
                        launch_sum_multipole_potential_expansions_results_post(
                            executor, grid_spec_sum_expansions, threads_per_block, args_sum);
#elif defined(OCTOTIGER_HAVE_HIP)
                        hip_multipole_interactions_kernel_non_rho_post(executor, grid_spec,
                            threads_per_block, compact, device_local_monopoles.device_side_buffer,
                            device_centers.device_side_buffer,
                            device_local_expansions.device_side_buffer,
                            device_tmp_erg_exp.device_side_buffer, theta, second_phase);
                        hip_sum_multipole_potential_expansions_results_post(executor, grid_spec_sum_expansions,
                            threads_per_block, block_numbers,
                            device_tmp_erg_exp.device_side_buffer,
                            device_erg_exp.device_side_buffer);
#endif
                    }
                }
                auto fut = hpx::async(static_cast<hpx::cuda::experimental::cuda_executor>(executor),
                    cudaMemcpyAsync, expansions.data(),
                    device_erg_exp.device_side_buffer, potential_expansions_size,
                    cudaMemcpyDeviceToHost);

                // Wait for stream to finish and allow thread to jump away in the meantime
                fut.get();

                store_fmm_results<true, 20>(grid_ptr->get_L(), expansions.data(), INNER_CELLS + SOA_PADDING);
                if (type == RHO)
                    store_fmm_results<false, 3>(grid_ptr->get_L_c(), corrections.data(), INNER_CELLS + SOA_PADDING);
            }
        }

    }    // namespace multipole_interactions
}    // namespace fmm
}    // namespace octotiger
#endif
