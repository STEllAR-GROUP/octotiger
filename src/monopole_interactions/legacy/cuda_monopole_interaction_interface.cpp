//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <stdexcept>
#if defined(OCTOTIGER_HAVE_CUDA) || defined(OCTOTIGER_HAVE_HIP)

#include "octotiger/monopole_interactions/legacy/cuda_monopole_interaction_interface.hpp"
#include "octotiger/monopole_interactions/legacy/p2m_interaction_interface.hpp"
#include "octotiger/monopole_interactions/legacy/monopole_cuda_kernel.hpp"
#include "octotiger/monopole_interactions/util/calculate_stencil.hpp"

#include "octotiger/common_kernel/fmm_results.hpp"
#include "octotiger/defs.hpp"
#include "octotiger/options.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <vector>

#include <boost/core/noinit_adaptor.hpp>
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
    namespace monopole_interactions {
#ifndef OCTOTIGER_HAVE_HIP
        inline void run_p2m_kernel(gsolve_type type, bool compact, double theta, double* device_center_of_masses,
            double* device_local_expansions, double* device_center_of_masses_inner_cells,
            double* device_erg, double* device_erg_corrs,
            stream_interface<hpx::cuda::experimental::cuda_executor, pool_strategy>& executor,
            multiindex<>& start_index, multiindex<>& end_index, multiindex<>& neighbor_size,
            multiindex<>& dir_index, multiindex<>& cells_start, multiindex<>& cells_end) {
            if (type == RHO) {
                dim3 const grid_spec(cells_end.x - cells_start.x, 1, 1);
                dim3 const threads_per_block(
                    1, cells_end.y - cells_start.y, cells_end.z - cells_start.z);
                void* args[] = {&(device_local_expansions), &(device_center_of_masses),
                    &(device_center_of_masses_inner_cells), &(device_erg), &(device_erg_corrs),
                    &neighbor_size, &start_index, &end_index, &dir_index, &theta, &cells_start};
                // executor.post(cudaLaunchKernel<decltype(cuda_p2m_interaction_rho)>,
                //     cuda_p2m_interaction_rho, grid_spec, threads_per_block, args, 0);
                launch_p2m_rho_cuda_kernel_post(executor, grid_spec, threads_per_block, compact, args);
            } else {
                dim3 const grid_spec(cells_end.x - cells_start.x, 1, 1);
                dim3 const threads_per_block(
                    1, cells_end.y - cells_start.y, cells_end.z - cells_start.z);
                void* args[] = {&(device_local_expansions), &(device_center_of_masses),
                    &(device_center_of_masses_inner_cells), &(device_erg), &neighbor_size,
                    &start_index, &end_index, &dir_index, &theta, &cells_start};
                // executor.post(cudaLaunchKernel<decltype(cuda_p2m_interaction_non_rho)>,
                //     cuda_p2m_interaction_non_rho, grid_spec, threads_per_block, args, 0);
                launch_p2m_non_rho_cuda_kernel_post(executor, grid_spec, threads_per_block, compact, args);
            }
        }
#endif

        cuda_monopole_interaction_interface::cuda_monopole_interaction_interface()
          : monopole_interaction_interface()
          , theta(opts().theta) {}

        void cuda_monopole_interaction_interface::compute_interactions(std::vector<real>& monopoles,
            std::vector<std::shared_ptr<fmm_field<3>>>& com_ptr,
            std::vector<neighbor_gravity_type>& neighbors, gsolve_type type, real dx,
            std::array<bool, geo::direction::count()>& is_direction_empty,
            std::shared_ptr<grid>& grid_ptr, const bool contains_multipole_neighbor) {
            // Check where we want to run this:
            bool avail = true;
            size_t device_id =
                stream_pool::get_next_device_id<hpx::cuda::experimental::cuda_executor,
                    pool_strategy>(opts().number_gpus);
            if (p2p_type != interaction_host_kernel_type::DEVICE_ONLY) {
                // Check where we want to run this:
                avail = stream_pool::interface_available<hpx::cuda::experimental::cuda_executor,
                    pool_strategy>(opts().max_gpu_executor_queue_length, device_id);
            }
#if defined(OCTOTIGER_HAVE_HIP)
            if (contains_multipole_neighbor) // TODO Add DEVICE_ONLY error/warning
              avail = false;
#endif
            if (!avail) {
                // Run CPU implementation
                monopole_interaction_interface::compute_interactions(monopoles, com_ptr, neighbors,
                    type, dx, is_direction_empty, grid_ptr, contains_multipole_neighbor);
            } else {
                constexpr size_t constant_stencil_size = (FULL_STENCIL_SIZE > 1331) ? 1 : FULL_STENCIL_SIZE;
                if constexpr (constant_stencil_size == 1) {
                    throw std::runtime_error("Stencil is too large (theta too small)"
                                       "Use KOKKOS_CUDA instead or recompile with larger minimal theta!");
                }
                // run on CUDA device
                cuda_launch_counter()++;

                // Pick device and stream
                stream_interface<hpx::cuda::experimental::cuda_executor, pool_strategy> executor{device_id};

                host_buffer_t<real> potential_expansions_SoA(NUMBER_POT_EXPANSIONS_SMALL);
#ifndef NDEBUG
                std::fill(potential_expansions_SoA.begin(), potential_expansions_SoA.end(),
                    std::numeric_limits<real>::signaling_NaN());
#endif
                cuda_monopole_buffer_t local_monopoles(ENTRIES);
                device_buffer_t<double> device_local_monopoles(ENTRIES, device_id);
                device_buffer_t<double> tmp_ergs(NUMBER_P2P_BLOCKS * NUMBER_POT_EXPANSIONS_SMALL, device_id);
                const size_t correction_values = contains_multipole_neighbor && type == RHO ? NUMBER_ANG_CORRECTIONS : 0;
                device_buffer_t<double> erg(NUMBER_POT_EXPANSIONS_SMALL + correction_values, device_id);

                // Move data into staging buffers
                update_input(monopoles, neighbors, type, local_monopoles, 
                    grid_ptr);

                hpx::apply(static_cast<hpx::cuda::experimental::cuda_executor>(executor),
                    cudaMemcpyAsync, device_local_monopoles.device_side_buffer,
                    local_monopoles.data(), local_monopoles_size, cudaMemcpyHostToDevice);

                // Launch kernel and queue copying of results
                dim3 const grid_spec(1, NUMBER_P2P_BLOCKS, INX);
                dim3 const threads_per_block(1, INX, INX);
                dim3 const grid_spec_sum(1, 1, INX);
#if defined(OCTOTIGER_HAVE_CUDA)
                void* args[] = {&(device_local_monopoles.device_side_buffer),
                    &(tmp_ergs.device_side_buffer), &theta, &dx};

                launch_p2p_cuda_kernel_post(executor, grid_spec, threads_per_block, args);
                void* args_sum[] = {&(tmp_ergs.device_side_buffer),
                    &(erg.device_side_buffer)};
                launch_sum_p2p_results_post(executor, grid_spec_sum, threads_per_block, args_sum);
#elif defined(OCTOTIGER_HAVE_HIP)
                hip_p2p_interactions_kernel_post(executor, grid_spec,
                  threads_per_block, device_local_monopoles.device_side_buffer, tmp_ergs.device_side_buffer, theta, dx);
                hip_sum_p2p_results_post(executor, grid_spec_sum,
                  threads_per_block, tmp_ergs.device_side_buffer, erg.device_side_buffer);
#endif

#ifndef OCTOTIGER_HAVE_HIP
                if (contains_multipole_neighbor) {
                    double* device_erg_corrs = erg.device_side_buffer + NUMBER_POT_EXPANSIONS_SMALL;
                    if (type == RHO)
                      hpx::apply(static_cast<hpx::cuda::experimental::cuda_executor>(executor),
                          cudaMemsetAsync, device_erg_corrs, 0,
                          (INNER_CELLS + SOA_PADDING) * 3 * sizeof(double));
                    device_buffer_t<double> center_of_masses_inner_cells((INNER_CELLS + SOA_PADDING) * 3, device_id);
                    hpx::apply(static_cast<hpx::cuda::experimental::cuda_executor>(executor),
                        cudaMemcpy2DAsync, center_of_masses_inner_cells.device_side_buffer,
                        (INNER_CELLS + SOA_PADDING) * sizeof(real), com_ptr[0]->data(),
                        INNER_CELLS * sizeof(real), INNER_CELLS * sizeof(real), 3, cudaMemcpyHostToDevice);

                    // Pack source planes and centers together for a single host-to-device transfer.
                    size_t values = 0;
                    for (const auto& dir : geo::direction::full_set()) {
                        const auto& neighbor = neighbors[dir];
                        if (neighbor.is_monopole || !neighbor.data.M) continue;
                        const auto shape = get_padding_real_size(dir);
                        values += shape.x * shape.y * shape.z * (neighbor.data.M->components() + NDIM);
                    }
                    host_buffer_t<double> host_slabs(values);
#ifndef NDEBUG
                    std::fill(host_slabs.begin(), host_slabs.end(), std::numeric_limits<double>::signaling_NaN());
#endif
                    device_buffer_t<double> device_slabs(values, device_id);
                    size_t offset = 0;
                    for (const auto& dir : geo::direction::full_set()) {
                        const auto& neighbor = neighbors[dir];
                        if (neighbor.is_monopole || !neighbor.data.M) continue;
                        const auto shape = get_padding_real_size(dir);
                        const size_t cells = shape.x * shape.y * shape.z;
                        const size_t planes = neighbor.data.M->components();
                        double* moments = host_slabs.data() + offset;
                        stage_p2m_neighbor(dir, neighbor, *grid_ptr, moments, moments + planes * cells,
                            cells, shape.z, shape.y * shape.z);
                        offset += (planes + NDIM) * cells;
                    }
                    hpx::apply(static_cast<executor_t>(executor), cudaMemcpyAsync,
                        device_slabs.device_side_buffer, host_slabs.data(), values * sizeof(double),
                        cudaMemcpyHostToDevice);

                    offset = 0;
                    for (const auto& dir : geo::direction::full_set()) {
                        const auto& neighbor = neighbors[dir];
                        if (neighbor.is_monopole || !neighbor.data.M) continue;
                        auto shape = get_padding_real_size(dir);
                        auto start = get_padding_start_indices(dir);
                        auto end = get_padding_end_indices(dir);
                        multiindex<> direction(dir[0], dir[1], dir[2]);
                        const auto first = [](int side) { return side == 1 ? INX - (STENCIL_MAX + 1) : 0; };
                        const auto last = [](int side) { return side == -1 ? STENCIL_MAX + 1 : INX; };
                        multiindex<> cells_start(first(dir[0]), first(dir[1]), first(dir[2]));
                        multiindex<> cells_end(last(dir[0]), last(dir[1]), last(dir[2]));
                        const size_t cells = shape.x * shape.y * shape.z;
                        const size_t planes = neighbor.data.M->components();
                        double* moments = device_slabs.device_side_buffer + offset;
                        run_p2m_kernel(type, planes == 16, theta, moments + planes * cells, moments,
                            center_of_masses_inner_cells.device_side_buffer, erg.device_side_buffer,
                            device_erg_corrs, executor, start, end, shape, direction,
                            cells_start, cells_end);
                        offset += (planes + NDIM) * cells;
                    }

                    // Handle results of both p2p and p2m kernels
                    // as they share their results buffers
                    if (type == RHO) {
                        hpx::apply(static_cast<hpx::cuda::experimental::cuda_executor>(executor),
                            cudaMemcpy2DAsync, grid_ptr->get_L_c().data(), INNER_CELLS * sizeof(real),
                            device_erg_corrs, (INNER_CELLS + SOA_PADDING) * sizeof(real),
                            INNER_CELLS * sizeof(real), 3,
                            cudaMemcpyDeviceToHost);
                    }
                    auto fut = hpx::async(
                        static_cast<hpx::cuda::experimental::cuda_executor>(executor),
                        cudaMemcpyAsync, potential_expansions_SoA.data(), erg.device_side_buffer,
                        potential_expansions_small_size, cudaMemcpyDeviceToHost);
                    fut.get();
                    store_fmm_results<true, 4>(grid_ptr->get_L(), potential_expansions_SoA.data(),
                        INNER_CELLS + SOA_PADDING);
                }
#endif

                // Handle results in case we did not need any p2m kernels or used the CPU p2m
                // kernels
                if (!contains_multipole_neighbor) {
                    auto fut = hpx::async(
                        static_cast<hpx::cuda::experimental::cuda_executor>(executor),
                        cudaMemcpyAsync, potential_expansions_SoA.data(), erg.device_side_buffer,
                        potential_expansions_small_size, cudaMemcpyDeviceToHost);
                    // Wait for stream to finish and allow thread to jump away in the meantime
                    fut.get();

                    store_fmm_results<true, 4>(grid_ptr->get_L(), potential_expansions_SoA.data(),
                        INNER_CELLS + SOA_PADDING);
                }
            }
        }

    }    // namespace monopole_interactions
}    // namespace fmm
}    // namespace octotiger
#endif
