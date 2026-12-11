// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/unitiger/pan_periodic_time.hpp"
#include <cuda_runtime.h>

namespace octotiger::pan_dg {
template<class Operation>
__global__ void apply_time_operation(std::size_t n,Operation run) {
    const auto i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i<n) run(i);
}
}
