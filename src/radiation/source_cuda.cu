// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/radiation/cuda_buffer.hpp"
#define OCTOTIGER_M1_SOURCE_DEVICE
#include "octotiger/radiation/source_solve.hpp"
#undef OCTOTIGER_M1_SOURCE_DEVICE

namespace octotiger::radiation::source {
namespace {
constexpr int cells = RADIATION_INX * RADIATION_INX * RADIATION_INX;

__global__ void exchange(double* data, constants pc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    double a[inputs];
#pragma unroll
    for (int f = 0; f < inputs; ++f) a[f] = data[f * cells + i];
    a[heat] /= a[rhoc2];
    trial<double> y;
    data[i] = solve(a, pc, y);
#pragma unroll
    for (int d = 0; d < 3; ++d) data[(new_fx + d) * cells + i] = y.F[d];
    data[new_heat * cells + i] = y.internal;
    data[scale * cells + i] = y.limiter;
}
} // namespace

cuda_packet prepare_cuda() {
    auto& buffer = cuda_workspace(cells * inputs);
    return {buffer.host(), &buffer};
}

void solve_cuda(cuda_packet packet, constants pc) {
    auto& buffer = *packet.workspace;
    buffer.upload(cells * inputs);
    constexpr int threads = 64;
    exchange<<<(cells + threads - 1) / threads, threads, 0, buffer.stream()>>>(buffer.device(), pc);
    cuda_check(cudaGetLastError(), "implicit source");
    buffer.download(cells * outputs);
}
} // namespace octotiger::radiation::source
