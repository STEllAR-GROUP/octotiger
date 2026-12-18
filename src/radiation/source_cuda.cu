// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/radiation/cuda_buffer.hpp"
#define OCTOTIGER_M1_SOURCE_DEVICE
#include "octotiger/radiation/source_solve.hpp"
#undef OCTOTIGER_M1_SOURCE_DEVICE

namespace octotiger::radiation::source {
namespace {
constexpr int cells = RADIATION_INX * RADIATION_INX * RADIATION_INX;

__global__ void exchange(double* data, int stride, constants pc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stride) return;
    double a[inputs];
#pragma unroll
    for (int f = 0; f < inputs; ++f) a[f] = data[f * stride + i];
    a[heat] /= a[rhoc2];
    trial<double> y;
    data[i] = solve(a, pc, y);
#pragma unroll
    for (int d = 0; d < 3; ++d) data[(new_fx + d) * stride + i] = y.F[d];
    data[new_heat * stride + i] = y.internal;
}
} // namespace

cuda_packet prepare_cuda(int count, int driver) {
    if (count < 1 || count > cuda_source_limit || driver < -1 || driver >= 2)
        throw std::invalid_argument("Invalid M1 source batch");
    const int stride = count * cells;
    const int size = stride * inputs;
    if (driver < 0) {
        auto& buffer = cuda_workspace(size);
        return {buffer.host(), &buffer, stride};
    }
    // The queue leases a slot across both host loops and the GPU work.
    static cuda_buffer slots[2];
    auto& buffer = slots[driver];
    buffer.reserve(size, size);
    return {buffer.host(), &buffer, stride};
}

void solve_cuda(cuda_packet packet, constants pc) {
    auto& buffer = *packet.workspace;
    const int n = packet.stride;
    buffer.upload(n * inputs);
    constexpr int threads = 64;
    exchange<<<(n + threads - 1) / threads, threads, 0, buffer.stream()>>>(buffer.device(), n, pc);
    cuda_check(cudaGetLastError(), "implicit source");
    buffer.download(n * outputs);
}
} // namespace octotiger::radiation::source
