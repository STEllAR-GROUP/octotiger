// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace octotiger::radiation {

namespace cuda_detail {
// CUDA's current device belongs to the host thread. Switch only during
// allocation, execution and teardown, leaving other GPU backends unchanged.
inline thread_local int previous_device = -1;

inline cudaError_t restore_device() noexcept {
    const int previous = previous_device;
    previous_device = -1;
    return previous < 0 ? cudaSuccess : cudaSetDevice(previous);
}
} // namespace cuda_detail

inline void cuda_check(cudaError_t code, const char* operation) {
    if (code != cudaSuccess) {
        // This also covers kernel launch errors between upload and download.
        cuda_detail::restore_device();
        throw std::runtime_error(std::string("M1 CUDA ") + operation + ": " + cudaGetErrorString(code));
    }
}

// Never suspend between upload() and download(), or while borrowing a
// thread-local workspace. A queue slot can span HPX tasks outside that
// interval because it is reserved for one batch until writeback finishes.
// Stream ordering permits the same pinned slab to stage input and output.
class cuda_buffer {
    cudaStream_t stream_ = nullptr;
    double* host_ = nullptr;
    double* device_ = nullptr;
    std::size_t host_size_ = 0, device_size_ = 0;
    bool pending_ = false;
    const int owner_ = assign_device();

    // This inline member's statics are shared by transport and source.
    // CUDA enumerates only visible devices, in CUDA_VISIBLE_DEVICES order.
    // The thread-local workspace takes one ticket per worker, never per block.
    static int assign_device() {
        static const int count = [] {
            int n;
            cuda_check(cudaGetDeviceCount(&n), "count devices");
            if (n == 0) throw std::runtime_error("M1 CUDA has no visible devices");
            return n;
        }();
        static std::atomic<unsigned> next{0};
        return count == 1 ? 0 : int(next.fetch_add(1, std::memory_order_relaxed) % count);
    }

    cudaError_t select_device() const noexcept {
        assert(cuda_detail::previous_device == -1);
        int current;
        const auto status = cudaGetDevice(&current);
        if (status != cudaSuccess || current == owner_) return status;
        const auto switched = cudaSetDevice(owner_);
        if (switched == cudaSuccess) cuda_detail::previous_device = current;
        return switched;
    }

public:
    cuda_buffer() = default;
    cuda_buffer(const cuda_buffer&) = delete;
    cuda_buffer& operator=(const cuda_buffer&) = delete;
    ~cuda_buffer() {
        if (!stream_ || select_device() != cudaSuccess) return;
        if (pending_) cudaStreamSynchronize(stream_);
        cudaStreamDestroy(stream_);
        if (device_) cudaFree(device_);
        if (host_) cudaFreeHost(host_);
        cuda_detail::restore_device();
    }

    double* host() const { return host_; }
    double* device() const { return device_; }
    cudaStream_t stream() const { return stream_; }

    void reserve(std::size_t device_size, std::size_t host_size) {
        if (stream_ && !pending_ && host_size <= host_size_ && device_size <= device_size_) return;
        cuda_check(select_device(), "select device for allocation");
        if (!stream_) {
            cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "create stream");
        }
        // If a previous launch threw after upload, retire any pending
        // accesses to the pinned slab before handing it back to the caller.
        if (pending_) {
            cuda_check(cudaStreamSynchronize(stream_), "finish previous launch");
            pending_ = false;
        }
        if (host_size > host_size_) {
            if (host_) cuda_check(cudaFreeHost(host_), "free pinned memory");
            host_ = nullptr;
            host_size_ = 0;
            cuda_check(cudaMallocHost(&host_, host_size * sizeof(double)), "allocate pinned memory");
            host_size_ = host_size;
#ifndef NDEBUG
            std::fill_n(host_, host_size_, std::numeric_limits<double>::signaling_NaN());
#endif
        }
        if (device_size > device_size_) {
            if (device_) cuda_check(cudaFree(device_), "free device memory");
            device_ = nullptr;
            device_size_ = 0;
            cuda_check(cudaMalloc(&device_, device_size * sizeof(double)), "allocate device memory");
            device_size_ = device_size;
#ifndef NDEBUG
            std::fill_n(host_, host_size_, std::numeric_limits<double>::signaling_NaN());
            for (std::size_t i = 0; i < device_size_; i += host_size_)
                cuda_check(cudaMemcpy(device_ + i, host_, std::min(host_size_, device_size_ - i) *
                    sizeof(double), cudaMemcpyHostToDevice), "initialize device memory");
#endif
        }
        cuda_check(cuda_detail::restore_device(), "restore device after allocation");
    }

    void upload(std::size_t count) {
        assert(count <= host_size_ && count <= device_size_);
        cuda_check(select_device(), "select device for launch");
        cuda_check(cudaMemcpyAsync(device_, host_, count * sizeof(double), cudaMemcpyHostToDevice,
            stream_), "upload");
        pending_ = true;
    }

    void download(std::size_t count, std::size_t offset = 0) {
        assert(count <= host_size_ && count + offset <= device_size_);
        cuda_check(cudaMemcpyAsync(host_, device_ + offset, count * sizeof(double),
            cudaMemcpyDeviceToHost, stream_), "download");
        cuda_check(cudaStreamSynchronize(stream_), "finish launch");
        pending_ = false;
        cuda_check(cuda_detail::restore_device(), "restore device after launch");
    }
};

// Sizes and offsets are in doubles. Both radiation kernels share this
// per-worker allocation, growing only to the larger of their requirements.
inline cuda_buffer& cuda_workspace(std::size_t device_size, std::size_t host_size = 0) {
    static thread_local cuda_buffer buffer;
    buffer.reserve(device_size, host_size ? host_size : device_size);
    return buffer;
}

} // namespace octotiger::radiation
