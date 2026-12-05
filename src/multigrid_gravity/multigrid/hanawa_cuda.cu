// Batched native CUDA evaluation of the Hanawa-Mullen volume Poisson stencil.
#include "hanawa_kernel.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>

namespace octotiger::multigrid::detail {
namespace {
constexpr int n = OCTOTIGER_GRIDDIM, w = n + 4, cells = n * n * n, plane = n * n;
constexpr int packed = cells + 12 * plane, faces = (n + 1) * plane;
constexpr bool shared_tile = w * w * w * sizeof(double) <= 32 * 1024;

void checked(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
__host__ __device__ constexpr int wide_index(int i, int j, int k) {
    return i + 2 + w * ((j + 2) + w * (k + 2));
}
__host__ __device__ inline void halo_coordinates(int q, int& i, int& j, int& k) {
    const int tile = q / plane, axis = tile / 4, strip = tile % 4;
    const int normal = strip < 2 ? strip - 2 : n + strip - 2;
    const int u = q % n, v = (q / n) % n;
    i = axis == 0 ? normal : u;
    j = axis == 1 ? normal : axis == 0 ? u : v;
    k = axis == 2 ? normal : v;
}
[[maybe_unused]] __device__ inline double get(const double* a, int i, int j, int k) {
    if constexpr (shared_tile)
        return a[wide_index(i, j, k)];
    int axis, normal, u, v;
    if (i < 0 || i >= n) {
        axis = 0;
        normal = i;
        u = j;
        v = k;
    } else if (j < 0 || j >= n) {
        axis = 1;
        normal = j;
        u = i;
        v = k;
    } else if (k < 0 || k >= n) {
        axis = 2;
        normal = k;
        u = i;
        v = j;
    } else
        return a[i + n * (j + n * k)];
    const int strip = normal < 0 ? normal + 2 : normal - n + 2;
    return a[cells + (4 * axis + strip) * plane + u + n * v];
}
template <int axis> __device__ inline double neighbor(const double* a, int i, int j, int k, int d) {
    return get(a, i + (axis == 0 ? d : 0), j + (axis == 1 ? d : 0), k + (axis == 2 ? d : 0));
}
template <int axis> __device__ inline double second(const double* a, int i, int j, int k, double c) {
    return 16 * ((neighbor<axis>(a, i, j, k, 1) - c) + (neighbor<axis>(a, i, j, k, -1) - c)) -
           ((neighbor<axis>(a, i, j, k, 2) - c) + (neighbor<axis>(a, i, j, k, -2) - c));
}
template <int axis> __device__ inline double face(const double* a, int q) {
    constexpr int nx = n + (axis == 0), ny = n + (axis == 1);
    const int i = q % nx, j = (q / nx) % ny, k = q / (nx * ny);
    return (neighbor<axis>(a, i, j, k, 1) - neighbor<axis>(a, i, j, k, -2)) -
           15 * (get(a, i, j, k) - neighbor<axis>(a, i, j, k, -1));
}
template <bool Faces> __global__ void evaluate(const double* input, double* output) {
    const int b = blockIdx.x;
    const double* a = input + b * packed;
    extern __shared__ double tile[];
    if constexpr (shared_tile) {
        for (int q = threadIdx.x; q < cells; q += blockDim.x)
            tile[wide_index(q % n, (q / n) % n, q / plane)] = a[q];
        for (int q = threadIdx.x; q < 12 * plane; q += blockDim.x) {
            int i, j, k;
            halo_coordinates(q, i, j, k);
            tile[wide_index(i, j, k)] = a[cells + q];
        }
        __syncthreads();
        a = tile;
    }
    constexpr int count = Faces ? 3 * faces : cells;
    const double inv = input[gridDim.x * packed + b];
    const double scale = (Faces ? inv : inv * inv) / 12;
    for (int q = threadIdx.x + blockIdx.y * blockDim.x; q < count; q += blockDim.x * gridDim.y) {
        double value;
        if constexpr (Faces) {
            value = q < faces       ? face<0>(a, q)
                    : q < 2 * faces ? face<1>(a, q - faces)
                                    : face<2>(a, q - 2 * faces);
        } else {
            const int i = q % n, j = (q / n) % n, k = q / plane;
            const double c = get(a, i, j, k);
            value = second<0>(a, i, j, k, c) + second<1>(a, i, j, k, c) + second<2>(a, i, j, k, c);
        }
        output[b * count + q] = scale * value;
    }
}
void pack(const HanawaBlock& b, double* output) {
    for (int k = 0; k < n; ++k)
        for (int j = 0; j < n; ++j)
            std::copy_n(b.phi + wide_index(0, j, k), n, output + n * (j + n * k));
    for (int q = 0; q < 12 * plane; ++q) {
        int i, j, k;
        halo_coordinates(q, i, j, k);
        output[cells + q] = b.phi[wide_index(i, j, k)];
    }
}
#include "hanawa_cuda_pencils.cuh"

enum Kernel { automatic = -1, tiled, direct, shuffle, z_sweep };

Kernel preferred_kernel(int device, std::size_t blocks) {
    if constexpr (n != 8)
        return tiled;
    if (blocks == 1)
        return direct;
    int major, minor;
    checked(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (major == 8) {
        checked(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
        if (minor == 0)
            return direct;
    }
    return z_sweep;
}
#ifdef OCTOTIGER_MG_BENCHMARK
constexpr bool compare_kernels = true;
#else
constexpr bool compare_kernels = false;
#endif

template <bool Faces, Kernel kernel>
void launch(int size, const double* input, double* output, cudaStream_t stream) {
    constexpr int count = Faces ? 3 * faces : cells;
    constexpr int threads = 128;
    constexpr int sweep_threads = plane >= threads ? threads : (plane + 31) / 32 * 32;
    if constexpr (kernel == tiled) {
        const dim3 grid(size, shared_tile ? 1 : (count + 255) / 256);
        constexpr int shared = shared_tile ? w * w * w * sizeof(double) : 0;
        evaluate<Faces><<<grid, 256, shared, stream>>>(input, output);
    } else if constexpr (kernel == direct) {
        evaluate_direct<Faces><<<dim3(size, (count + threads - 1) / threads), threads, 0, stream>>>(input, output);
    } else if constexpr (kernel == shuffle) {
        evaluate_shuffle<Faces><<<dim3(size, (cells + threads - 1) / threads), threads, 0, stream>>>(input, output);
    } else {
        const dim3 grid(size, (plane + sweep_threads - 1) / sweep_threads, (n + sweep_depth - 1) / sweep_depth);
        evaluate_z_sweep<Faces><<<grid, sweep_threads, 0, stream>>>(input, output);
    }
    checked(cudaGetLastError());
}
void unpack(const HanawaBlock& b, const double* input, bool fluxes) {
    if (!fluxes) {
        std::copy_n(input, cells, b.fz);
        return;
    }
    for (int k = 0; k < n; ++k)
        for (int j = 0; j < n; ++j)
            std::copy_n(input + (n + 1) * (j + n * k), n + 1,
                        b.fx + 1 + (n + 2) * ((j + 1) + (n + 2) * (k + 1)));
    std::copy_n(input + faces, faces, b.fy);
    std::copy_n(input + 2 * faces, faces, b.fz);
}
struct Slot {
    cudaStream_t stream = nullptr;
    double *hi = nullptr, *ho = nullptr, *di = nullptr, *dout = nullptr;
    const HanawaBlock* blocks = nullptr;
    int active = 0;
    ~Slot() {
        if (stream)
            cudaStreamSynchronize(stream);
        if (di)
            cudaFree(di);
        if (dout)
            cudaFree(dout);
        if (hi)
            cudaFreeHost(hi);
        if (ho)
            cudaFreeHost(ho);
        if (stream)
            cudaStreamDestroy(stream);
    }
};
}

struct HanawaCuda::Impl {
    std::array<Slot, 2> slot;
    int capacity, count, device, variant;
    bool fluxes;
    Impl(std::size_t blocks, bool f, int rank, int v)
        : count(f ? 3 * faces : cells), variant(v), fluxes(f) {
        if (v < automatic || v > z_sweep)
            throw std::invalid_argument("Unknown Hanawa-Mullen CUDA kernel variant");
        int devices;
        checked(cudaGetDeviceCount(&devices));
        if (!devices)
            throw std::runtime_error("No CUDA devices available");
        device = rank % devices;
        checked(cudaSetDevice(device));
        if (v == automatic)
            variant = preferred_kernel(device, blocks);
        capacity = std::min<std::size_t>(blocks, std::max(1, 131072 / (packed + 1 + count)));
        for (int i = 0; i < (blocks > std::size_t(capacity) ? 2 : 1); ++i) {
            auto& s = slot[i];
            const std::size_t in_bytes = std::size_t(capacity) * (packed + 1) * sizeof(double);
            const std::size_t out_bytes = std::size_t(capacity) * count * sizeof(double);
            checked(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
            checked(cudaMallocHost(&s.hi, in_bytes));
            checked(cudaMallocHost(&s.ho, out_bytes));
            checked(cudaMalloc(&s.di, in_bytes));
            checked(cudaMalloc(&s.dout, out_bytes));
#ifndef NDEBUG
            const auto poison = std::numeric_limits<double>::signaling_NaN();
            std::fill_n(s.hi, in_bytes / sizeof(double), poison);
            std::fill_n(s.ho, out_bytes / sizeof(double), poison);
            checked(cudaMemcpy(s.di, s.hi, in_bytes, cudaMemcpyHostToDevice));
            checked(cudaMemcpy(s.dout, s.ho, out_bytes, cudaMemcpyHostToDevice));
#endif
        }
    }
    ~Impl() { cudaSetDevice(device); }
    void upload(Slot& s, const HanawaBlock* blocks, int size) const {
        auto fill = [&](auto pack_block) {
            for (int j = 0; j < size; ++j) {
                pack_block(blocks[j], s.hi + j * packed);
                s.hi[size * packed + j] = blocks[j].inverse_h;
            }
        };
        if constexpr (!compare_kernels && n == 8)
            fill(pack_pencils);
        else if constexpr (!compare_kernels)
            fill(pack);
        else if (variant == tiled)
            fill(pack);
        else
            fill(pack_pencils);
        checked(cudaMemcpyAsync(s.di, s.hi, std::size_t(size) * (packed + 1) * sizeof(double),
                                cudaMemcpyHostToDevice, s.stream));
    }
    template <bool Faces> void evaluate(Slot& s, int size) const {
        if constexpr (!compare_kernels && n != 8) {
            return launch<Faces, tiled>(size, s.di, s.dout, s.stream);
        } else {
            if constexpr (compare_kernels) {
                if (variant == tiled)
                    return launch<Faces, tiled>(size, s.di, s.dout, s.stream);
                if (variant == shuffle)
                    return launch<Faces, shuffle>(size, s.di, s.dout, s.stream);
            }
            if (variant == direct)
                return launch<Faces, direct>(size, s.di, s.dout, s.stream);
            launch<Faces, z_sweep>(size, s.di, s.dout, s.stream);
        }
    }
    void evaluate_batch(Slot& s, int size) const {
        if (fluxes)
            evaluate<true>(s, size);
        else
            evaluate<false>(s, size);
    }
    void finish(Slot& s) {
        if (!s.active)
            return;
        checked(cudaStreamSynchronize(s.stream));
        for (int j = 0; j < s.active; ++j)
            unpack(s.blocks[j], s.ho + j * count, fluxes);
        s.active = 0;
    }
};

HanawaCuda::HanawaCuda(std::size_t blocks, bool faces, int rank)
    : impl_(std::make_unique<Impl>(blocks, faces, rank, automatic)) {}
#ifdef OCTOTIGER_MG_BENCHMARK
HanawaCuda::HanawaCuda(std::size_t blocks, bool faces, int rank, int variant)
    : impl_(std::make_unique<Impl>(blocks, faces, rank, variant)) {}
#endif
HanawaCuda::~HanawaCuda() = default;
void HanawaCuda::apply(const HanawaBlock* blocks, std::size_t total) {
    auto& impl = *impl_;
    checked(cudaSetDevice(impl.device));
    for (std::size_t base = 0, batch = 0; base < total; base += impl.capacity, ++batch) {
        auto& s = impl.slot[batch % 2];
        impl.finish(s);
        const int size = std::min<std::size_t>(total - base, impl.capacity);
        impl.upload(s, blocks + base, size);
        impl.evaluate_batch(s, size);
        checked(cudaMemcpyAsync(s.ho, s.dout, std::size_t(size) * impl.count * sizeof(double),
                                cudaMemcpyDeviceToHost, s.stream));
        s.blocks = blocks + base;
        s.active = size;
    }
    for (auto& s : impl.slot)
        impl.finish(s);
}

#ifdef OCTOTIGER_MG_BENCHMARK
double HanawaCuda::benchmark_device(const HanawaBlock* blocks, std::size_t total, int repeats) {
    if (repeats < 1)
        throw std::invalid_argument("CUDA kernel benchmark needs at least one repetition");
    auto& impl = *impl_;
    checked(cudaSetDevice(impl.device));
    struct Event {
        cudaEvent_t id;
        Event() { checked(cudaEventCreate(&id)); }
        ~Event() { cudaEventDestroy(id); }
    } start, stop;
    double elapsed = 0.;
    auto& s = impl.slot.front();
    for (std::size_t base = 0; base < total; base += impl.capacity) {
        const int size = std::min<std::size_t>(total - base, impl.capacity);
        impl.upload(s, blocks + base, size);
        impl.evaluate_batch(s, size);
        checked(cudaEventRecord(start.id, s.stream));
        for (int iter = 0; iter < repeats; ++iter)
            impl.evaluate_batch(s, size);
        checked(cudaEventRecord(stop.id, s.stream));
        checked(cudaEventSynchronize(stop.id));
        float milliseconds;
        checked(cudaEventElapsedTime(&milliseconds, start.id, stop.id));
        elapsed += milliseconds;
    }
    return elapsed * 1.e-3 / repeats;
}
#endif
}
