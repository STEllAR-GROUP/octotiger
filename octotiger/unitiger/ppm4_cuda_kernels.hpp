// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include <cuda_runtime.h>
#include <cstddef>

namespace octotiger::ppm4::gpu {

constexpr int threads = 128;
constexpr int species_begin = 7;
constexpr int max_fields = OCTOTIGER_MAX_NUMBER_FIELDS;

enum class variant {baseline, directions, tiled, specialized};

struct layout {
    int n, nf;
    __host__ __device__ int pitch() const { return n+6; }
    __host__ __device__ int cells() const { return pitch()*pitch()*pitch(); }
    __host__ __device__ int inner() const { return (n+4)*(n+4)*(n+4); }
    __host__ __device__ int plane() const { return (n+2)*(n+2); }
    __host__ __device__ int rim_faces() const { return (n+1)*plane(); }
    __host__ __device__ int faces() const { return (n+1)*n*n; }
    __host__ __device__ int groups() const { return (faces()+threads-1)/threads; }
    __host__ __device__ int record() const { return 5+2*nf; } // speed, dim, x/y/z, UL, UR
    __host__ __device__ int input() const { return nf*cells()+3*pitch()+2; }
    __host__ __device__ int output() const { return 3*nf*faces()+record(); }
    // The non-opt-in shared-memory limit is at least 48 KiB on the supported
    // CUDA architectures. The CFL election uses a double and an int per lane.
    __host__ __device__ int tile_width() const {
        constexpr int available=48*1024-threads*(sizeof(double)+sizeof(int));
        const auto bytes=(3*std::size_t(nf)+2)*sizeof(double);
        for (int tile=8;tile>=1;tile/=2)
            if (bytes*(tile+2)*(tile+2)<=available) return tile;
        return 0;
    }
    __host__ __device__ int tiles_across() const {
        const int tile=tile_width();
        return tile ? (n+tile-1)/tile : 0;
    }
    __host__ __device__ int tile_groups() const { return (n+1)*tiles_across()*tiles_across(); }
    __host__ __device__ int parallel_averages() const { return (nf+1)*(inner()+12*plane()); }
    __host__ __device__ int work(variant choice) const {
        if (choice==variant::baseline || choice==variant::specialized) return work();
        // Cell transforms consume raw primitives completely before face work
        // starts, so the intermediate phases can share the same allocation.
        const int raw=(nf+1)*cells();
        const bool tiled=choice==variant::tiled && tile_width()!=0;
        const int faces_and_cfl=tiled ? 3*tile_groups()*(record()+1)
            : 3*((3*nf+2)*rim_faces()+groups()*record());
        return parallel_averages()+(raw>faces_and_cfl ? raw : faces_and_cfl);
    }
    __host__ __device__ int work() const {
        // Raw primitive conversions must survive all three normal sweeps for
        // the one-sided boundary closure. Directional traces reuse one slab.
        return (nf+1)*(cells()+inner()+4*plane()+2*rim_faces())+nf*rim_faces()+3*groups()*record();
    }
};

struct eos_config {
    double gamma, dual_switch, A, B, gas, radiation, tolerance, energy_floor;
    int iterations;
    double mu[max_fields-species_begin];
};

// EOS constants are fixed before launching a locality's first RK stage.
void initialize_eos(int device, const eos_config& eos, int species);
cudaError_t launch(layout b, int slices, const double* input, double* output,
    double* work, int* invalid, cudaStream_t stream);
cudaError_t launch(variant choice, layout b, int slices, const double* input, double* output,
    double* work, int* invalid, cudaStream_t stream);
} // namespace octotiger::ppm4::gpu
