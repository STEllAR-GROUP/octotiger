// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include <cuda_runtime.h>
#include <cstddef>

namespace octotiger::ppm4::gpu {

constexpr int threads = 128;
constexpr int max_fields = OCTOTIGER_MAX_NUMBER_FIELDS;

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
    __host__ __device__ int work() const {
        // Raw primitive conversions must survive all three normal sweeps for
        // the one-sided boundary closure. Directional traces reuse one slab.
        return (nf+1)*(cells()+inner()+4*plane()+2*rim_faces())+nf*rim_faces()+3*groups()*record();
    }
};

struct eos_config {
    double gamma, dual_switch, A, B, gas, radiation, tolerance, energy_floor;
    int iterations;
    double mu[max_fields-10];
};

// EOS constants are fixed before launching a locality's first RK stage.
void initialize_eos(int device, const eos_config& eos, int species);
cudaError_t launch(layout b, int slices, const double* input, double* output,
    double* work, int* invalid, cudaStream_t stream);
} // namespace octotiger::ppm4::gpu
