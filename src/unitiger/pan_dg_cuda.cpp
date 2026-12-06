// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_dg_cuda.hpp"
#include "octotiger/unitiger/pan_dg_oe.hpp"
#include "octotiger/unitiger/pan_dg_wave.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>

namespace octotiger::pan_dg {
namespace {
constexpr int volume_nodes = nq * nq * nq;
constexpr int face_nodes = nq * nq;
constexpr int faces = 6;
constexpr int surface_nodes = faces * face_nodes;
constexpr int dofs = fields * modes;
constexpr int threads = 128;
static_assert(volume_nodes <= threads && surface_nodes <= threads && dofs <= threads);

// Both layouts follow their warp's varying index. Mode evaluation threads
// span quadrature points; weak projection threads span modal coefficients.
struct matrices {
    double volume[modes][volume_nodes];
    double trace[modes][surface_nodes];
    double grad[3][volume_nodes][modes];
    double lift[surface_nodes][modes];
};

matrices make_matrices() {
    matrices table;
    for (int m = 0; m < modes; ++m) {
        for (int q = 0; q < volume_nodes; ++q) {
            const int a = q / face_nodes, b = q / nq % nq, c = q % nq;
            const double x = node(a), y = node(b), z = node(c);
            const double w = 0.25 * inv_mass(m) * weight(a) * weight(b) * weight(c);
            table.volume[m][q] = basis(m, x, y, z);
            for (int d = 0; d < 3; ++d)
                table.grad[d][q][m] = w * derivative(m, d, x, y, z);
        }
        for (int q = 0; q < surface_nodes; ++q) {
            const int side = q / face_nodes, d = side / 2;
            const int a = q / nq % nq, b = q % nq;
            double xyz[3];
            xyz[d] = (side & 1) ? 1.0 : -1.0;
            xyz[(d + 1) % 3] = node(a);
            xyz[(d + 2) % 3] = node(b);
            const double phi = basis(m, xyz[0], xyz[1], xyz[2]);
            table.trace[m][q] = phi;
            // The 2/dx Jacobian and mean-normalized quadrature yield 1/(4 dx).
            table.lift[q][m] = -xyz[d] * phi * inv_mass(m) * weight(a) * weight(b) * 0.25;
        }
    }
    return table;
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct release {
    void operator()(void* p) const { cudaFree(p); }
};

template<class T>
std::unique_ptr<T, release> allocate(std::size_t count) {
    T* ptr;
    check(cudaMalloc(&ptr, count * sizeof(T)));
    return std::unique_ptr<T, release>(ptr);
}

#ifndef NDEBUG
__global__ void poison(double* data, std::size_t elements) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < elements;
         i += std::size_t(gridDim.x) * blockDim.x)
        data[i] = __longlong_as_double(0x7ff0000000000001LL);
}
#endif

// The transfer endpoints use the CPU's field-major ordering. The stage
// kernel consumes contiguous sets of 100 coefficients per Cartesian cell.
template<bool to_cell_major>
__global__ void transpose(const double* in, double* out, int cells) {
    __shared__ double tile[32][33];
    const int tile_x = to_cell_major ? blockIdx.x : blockIdx.y;
    const int tile_y = to_cell_major ? blockIdx.y : blockIdx.x;
    const int x = tile_x * 32 + threadIdx.x;
    const int y = tile_y * 32 + threadIdx.y;
    const int width = to_cell_major ? cells : dofs;
    const int height = to_cell_major ? dofs : cells;
    for (int k = 0; k < 32; k += 8)
        if (x < width && y+k < height) tile[threadIdx.y+k][threadIdx.x] = in[std::size_t(y+k)*width+x];
    __syncthreads();
    const int tx = tile_y * 32 + threadIdx.x;
    const int ty = tile_x * 32 + threadIdx.y;
    for (int k = 0; k < 32; k += 8)
        if (tx < height && ty+k < width) out[std::size_t(ty+k)*height+tx] = tile[threadIdx.x][threadIdx.y+k];
}

struct stage_workspace {
    double coeff[faces+1][dofs];
    double volume_flux[3][fields][volume_nodes];
    double face_flux[fields][surface_nodes];
};

// One block owns a cell. Its quadrature fluxes and the seven modal expansions
// live in shared memory for the stage. Re-evaluating a common flux from the
// same ordered traces on both sides avoids a mesh-sized face-flux buffer.
template<int stage, bool analytic>
__global__ void rk_stage(const double* state, const double* initial, double* next,
    const matrices* __restrict__ table, int n, double dx, double gamma, double dt, double time) {
    __shared__ stage_workspace s;
    const int cell = blockIdx.x, tid = threadIdx.x;
    const int position[3] = {cell / (n*n), cell / n % n, cell % n};
    if (tid < dofs) {
        s.coeff[0][tid] = state[std::size_t(cell) * dofs + tid];
        for (int side = 0; side < faces; ++side) {
            const int d = side / 2;
            const int sign = side & 1 ? 1 : -1;
            int shift = sign;
            const bool outside = position[d]+sign < 0 || position[d]+sign == n;
            if (outside) {
                if (analytic) continue;
                shift = sign*(1-n);
            }
            const int stride = d == 0 ? n*n : d == 1 ? n : 1;
            const int neighbor = cell + shift*stride;
            s.coeff[side+1][tid] = state[std::size_t(neighbor) * dofs + tid];
        }
    }
    __syncthreads();

    if (tid < volume_nodes) {
        double u[fields] = {};
        for (int m = 0; m < modes; ++m) {
            const double phi = table->volume[m][tid];
            #pragma unroll
            for (int f = 0; f < fields; ++f) u[f] += phi * s.coeff[0][f*modes+m];
        }
        #pragma unroll
        for (int d = 0; d < 3; ++d) {
            double physical[fields];
            flux(u, d, gamma, physical);
            #pragma unroll
            for (int f = 0; f < fields; ++f) s.volume_flux[d][f][tid] = physical[f];
        }
    }
    if (tid < surface_nodes) {
        const int side = tid / face_nodes, d = side / 2;
        const bool high = (side & 1) != 0;
        const int opposite_q = tid ^ face_nodes;
        const bool exterior = analytic && position[d] == (high ? n-1 : 0);
        double inside[fields] = {}, outside[fields] = {};
        for (int m = 0; m < modes; ++m) {
            const double phi = table->trace[m][tid];
            #pragma unroll
            for (int f = 0; f < fields; ++f) inside[f] += phi * s.coeff[0][f*modes+m];
            if (!exterior) {
                const double other = table->trace[m][opposite_q];
                #pragma unroll
                for (int f = 0; f < fields; ++f) outside[f] += other * s.coeff[side+1][f*modes+m];
            }
        }
        if (exterior) {
            double xi[3];
            xi[d] = high ? 1.0 : -1.0;
            xi[(d+1)%3] = node(tid / nq % nq);
            xi[(d+2)%3] = node(tid % nq);
            double xyz[3];
            for (int a = 0; a < 3; ++a) xyz[a] = -1.0 + (position[a]+0.5*(1.0+xi[a]))*dx;
            wave_state(xyz[0], xyz[1], xyz[2], time, gamma, outside);
        }
        double interface_flux[fields];
        hllc(high ? inside : outside, high ? outside : inside, d, gamma, interface_flux);
        #pragma unroll
        for (int f = 0; f < fields; ++f) s.face_flux[f][tid] = interface_flux[f];
    }
    __syncthreads();

    if (tid < dofs) {
        const int f = tid / modes, m = tid % modes;
        double residual = 0.0;
        for (int d = 0; d < 3; ++d) {
            if (degree(m,d) > 0) {
                for (int q = 0; q < volume_nodes; ++q)
                    residual += table->grad[d][q][m] * s.volume_flux[d][f][q];
            }
        }
        for (int q = 0; q < surface_nodes; ++q)
            residual += table->lift[q][m] * s.face_flux[f][q];
        const std::size_t index = std::size_t(cell) * dofs + tid;
        const double updated = s.coeff[0][tid] + (dt / dx) * residual;
        if (stage == 1) next[index] = updated;
        if (stage == 2) next[index] = 0.75 * initial[index] + 0.25 * updated;
        if (stage == 3) next[index] = (1.0/3.0) * initial[index] + (2.0/3.0) * updated;
    }
}

#include "pan_dg_cuda_oe.cuh"

template<bool analytic>
void integrate(double* base, double* first, double* second, const matrices* table,
    int n, double dx, double gamma, double dt, int steps, int* invalid) {
    const int cells = n*n*n;
    for (int i = 0; i < steps; ++i) {
        const double time = i*dt;
        rk_stage<1,analytic><<<cells,threads>>>(base,base,first,table,n,dx,gamma,dt,time);
        if (invalid) periodic_oe(first,second,table,n,dx,gamma,dt,invalid);
        rk_stage<2,analytic><<<cells,threads>>>(first,base,second,table,n,dx,gamma,dt,time+dt);
        if (invalid) periodic_oe(second,first,table,n,dx,gamma,dt,invalid);
        rk_stage<3,analytic><<<cells,threads>>>(second,base,base,table,n,dx,gamma,dt,time+0.5*dt);
        if (invalid) periodic_oe(base,first,table,n,dx,gamma,dt,invalid);
    }
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
}
void ensure_admissible(const int* invalid) {
    if (!invalid) return;
    int failed;
    check(cudaMemcpy(&failed,invalid,sizeof(int),cudaMemcpyDeviceToHost));
    if (failed) throw std::domain_error("Pan DG CUDA encountered an inadmissible cell average or nonfinite polynomial");
}
} // namespace

double advance_cuda(double* host_state, int n, double dx, double gamma, double dt, int steps, bool analytic, bool oe) {
    if (!host_state || n <= 0 || n > std::numeric_limits<int>::max()/n/n || !(dx > 0.0) || !(dt > 0.0)
        || !(gamma > 1.0) || !std::isfinite(dx+dt+gamma) || steps < 1
        || (analytic && (oe || !wave_domain(n,dx))))
        throw std::invalid_argument("Invalid Pan DG CUDA evolution parameters");
    const int cells = n*n*n;
    const std::size_t elements = std::size_t(cells)*dofs;
    auto base = allocate<double>(elements);
    auto first = allocate<double>(elements);
    auto second = allocate<double>(elements);
    auto table = allocate<matrices>(1);
    const auto host_table = make_matrices();
    check(cudaMemcpy(table.get(), &host_table, sizeof(matrices), cudaMemcpyHostToDevice));
    std::unique_ptr<int, release> invalid;
    if (oe) {
        invalid=allocate<int>(1);
#ifndef NDEBUG
        check(cudaMemset(invalid.get(),0xff,sizeof(int)));
#endif
        check(cudaMemset(invalid.get(),0,sizeof(int)));
    }
#ifndef NDEBUG
    poison<<<256,threads>>>(first.get(),elements);
    poison<<<256,threads>>>(base.get(),elements);
    poison<<<256,threads>>>(second.get(),elements);
#endif
    check(cudaMemcpy(first.get(),host_state,elements*sizeof(double),cudaMemcpyHostToDevice));
    const dim3 tile(32,8);
    const dim3 tiles((cells+31)/32,(dofs+31)/32);
    transpose<true><<<tiles,tile>>>(first.get(),base.get(),cells);
    if (invalid) preserve_positivity<<<cells,threads>>>(base.get(),table.get(),gamma,invalid.get());
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    ensure_admissible(invalid.get());
    const auto start = std::chrono::steady_clock::now();
    if (analytic) integrate<true>(base.get(),first.get(),second.get(),table.get(),n,dx,gamma,dt,steps,invalid.get());
    else integrate<false>(base.get(),first.get(),second.get(),table.get(),n,dx,gamma,dt,steps,invalid.get());
    const auto stop = std::chrono::steady_clock::now();
    ensure_admissible(invalid.get());
    transpose<false><<<tiles,tile>>>(base.get(),first.get(),cells);
    check(cudaGetLastError());
    check(cudaMemcpy(host_state,first.get(),elements*sizeof(double),cudaMemcpyDeviceToHost));
    return std::chrono::duration<double>(stop-start).count();
}
} // namespace octotiger::pan_dg
