#include "octotiger/unitiger/pan_nodes.hpp"
// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_dg_cuda.hpp"
#include "octotiger/unitiger/pan_dg_oe.hpp"
#include "octotiger/unitiger/pan_dg_wave.hpp"

#include <cuda_runtime.h>
#include "pan_periodic_time_cuda.cuh"
#include "octotiger/unitiger/pan_linear.hpp"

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
struct sample_matrices {
    double volume[modes][volume_nodes];
    double trace[modes][surface_nodes];
};
struct matrices : sample_matrices {
    node_rule rule;
    double grad[3][volume_nodes][modes];
    double lift[surface_nodes][modes];
};

matrices make_matrices(node_rule rule) {
    matrices table;
    table.rule=rule;
    for (int m = 0; m < modes; ++m) {
        for (int q = 0; q < volume_nodes; ++q) {
            const int a = q / face_nodes, b = q / nq % nq, c = q % nq;
            const double x = node(a,rule), y = node(b,rule), z = node(c,rule);
            const double w = 0.25 * inv_mass(m) * weight(a,rule) * weight(b,rule) * weight(c,rule);
            table.volume[m][q] = basis(m, x, y, z);
            for (int d = 0; d < 3; ++d)
                table.grad[d][q][m] = w * derivative(m, d, x, y, z);
        }
        for (int q = 0; q < surface_nodes; ++q) {
            const int side = q / face_nodes, d = side / 2;
            const int a = q / nq % nq, b = q % nq;
            double xyz[3];
            xyz[d] = (side & 1) ? 1.0 : -1.0;
            xyz[(d + 1) % 3] = node(a,rule);
            xyz[(d + 2) % 3] = node(b,rule);
            const double phi = basis(m, xyz[0], xyz[1], xyz[2]);
            table.trace[m][q] = phi;
            // The 2/dx Jacobian and mean-normalized quadrature yield 1/(4 dx).
            table.lift[q][m] = -xyz[d] * phi * inv_mass(m) * weight(a,rule) * weight(b,rule) * 0.25;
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
template<bool analytic>
__global__ void hydro_rhs(const double* state,double* output,
    const matrices* __restrict__ table, int n, double dx, double gamma, double time) {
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
            xi[(d+1)%3] = node(tid / nq % nq,table->rule);
            xi[(d+2)%3] = node(tid % nq,table->rule);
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
        output[index]=residual/dx;
    }
}

__device__ const sample_matrices sensor_table=[]() constexpr {
    sample_matrices out{};
    for (int m=0;m<modes;++m) {
        for (int q=0;q<volume_nodes;++q)
            out.volume[m][q]=basis(m,node(q/(nq*nq)),node(q/nq%nq),node(q%nq));
        for (int q=0;q<surface_nodes;++q) {
            double x[3]{};
            const int side=q/(nq*nq),d=side/2;
            x[d]=side%2 ? 1. : -1.;
            x[(d+1)%3]=node(q/nq%nq); x[(d+2)%3]=node(q%nq);
            out.trace[m][q]=basis(m,x[0],x[1],x[2]);
        }
    }
    return out;
}();
#include "pan_dg_cuda_oe.cuh"

// Pack only the perturbation into the layout consumed by the existing
// high-order face jump sensor. The evolved total energy stays in SoA layout.
__global__ void make_perturbation(const double* state,const double* rho_eq,const double* total_eq,
        double* perturb,int cells) {
    const int c=blockIdx.x,dof=threadIdx.x;
    if (dof<dofs) {
        const auto i=std::size_t(dof)*cells+c;
        const double ref=dof<modes && rho_eq ? rho_eq[i] : dof>=4*modes && total_eq ? total_eq[i-4*std::size_t(modes)*cells] : 0.;
        perturb[std::size_t(c)*dofs+dof]=state[i]-ref;
    }
}

__global__ void physical_means(const double* state,const double* gas,double* means,int cells) {
    __shared__ double shared[threads];
    const auto* field=blockIdx.x==4 ? gas : state+std::size_t(blockIdx.x)*modes*cells;
    double sum=0;
    for (int c=threadIdx.x;c<cells;c+=threads) sum+=field[c]-field[0];
    sum=reduce<false>(sum,shared);
    if (!threadIdx.x) means[blockIdx.x]=field[0]+sum/cells;
}

__global__ void gravity_damp(double* state,const double* gas,const double* perturb,
        const double* scores,int n,double gamma,double dt_dx) {
    __shared__ double rates[4],factors[4];
    const int c=blockIdx.x,t=threadIdx.x;
    const auto cells=std::size_t(n)*n*n, length=modes*cells;
    if (t<4) {
        double mean[]={state[c],state[length+c],state[2*length+c],state[3*length+c],gas[c]};
        const double inv=1./mean[0],cs=::sqrt(gamma*pressure(mean,inv,gamma)*inv);
        double rate=0;
        for (int d=0;d<3;++d) {
            const int adj=adjacent(c,n,d,-1);
            rate+=(::fabs(mean[d+1]*inv)+cs)*(scores[(std::size_t(adj)*3+d)*4+t]
                +scores[(std::size_t(c)*3+d)*4+t]);
        }
        rates[t]=rate;
    }
    __syncthreads();
    if (t>0 && t<4) {
        double sum=rates[0];
        for (int j=1;j<=t;++j) sum+=rates[j];
        factors[t]=::expm1(-dt_dx*sum);
    }
    __syncthreads();
    if (t<dofs && t%modes) {
        int m=t%modes,order=m<4 ? 1 : m<10 ? 2 : 3;
        state[t*cells+c]+=factors[order]*perturb[std::size_t(c)*dofs+t];
    }
}

// Used only by the device-resident sensor. All basis values use the original
// Legendre polynomial and the face jump definition of Pan et al. section 3.6.

void ensure_admissible(const int* invalid) {
    if (!invalid) return;
    int failed;
    check(cudaMemcpy(&failed,invalid,sizeof(int),cudaMemcpyDeviceToHost));
    if (failed) throw std::domain_error("Pan DG CUDA encountered an inadmissible cell average or nonfinite polynomial");
}
} // namespace

void gravity_oe_cuda(double* state,const double* gas,const double* rho_eq,const double* total_eq,
        double* perturb,double* workspace,int n,double dx,double gamma,double dt) {
    const int cells=n*n*n,groups=std::min(cells,threads);
    double* partials=workspace+std::size_t(12)*cells;
    double* means=partials+fields*groups;
    double* scale=means+fields;
    double* physical=scale+fields;
    const dim3 grid(groups,fields);
    make_perturbation<<<cells,threads>>>(state,rho_eq,total_eq,perturb,cells);
    physical_means<<<fields,threads>>>(state,gas,physical,cells);
    sensor_partials<false><<<grid,threads>>>(perturb,nullptr,cells,means,partials);
    finish_scale<false><<<fields,threads>>>(perturb,cells,groups,partials,means,means,gamma);
    sensor_partials<true><<<grid,threads>>>(perturb,nullptr,cells,means,partials);
    finish_scale<true><<<fields,threads>>>(perturb,cells,groups,partials,means,scale,gamma,physical);
    interface_sensor<<<dim3(cells,3),threads>>>(perturb,n,scale,workspace);
    gravity_damp<<<cells,threads>>>(state,gas,perturb,workspace,n,gamma,dt/dx);
    check(cudaGetLastError());
}

double advance_cuda(double* host_state, int n, double dx, double gamma, double dt, int steps, bool analytic, bool oe) {
    evolution_options options;
    options.limiter=oe ? modal_limiter::oe : modal_limiter::none;
    return advance_cuda(host_state,n,dx,gamma,dt,steps,analytic,options);
}

double advance_cuda(double* host_state,int n,double dx,double gamma,double dt,int steps,
        bool analytic,const evolution_options& options) {
    const bool limited=options.limiter!=modal_limiter::none;
    if (!host_state || n <= 0 || n > std::numeric_limits<int>::max()/n/n || !(dx > 0.0) || !(dt > 0.0)
        || !(gamma > 1.0) || !std::isfinite(dx+dt+gamma) || steps < 1
        || (analytic && (limited || !wave_domain(n,dx))))
        throw std::invalid_argument("Invalid Pan DG CUDA evolution parameters");
    if (options.fallback!=fv_fallback::off)
        return advance_fv_euler_cuda(host_state,n,dx,gamma,dt,steps,analytic,options);
    const int cells = n*n*n;
    const std::size_t elements = std::size_t(cells)*dofs;
    auto base = allocate<double>(elements);
    auto first = allocate<double>(elements);
    auto second = allocate<double>(elements);
    auto table = allocate<matrices>(1);
    const auto host_table = make_matrices(options.nodes);
    check(cudaMemcpy(table.get(), &host_table, sizeof(matrices), cudaMemcpyHostToDevice));
    std::unique_ptr<int, release> invalid;
    if (limited) {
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
    auto map=[](std::size_t count,auto operation) {
        apply_time_operation<<<(count+255)/256,256>>>(count,operation);
    };
    auto copy=[](double* dst,const double* src,std::size_t count) {
        check(cudaMemcpyAsync(dst,src,count*sizeof(double),cudaMemcpyDeviceToDevice));
    };
    auto extra=[](std::size_t count) {
        auto ptr=allocate<double>(count);
#ifndef NDEBUG
        poison<<<256,threads>>>(ptr.get(),count);
#endif
        return ptr;
    };
    auto evaluate=[&](const double* u,double* rhs,double time) {
        if (analytic) hydro_rhs<true><<<cells,threads>>>(u,rhs,table.get(),n,dx,gamma,time);
        else hydro_rhs<false><<<cells,threads>>>(u,rhs,table.get(),n,dx,gamma,time);
    };
    auto limit=[&](double* u,double* scratch,bool predictor) {
        if (!limited) return;
        if (predictor) preserve_positivity<<<cells,threads>>>(u,table.get(),gamma,invalid.get());
        else if (options.limiter==modal_limiter::oe)
            periodic_oe(u,scratch,table.get(),n,dx,gamma,dt,invalid.get());
        else {
            limit_linear_periodic_cuda(u,scratch,n,gamma,true,invalid.get());
            preserve_positivity<<<cells,threads>>>(u,table.get(),gamma,invalid.get());
        }
    };
    periodic_time_steps(base.get(),first.get(),second.get(),elements,dt,steps,options.integrator,
        extra,map,copy,evaluate,limit);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    const auto stop = std::chrono::steady_clock::now();
    ensure_admissible(invalid.get());
    transpose<false><<<tiles,tile>>>(base.get(),first.get(),cells);
    check(cudaGetLastError());
    check(cudaMemcpy(host_state,first.get(),elements*sizeof(double),cudaMemcpyDeviceToHost));
    return std::chrono::duration<double>(stop-start).count();
}
} // namespace octotiger::pan_dg
