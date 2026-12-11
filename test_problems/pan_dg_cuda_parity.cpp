// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_dg.hpp"
#include "octotiger/unitiger/pan_dg_cuda.hpp"

#include <cuda_runtime_api.h>
#include <cmath>
#include <cstdio>

int main() {
    int devices=0;
    const auto status=cudaGetDeviceCount(&devices);
    if (status==cudaErrorNoDevice || status==cudaErrorInsufficientDriver ||
        (status==cudaSuccess && devices==0)) return 77;
    if (status!=cudaSuccess) {
        std::fprintf(stderr,"%s\n",cudaGetErrorString(status));
        return 1;
    }

    using namespace octotiger::pan_dg;
    constexpr int n=3, cells=n*n*n, count=cells*fields*modes;
    auto input=allocate_field(count);
    auto simd=allocate_field(count), cuda=allocate_field(count);
    auto periodic=allocate_field(count);
    // Unequal velocities, nonseparable modal perturbations and an odd period
    // exercise both sides of all three faces and incomplete transpose tiles.
    constexpr double uniform[fields]={1.0,0.27,-0.16,0.05,2.6};
    for (int f=0; f<fields; ++f) for (int m=0; m<modes; ++m)
        for (int c=0; c<cells; ++c) {
            const double w=std::sin(0.13*(f*modes+m+3)*(c+2));
            input[(f*modes+m)*cells+c]=m==0 ? uniform[f]+0.09*w : 0.003*w;
        }
    for (int option=0; option<9; ++option) {
        const bool analytic=option==1, oe=option>=2;
        // A positive mean with negative energy at one face must be limited
        // before the first Riemann solve.
        if (option==3) input[(4*modes+1)*cells+5]=3.4;
        if (option==4) {
            // A planar Sod jump cuts the middle cell in half. Transverse
            // momenta vanish physically; their roundoff must not drive OE.
            std::fill_n(input.get(),count,0.0);
            for (int c=0; c<cells; ++c) {
                const int plane=2*(c/(n*n))+1-n;
                for (int m=0; m<modes; ++m) {
                    if (degree(m,1) || degree(m,2)) continue;
                    constexpr double half_cell[4]={0.5,-0.75,0.0,0.4375};
                    const double moment=plane==0 ? half_cell[degree(m,0)] : double(plane<0 && m==0);
                    input[m*cells+c]=0.875*moment+0.125*(m==0);
                    input[(4*modes+m)*cells+c]=(0.9*moment+0.1*(m==0))/0.4;
                }
            }
        }
        std::copy_n(input.get(),count,simd.get());
        std::copy_n(input.get(),count,cuda.get());
        evolution_options settings;
        settings.limiter=oe ? modal_limiter::oe : modal_limiter::none;
        if (option>=5) {
            settings.nodes=node_rule::lobatto;
            settings.limiter=option==6 || option==8 ? modal_limiter::oe : modal_limiter::linear;
            settings.fallback=option==5 || option==8 ? fv_fallback::off :
                option==6 ? fv_fallback::always : fv_fallback::automatic;
        }
        const double dt=option>=5 ? .0001 : .0025;
        advance_simd(simd.get(),n,2.0/n,1.4,dt,2,1,analytic,settings);
        advance_cuda(cuda.get(),n,2.0/n,1.4,dt,2,analytic,settings);
        double error=0.0;
        for (int i=0; i<count; ++i) {
            const double diff=std::abs(simd[i]-cuda[i]);
            if (!std::isfinite(diff)) return 1;
            error=std::max(error,diff);
        }
        std::printf("analytic=%d %s %s %s maximum coefficient difference %.4g\n",analytic,
            node_names[int(settings.nodes)],limiter_names[int(settings.limiter)],fallback_names[int(settings.fallback)],error);
        if (error>2.e-12) return 1;
        if (!analytic) for (int f=0; f<fields; ++f) {
            double change=0.0;
            for (int c=0; c<cells; ++c) {
                const int i=f*modes*cells+c;
                change+=cuda[i]-input[i];
            }
            if (std::abs(change)>2.e-14*cells) return 1;
        }
        if (option==0) std::copy_n(cuda.get(),count,periodic.get());
        if (option==2) {
            double change=0.0;
            for (int i=0; i<count; ++i) change=std::max(change,std::abs(cuda[i]-periodic[i]));
            if (change<1.e-6) return 1;
        }
    }
    input[0]=-1.0;
    try {
        advance_cuda(input.get(),n,2.0/n,1.4,0.0025,1,false,true);
        return 1;
    } catch (const std::domain_error&) {
        // A conservative limiter cannot repair an inadmissible mean.
    }
    return 0;
}
