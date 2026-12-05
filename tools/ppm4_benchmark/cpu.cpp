// Distributed under the Boost Software License, Version 1.0.
#include "bench.hpp"
#include "octotiger/unitiger/ppm4_block.hpp"
#include "octotiger/unitiger/ppm4_cpu_candidates.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>

namespace bench {
namespace {
using face_field=std::array<double,(n+1)*(n+1)*(n+1)>;
struct flux {
    std::array<std::unique_ptr<face_field[]>,3> direction;
    flux() {
        for (auto& d:direction) {
            d.reset(new face_field[nf]);
#ifndef NDEBUG
            for (int f=0;f<nf;++f) d[f].fill(std::numeric_limits<double>::signaling_NaN());
#endif
        }
    }
    face_field* operator[](int d) { return direction[d].get(); }
};

template<int variant>
void evaluate(const block& b,flux& output,step& peak) {
    if constexpr (variant==0) octotiger::ppm4::block_flux<n,bw,physics>(b.u,b.x,b.omega,output,peak);
#ifdef PPM4_BENCH_KOKKOS
    else octotiger::ppm4::block_flux_kokkos<variant,n,bw,physics>(b.u,b.x,b.omega,output,peak);
#else
    else octotiger::ppm4::block_flux_candidate<variant,n,bw,physics>(b.u,b.x,b.omega,output,peak);
#endif
}
using kernel=void(*)(const block&,flux&,step&);
constexpr kernel kernels[]={evaluate<0>,evaluate<1>,evaluate<2>,evaluate<3>};

void pack(flux& g,const step& peak,double* dest) {
    for (int d=0;d<3;++d) for (int f=0;f<nf;++f) for (int face=0;face<=n;++face)
        for (int a=0;a<n;++a) for (int b=0;b<n;++b) {
            const int i=d==0 ? face:a, j=d==0 ? a:d==1 ? face:b, k=d==2 ? face:b;
            *dest++=g[d][f][(i*(n+1)+j)*(n+1)+k];
        }
    if (peak.ul.size()!=nf || peak.ur.size()!=nf)
        throw std::runtime_error("incomplete CFL record");
    *dest++=peak.a; *dest++=peak.dim; *dest++=peak.x; *dest++=peak.y; *dest++=peak.z;
    dest=std::copy(peak.ul.begin(),peak.ul.end(),dest);
    std::copy(peak.ur.begin(),peak.ur.end(),dest);
}
void result(int v,const std::vector<block>& blocks,output& out) {
    flux f;
    for (std::size_t b=0;b<blocks.size();++b) {
        // Unwritten active faces must fail parity even if old results happened to match.
        for (auto& d:f.direction) for (int field=0;field<nf;++field)
            d[field].fill(std::numeric_limits<double>::quiet_NaN());
        step peak;
        kernels[v](blocks[b],f,peak);
        pack(f,peak,out.at(b));
    }
}
} // namespace
void host_reference(const std::vector<block>& blocks,output& out) { result(0,blocks,out); }

void cpu(const settings& s,const std::vector<block>& blocks) {
#ifdef PPM4_BENCH_KOKKOS
    std::printf("# cpu_simd,0=original,1-3=kokkos/simd-math,host_lanes=%d,paired_lanes=%d\n",
        octotiger::ppm4::kokkos::host_pack::size(),octotiger::ppm4::kokkos::paired_pack::size());
#endif
    if (!s.time_only) {
        output baseline(blocks.size()), candidate(blocks.size());
        host_reference(blocks,baseline);
        for (int v=0;v<4;++v) if (s.variant==-1 || s.variant==v) {
            result(v,blocks,candidate);
            compare("cpu",v,s.batch,baseline,candidate);
        }
    }
    if (s.verify_only) return;
    std::vector<flux> output(blocks.size());
    measure(s,"host",[&](int v,int repeats) {
        const auto run=kernels[v];
        const auto start=std::chrono::steady_clock::now();
        for (int r=0;r<repeats;++r) for (std::size_t b=0;b<blocks.size();++b) {
            step peak;
            run(blocks[b],output[b],peak);
        }
        return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    });
}
} // namespace bench
