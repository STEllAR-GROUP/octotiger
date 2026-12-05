// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/ppm4_numerics.hpp"
#if __has_include(<experimental/simd>)
#include "octotiger/unitiger/ppm4_simd.hpp"
#endif
#include <array>
#include <memory>
#include <stdexcept>

namespace octotiger::ppm4 {

inline std::unique_ptr<double[]> workspace(std::size_t n) {
    std::unique_ptr<double[]> p(new double[n]);
#ifndef NDEBUG
    std::fill_n(p.get(),n,std::numeric_limits<double>::signaling_NaN());
#endif
    return p;
}

template<class T>
struct lane_view {
    T* p;
    T& operator[](int f) const { return p[4*f]; }
};

template<class State>
struct cell_view {
    const State& u;
    int cell;
    double operator[](int f) const { return u[f][cell]; }
};

// U uses the production block's padded, k-contiguous layout. F uses its
// compact (N+1)^3 layout. The test driver provides the same views. Only
// the raw primitives are stored over the block; all later stages sweep
// along the normal with six cell planes and one plane of parallel faces.
template<int N, int BW, class Phys, class State, class Position, class Flux, class Step>
void block_flux(const State& u,const Position& x,double omega,Flux& flux,Step& step) {
    static_assert(BW>=3);
    constexpr int h=N+2*BW, square=N+2, plane=square*square;
    constexpr int strides[3]={h*h,h,1}, fs[3]={(N+1)*(N+1),N+1,1};
    constexpr int first=BW*(h*h+h+1);
    const int nf=u.size(), nq=nf+1, pitch=plane*nq;
    const double dx=x[0][h*h]-x[0][0];
    // One allocation per block; no field initialization in optimized builds.
    const auto raw_count=static_cast<std::size_t>(h)*h*h*nq;
    auto scratch=workspace(raw_count+9*pitch+plane*nf+2*nq+12*nf);
    double* raw=scratch.get(), *avg=raw+raw_count, *traces=avg+7*pitch;
    double* provisional=traces+2*pitch, *conserved=provisional+plane*nf;
    double* primitive=conserved+nq, *ul=primitive+nq, *ur=ul+4*nf, *ff=ur+4*nf;
    const bool ideal=Phys::A_==0.0 && Phys::IPR_RC_==0.0;
    for (int i=-3;i<N+3;++i) for (int j=-3;j<N+3;++j) for (int k=-3;k<N+3;++k) {
        const auto depth=[](int q){return std::max(0,std::max(-q,q-(N-1)));};
        const int di=depth(i),dj=depth(j),dk=depth(k);
        // A normal sweep reaches the cross-stencil's one-cell transverse
        // face rim plus one more axial neighbor for the cell Laplacian.
        if (std::min({di+dj,di+dk,dj+dk})>2) continue;
        const int cell=first+i*h*h+j*h+k;
        if (!to_primitive<Phys>(cell_view<State>{u,cell},raw+nq*cell,nf))
            throw std::domain_error("PPM4 requires physical hydro cell averages");
    }
    for (int d=0;d<3;++d) {
        const int y=d==0 ? 1 : 0, z=d==2 ? 1 : 2;
        const int sn=strides[d],sy=strides[y],sz=strides[z];
        const auto rim=[&](auto visit) {
            for (int j=-1;j<=N;++j) for (int k=-1;k<=N;++k) {
                if ((j<0 || j==N) && (k<0 || k==N)) continue;
                visit(j,k);
            }
        };
        // The one-sided formula is second-order accurate for the normal
        // curvature. Both blocks use it on the same two limiter-only donors
        // at a shared boundary, even where one block has interior data.
        const auto populate=[&](int n,int inward,double* out) {
            rim([&](int j,int k) {
                const int cell=first+n*sn+j*sy+k*sz;
                const int face=(j+1)*square+k+1;
                const double* mid=raw+cell*nq;
                double* q=out+face*nq;
                for (int f=0;f<nf;++f) {
                    const auto& a=u[f];
                    const double v=a[cell];
                    const double normal=inward==0 ? (a[cell-sn]-v)+(a[cell+sn]-v)
                        : 2.*v-5.*a[cell+inward*sn]+4.*a[cell+2*inward*sn]-a[cell+3*inward*sn];
                    const double lap=normal+((a[cell-sy]-v)+(a[cell+sy]-v))+((a[cell-sz]-v)+(a[cell+sz]-v));
                    conserved[f]=v-lap/24.;
                }
                if (!to_primitive<Phys>(conserved,q,nf)) { std::copy_n(mid,nq,q); return; }
                for (int f=0;f<nq;++f) {
                    const double* a=mid+f;
                    const double v=*a;
                    const double normal=inward==0 ? (a[-sn*nq]-v)+(a[sn*nq]-v)
                        : 2.*v-5.*a[inward*sn*nq]+4.*a[2*inward*sn*nq]-a[3*inward*sn*nq];
                    q[f]+=(normal+((a[-sy*nq]-v)+(a[sy*nq]-v))+((a[-sz*nq]-v)+(a[sz*nq]-v)))/24.;
                }
            });
        };
        for (int n=-3;n<N+3;++n) {
            const auto ring=[&](int pos){ return avg+((pos+3)%6)*pitch; };
            populate(n,n==-3 ? 1 : n==N+2 ? -1 : 0,ring(n));
            if (n<2) continue;
            const int i=n-2;
            const double* a=ring(n-5),*b=ring(n-4),*c=ring(n-3),*e=ring(n-2),*g=ring(n-1),*m=ring(n);
            double* boundary=avg+6*pitch;
            if (i==0) { populate(n,-1,boundary); m=boundary; }
            if (i==N) { populate(n-5,1,boundary); a=boundary; }
            rim([&](int j,int k) {
                const int p=((j+1)*square+k+1)*nq;
                for (int f=0;f<nq;++f) {
                    const int p0=p+f;
                    const double v1=b[p0],v2=c[p0],v3=e[p0],v4=g[p0],v5=m[p0];
                    const double mid=face(v1,v2,v3,v4);
                    double l=mid,r=mid,hi=face(v2,v3,v4,v5);
                    if (i>1 && i<N) {
                        // The previous interior face already limited both
                        // edges of this donor. Its upper edge is our left state.
                        l=boundary[p0];
                    } else {
                        const double v0=a[p0];
                        double lo=face(v0,v1,v2,v3);
                        limit(v0,v1,v2,v3,v4,lo,l);
                    }
                    limit(v1,v2,v3,v4,v5,r,hi);
                    if (i>0 && i<N-1) boundary[p0]=hi;
                    traces[p0]=l;
                    traces[pitch+p0]=r;
                }
            });
            int local[4],count=0;
            std::array<std::array<double,4>,3> point;
            std::array<double,4> frame,speed;
#ifndef NDEBUG
            std::fill_n(local,4,-1);
            constexpr double poison=std::numeric_limits<double>::signaling_NaN();
            for (auto& coordinate:point) coordinate.fill(poison);
            frame.fill(poison);
            speed.fill(poison);
#endif
            const auto diff=[&](const double* v,int s) {
                return (v[-s]-*v)+(v[s]-*v)+(v[-s*square]-*v)+(v[s*square]-*v);
            };
            const auto sweep=[&](bool centers) {
                const auto flush=[&]() {
                    unsigned failed=(1u<<count)-1;
#if __has_include(<experimental/simd>)
                    if (count==4) failed=ideal ?
                        simd::hllc_chunk<true,Phys>(ul,ur,nf,d,point,frame,ff,speed) :
                        simd::hllc_chunk<false,Phys>(ul,ur,nf,d,point,frame,ff,speed);
#endif
                    for (int lane=0;lane<count;++lane) {
                        const int face_id=local[lane],j=face_id/square-1,k=face_id%square-1;
                        const int idx=first+i*sn+j*sy+k*sz;
                        const int out=i*fs[d]+j*fs[y]+k*fs[z];
                        std::array<double,3> at{point[0][lane],point[1][lane],point[2][lane]};
                        lane_view<double> left{ul+lane},right{ur+lane},result{ff+lane};
                        const auto donor_flux=[&]() {
                            for (int f=0;f<nf;++f) {left[f]=u[f][idx-sn];right[f]=u[f][idx];}
                            if (!point_flux<Phys>(left,right,nf,d,at,frame[lane],result,speed[lane]))
                                throw std::domain_error("PPM4 failed to find a physical donor flux");
                        };
                        if ((failed & (1u<<lane)) &&
                                !point_flux<Phys>(left,right,nf,d,at,frame[lane],result,speed[lane]))
                            donor_flux();
                        if (!centers) {
                            for (int f=0;f<nf;++f) provisional[face_id*nf+f]=result[f];
                            continue;
                        }
                        const auto track_speed=[&]() {
                            if (speed[lane]<=step.a) return;
                            step.a=speed[lane];step.dim=d;step.x=at[0];step.y=at[1];step.z=at[2];
                            step.ul.clear();step.ul.reserve(nf);
                            step.ur.clear();step.ur.reserve(nf);
                            for (int f=0;f<nf;++f) {step.ul.push_back(left[f]);step.ur.push_back(right[f]);}
                        };
                        track_speed();
                        for (int f=0;f<nf;++f)
                            result[f]+=diff(provisional+face_id*nf+f,nf)/24.;
                        if (nf>Phys::spc_i) {
                            double mass=0.;
                            for (int f=Phys::spc_i;f<nf;++f) mass+=result[f];
                            result[Phys::rho_i]=mass;
                        }
                        // Curvature across a material discontinuity can give
                        // an outward flux for a species absent in its donor.
                        const auto overdraws=[&](int f) {
                            return result[f]>speed[lane]*u[f][idx-sn] || -result[f]>speed[lane]*u[f][idx];
                        };
                        bool fallback=overdraws(Phys::rho_i) || overdraws(Phys::tau_i);
                        for (int f=Phys::spc_i;!fallback && f<nf;++f) fallback=overdraws(f);
                        if (fallback) { donor_flux(); track_speed(); }
                        for (int f=0;f<nf;++f) flux[d][f][out]=result[f];
                    }
                    count=0;
                };
                rim([&](int j,int k) {
                    if (centers && (j<0 || j>=N || k<0 || k>=N)) return;
                    const int p=(j+1)*square+k+1;
                    const int idx=first+i*sn+j*sy+k*sz;
                    for (int a=0;a<3;++a) point[a][count]=x[a][idx]-(a==d ? 0.5*dx : 0.);
                    frame[count]=d==0 ? -omega*point[1][count] : d==1 ? omega*point[0][count] : 0.;
                    const auto pack=[&](const double* w,int donor,double* dst) {
                        if (centers) {
                            for (int f=0;f<nq;++f) primitive[f]=w[f]-diff(w+f,nq)/24.;
                            w=primitive;
                        }
                        lane_view<double> target{dst+count};
                        if (!to_conserved<Phys>(w,target,nf,d))
                            for (int f=0;f<nf;++f) target[f]=u[f][donor];
                    };
                    pack(traces+p*nq,idx-sn,ul);
                    pack(traces+pitch+p*nq,idx,ur);
                    local[count]=p;
                    if (++count==4) flush();
                });
                if (count) flush();
            };
            sweep(false);
            sweep(true);
        }
    }
}
} // namespace octotiger::ppm4
