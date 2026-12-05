// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/ppm4_cpu_reconstruct.hpp"
#if __has_include(<experimental/simd>)
#include "octotiger/unitiger/ppm4_simd_pair.hpp"
#endif

namespace octotiger::ppm4::candidate {

template<int L>
struct field_lane {
    double* base;
    double& operator[](int f) const {return base[L*f];}
};

struct plane_view {
    const double* base;
    int row,column;
    const double* at(int j,int k) const {return base+(j+1)*row+(k+1)*column;}
};

// For a shared corrected primitive, sum the axial curvatures in x,y,z
// order regardless of the axis being reconstructed. A boundary face can
// use both cached and uncached donors on either side of a block interface.
template<bool ordered>
inline double curvature(double normal,double tangent1,double tangent2,int dim) {
    if constexpr (ordered) {
        if (dim==2) return (tangent1+tangent2)+normal;
    }
    return (normal+tangent1)+tangent2;
}

#ifdef OCTOTIGER_HAVE_FAST_FP
// Match a stored raw primitive even when the compiler contracts neighboring
// arithmetic differently inside the shared cube and the outer donor planes.
inline double raw_specific(double conserved,double inv_rho) {
#ifdef __has_builtin
#if __has_builtin(__builtin_assoc_barrier)
    return __builtin_assoc_barrier(conserved*inv_rho);
#endif
#endif
    const volatile double rounded=conserved*inv_rho;
    return rounded;
}
#endif

struct standard_vectors {
#if __has_include(<experimental/simd>)
    using fields=simd::pack4;
    template<int K> using faces=std::conditional_t<K==3,simd::pair8,simd::pack4>;
#else
    using fields=void;
    template<int> using faces=void;
#endif
};
#if defined(OCTOTIGER_HAVE_KOKKOS) && !defined(OCTOTIGER_HAVE_STD_EXPERIMENTAL_SIMD)
struct kokkos_vectors {
    using fields=kokkos::host_pack;
    template<int K> using faces=std::conditional_t<K==3,kokkos::paired_pack,kokkos::host_pack>;
};
#endif

template<int K,int N,int BW,class Phys,int static_fields,class Vectors,class State,class Position,class Flux,class Step>
void run(const State& u,const Position& x,double omega,Flux& flux,Step& step) {
    static_assert(K>=1 && K<=3 && BW>=3);
    using face_pack=typename Vectors::template faces<K>;
    constexpr int L=[](){
        if constexpr (std::is_void_v<face_pack>) return K==3 ? 8 : 4;
        else return int(face_pack::size());
    }();
    constexpr bool stream=K==2, compact=K==3;
    constexpr int h=N+2*BW,square=N+2,plane=square*square;
    constexpr int rw=N+4,raw_plane=rw*rw;
    constexpr int strides[3]={h*h,h,1},fs[3]={(N+1)*(N+1),N+1,1};
    constexpr int first=BW*(h*h+h+1);
    const int nf=static_fields ? static_fields : int(u.size()),nq=nf+1,pitch=plane*nq;
    const int nr=compact ? 3 : nq;
    const double dx=x[0][h*h]-x[0][0];
    // K=2 keeps only six normal planes of raw primitives; the other
    // kernels share corrected primitives across x, y and z sweeps.
    constexpr int raw_cells=stream ? 6*raw_plane : h*h*h;
    constexpr int shared_cells=stream ? 0 : square*plane;
    // For the cached variants only the two outer normal layers need
    // storage. They expire before the far side reuses their slots.
    constexpr int tmp_planes=stream ? 6 : N<2 ? 4 : 2;
    auto scratch=workspace(std::size_t(raw_cells)*nr+std::size_t(shared_cells)*nq+(tmp_planes+3)*pitch
            +plane*nf+3*nq+3*L*nf);
    double* raw=scratch.get(),*shared=raw+raw_cells*nr,*avg=shared+shared_cells*nq;
    double* boundary=avg+tmp_planes*pitch,*traces=boundary+pitch,*provisional=traces+2*pitch;
    double* conserved=provisional+plane*nf,*ql=conserved+nq,*qr=ql+nq;
    double* ul=qr+nq,*ur=ul+L*nf,*ff=ur+L*nf;
    const bool ideal=Phys::A_==0. && Phys::IPR_RC_==0.;
    const auto depth=[](int q){return std::max(0,std::max(-q,q-(N-1)));};
    const auto convert=[&](int cell,double* dst) {
        double* out=compact ? ql : dst;
        if (!to_primitive<Phys>(cell_view<State>{u,cell},out,nf))
            throw std::domain_error("PPM4 requires physical hydro cell averages");
        if constexpr (compact) {
            dst[0]=1./out[Phys::rho_i];dst[1]=out[Phys::egas_i];dst[2]=out[nf];
        }
    };
    if constexpr (!stream) {
        for(int i=-3;i<N+3;++i) for(int j=-3;j<N+3;++j) for(int k=-3;k<N+3;++k) {
            const int di=depth(i),dj=depth(j),dk=depth(k);
            if (std::min({di+dj,di+dk,dj+dk})<=2) {
                const int cell=first+i*h*h+j*h+k;
                convert(cell,raw+cell*nr);
            }
        }
    }
    for(int d=0;d<3;++d) {
        const int y=d==0 ? 1 : 0,z=d==2 ? 1 : 2;
        const int sn=strides[d],sy=strides[y],sz=strides[z];
        const auto rim=[&](auto visit) {
            for(int j=-1;j<=N;++j) {
                const int skip=j==-1 || j==N;
                for(int k=-1+skip;k<=N-skip;++k) visit(j,k);
            }
        };
        const auto raw_at=[&](int n,int j,int k) {
            if constexpr (stream) return raw+(((n+3)%6)*raw_plane+(j+2)*rw+k+2)*nr;
            else return raw+(first+n*sn+j*sy+k*sz)*nr;
        };
        const auto correct=[&](int n,int j,int k,int inward,double* out) {
            const int cell=first+n*sn+j*sy+k*sz;
            const double* mid=raw_at(n,j,k);
            const double* a=raw_at(n+(inward ? inward : -1),j,k);
            const double* b=raw_at(n+(inward ? 2*inward : 1),j,k);
            const double* c=inward ? raw_at(n+3*inward,j,k) : nullptr;
            if constexpr (compact) {
                // The input already carries rho and every advected conserved
                // field. Keep just three thermodynamic scalars per raw donor.
                const int ia=cell+(inward ? inward : -1)*sn;
                const int ib=cell+(inward ? 2*inward : 1)*sn;
                const int ic=cell+3*inward*sn;
                const double* far=inward ? c : mid;
                const double* ym=mid-sy*nr,*yp=mid+sy*nr,*zm=mid-sz*nr,*zp=mid+sz*nr;
                const double ri=mid[0],ra=a[0],rb=b[0],rc=far[0];
                const double rym=ym[0],ryp=yp[0],rzm=zm[0],rzp=zp[0];
                const auto lap=[&](double m,double ma,double mb,double mc,double mym,double myp,
                        double mzm,double mzp) {
                    const double normal=inward ? 2.*m-5.*ma+4.*mb-mc : (ma-m)+(mb-m);
                    return curvature<true>(normal,(mym-m)+(myp-m),(mzm-m)+(mzp-m),d)/24.;
                };
                const auto thermal_lap=[&](int f) {
                    return lap(mid[f],a[f],b[f],far[f],ym[f],yp[f],zm[f],zp[f]);
                };
                for(int f=0;f<nf;++f) {
                    const auto& v=u[f];
                    const double m=v[cell],ma=v[ia],mb=v[ib],mc=inward ? v[ic] : 0.;
                    const double mym=v[cell-sy],myp=v[cell+sy],mzm=v[cell-sz],mzp=v[cell+sz];
                    const double correction=lap(m,ma,mb,mc,mym,myp,mzm,mzp);
                    conserved[f]=m-correction;
                    if (f==Phys::rho_i) out[f]=correction;
                    else if (f==Phys::egas_i) out[f]=thermal_lap(1);
#ifdef OCTOTIGER_HAVE_FAST_FP
                    else out[f]=lap(raw_specific(m,ri),raw_specific(ma,ra),raw_specific(mb,rb),
                        raw_specific(mc,rc),raw_specific(mym,rym),raw_specific(myp,ryp),
                        raw_specific(mzm,rzm),raw_specific(mzp,rzp));
#else
                    else out[f]=lap(m*ri,ma*ra,mb*rb,mc*rc,mym*rym,myp*ryp,mzm*rzm,mzp*rzp);
#endif
                }
                out[nf]=thermal_lap(2);
                if (to_primitive<Phys>(conserved,ql,nf)) {
                    for(int f=0;f<nq;++f) out[f]=ql[f]+out[f];
                } else {
                    out[Phys::rho_i]=u[Phys::rho_i][cell];out[Phys::egas_i]=mid[1];out[nf]=mid[2];
                    for(int f=Phys::tau_i;f<nf;++f) out[f]=ri*u[f][cell];
                }
                return;
            }
            for(int f=0;f<nf;++f) {
                const auto& v=u[f]; const double m=v[cell];
                const double normal=inward==0 ? (v[cell-sn]-m)+(v[cell+sn]-m)
                    : 2.*m-5.*v[cell+inward*sn]+4.*v[cell+2*inward*sn]-v[cell+3*inward*sn];
                const double t1=(v[cell-sy]-m)+(v[cell+sy]-m),t2=(v[cell-sz]-m)+(v[cell+sz]-m);
                conserved[f]=m-curvature<!stream>(normal,t1,t2,d)/24.;
            }
            if (!to_primitive<Phys>(conserved,out,nf)) {std::copy_n(mid,nq,out);return;}
            const int s1=(stream ? rw : sy)*nq,s2=(stream ? 1 : sz)*nq;
            for(int f=0;f<nq;++f) {
                const double m=mid[f];
                const double normal=inward==0 ? (a[f]-m)+(b[f]-m)
                    : 2.*m-5.*a[f]+4.*b[f]-c[f];
                const double t1=(mid[f-s1]-m)+(mid[f+s1]-m),t2=(mid[f-s2]-m)+(mid[f+s2]-m);
                out[f]+=curvature<!stream>(normal,t1,t2,d)/24.;
            }
        };
        const int cs[3]={plane,square,1};
        const auto cached=[&](int n,int j,int k) {
            return shared+((n+1)*cs[d]+(j+1)*cs[y]+(k+1)*cs[z])*nq;
        };
        if constexpr (!stream) {
            if (d==0) {
                for(int n=-1;n<=N;++n) for(int j=-1;j<=N;++j) for(int k=-1;k<=N;++k) {
                    if (depth(n)+depth(j)+depth(k)<3) correct(n,j,k,0,cached(n,j,k));
                }
            }
        }
        const auto populate=[&](int n,int inward,double* out) {
            rim([&](int j,int k) {
                double* dst=out+((j+1)*square+k+1)*nq;
                correct(n,j,k,inward,dst);
            });
        };
        const auto local_plane=[&](double* p){return plane_view{p,square*nq,nq};};
        const auto load_plane=[&](int n) {
            int slot=(n+3)%6;
            if constexpr (!stream) {
                if (n>=-1 && n<=N) return plane_view{cached(n,-1,-1),cs[y]*nq,cs[z]*nq};
                if constexpr (N<2) slot=n<-1 ? n+3 : n-N+1;
                else slot=(n==-3 || n==N+1) ? 0 : 1;
            }
            double* p=avg+slot*pitch;
            populate(n,n==-3 ? 1 : n==N+2 ? -1 : 0,p);
            return local_plane(p);
        };
        std::array<plane_view,6> window;
#ifndef NDEBUG
        window.fill(plane_view{nullptr,-1,-1});
#endif
        const auto ring=[&](int n)->plane_view& {return window[(n+3)%6];};
        int raw_top=-4;
        for(int n=-3;n<N+3;++n) {
            if constexpr (stream) {
                // The outer limiter-only trace needs three inward neighbors.
                // At the last face, the second closure can still refer to n-5.
                const int target=std::min(N+2,std::max(0,n+1));
                while(raw_top<target) {
                    ++raw_top;
                    for(int j=-2;j<=N+1;++j) for(int k=-2;k<=N+1;++k)
                        if (depth(j)+depth(k)<=2)
                            convert(first+raw_top*sn+j*sy+k*sz,raw_at(raw_top,j,k));
                }
            }
            ring(n)=load_plane(n);
            if (n<2) continue;
            const int i=n-2;
            auto a=ring(n-5),b=ring(n-4),c=ring(n-3);
            auto e=ring(n-2),g=ring(n-1),m=ring(n);
            if (i==0) {populate(n,-1,boundary);m=local_plane(boundary);}
            if (i==N) {populate(n-5,1,boundary);a=local_plane(boundary);}
            rim([&](int j,int k) {
                const int p=((j+1)*square+k+1)*nq;
                if constexpr (stream) {
                    reconstruct<typename Vectors::fields>(a.base+p,b.base+p,c.base+p,e.base+p,g.base+p,m.base+p,nq,
                        boundary+p,i>1 && i<N,i>0 && i<N-1,traces+p,traces+pitch+p);
                } else {
                    reconstruct<typename Vectors::fields>(a.at(j,k),b.at(j,k),c.at(j,k),e.at(j,k),g.at(j,k),m.at(j,k),
                        nq,boundary+p,i>1 && i<N,i>0 && i<N-1,traces+p,traces+pitch+p);
                }
            });
            int local[L],count=0;
            std::array<std::array<double,L>,3> point;
            std::array<double,L> frame,speed;
#ifndef NDEBUG
            std::fill_n(local,L,-1);
            constexpr double poison=std::numeric_limits<double>::signaling_NaN();
            for(auto& row:point) row.fill(poison);
            frame.fill(poison);speed.fill(poison);
#endif
            const auto diff=[&](const double* v,int s) {
                return (v[-s]-*v)+(v[s]-*v)+(v[-s*square]-*v)+(v[s*square]-*v);
            };
            const auto sweep=[&](bool centers) {
                const auto flush=[&] {
                    unsigned failed=(1u<<count)-1;
#if __has_include(<experimental/simd>) || (defined(OCTOTIGER_HAVE_KOKKOS) && !defined(OCTOTIGER_HAVE_STD_EXPERIMENTAL_SIMD))
                    if constexpr (!std::is_void_v<face_pack>) {
                        if (count==L) failed=ideal
                            ? simd::hllc_chunk<true,Phys,face_pack>(ul,ur,nf,d,point,frame,ff,speed)
                            : simd::hllc_chunk<false,Phys,face_pack>(ul,ur,nf,d,point,frame,ff,speed);
                    }
#endif
                    for(int lane=0;lane<count;++lane) {
                        const int face_id=local[lane],j=face_id/square-1,k=face_id%square-1;
                        const int idx=first+i*sn+j*sy+k*sz;
                        std::array<double,3> at{point[0][lane],point[1][lane],point[2][lane]};
                        field_lane<L> left{ul+lane},right{ur+lane},result{ff+lane};
                        const auto donor_flux=[&] {
                            for(int f=0;f<nf;++f) {left[f]=u[f][idx-sn];right[f]=u[f][idx];}
                            if (!point_flux<Phys>(left,right,nf,d,at,frame[lane],result,speed[lane]))
                                throw std::domain_error("PPM4 failed to find a physical donor flux");
                        };
                        if ((failed&(1u<<lane)) &&
                                !point_flux<Phys>(left,right,nf,d,at,frame[lane],result,speed[lane]))
                            donor_flux();
                        if (!centers) {
                            for(int f=0;f<nf;++f) provisional[face_id*nf+f]=result[f];
                            continue;
                        }
                        const auto track_speed=[&] {
                            if (speed[lane]<=step.a) return;
                            step.a=speed[lane];step.dim=d;step.x=at[0];step.y=at[1];step.z=at[2];
                            step.ul.clear();step.ul.reserve(nf);
                            step.ur.clear();step.ur.reserve(nf);
                            for(int f=0;f<nf;++f) {step.ul.push_back(left[f]);step.ur.push_back(right[f]);}
                        };
                        track_speed();
                        for(int f=0;f<nf;++f) result[f]+=diff(provisional+face_id*nf+f,nf)/24.;
                        if (nf>Phys::spc_i) {
                            double mass=0.;
                            for(int f=Phys::spc_i;f<nf;++f) mass+=result[f];
                            result[Phys::rho_i]=mass;
                        }
                        const auto overdraws=[&](int f) {
                            return result[f]>speed[lane]*u[f][idx-sn] || -result[f]>speed[lane]*u[f][idx];
                        };
                        bool fallback=overdraws(Phys::rho_i) || overdraws(Phys::tau_i);
                        for(int f=Phys::spc_i;!fallback && f<nf;++f) fallback=overdraws(f);
                        if (fallback) {donor_flux();track_speed();}
                        const int out=i*fs[d]+j*fs[y]+k*fs[z];
                        for(int f=0;f<nf;++f) flux[d][f][out]=result[f];
                    }
                    count=0;
                };
                const auto visit=[&](int j,int k) {
                    const int p=(j+1)*square+k+1,idx=first+i*sn+j*sy+k*sz;
                    for(int a=0;a<3;++a) point[a][count]=x[a][idx]-(a==d ? .5*dx : 0.);
                    frame[count]=d==0 ? -omega*point[1][count] : d==1 ? omega*point[0][count] : 0.;
                    const double* left=traces+p*nq,*right=left+pitch;
                    if (centers) {
                        for(int f=0;f<nq;++f) {
                            ql[f]=left[f]-diff(left+f,nq)/24.;
                            qr[f]=right[f]-diff(right+f,nq)/24.;
                        }
                        left=ql;right=qr;
                    }
                    field_lane<L> lc{ul+count},rc{ur+count};
                    const bool valid=to_conserved<Phys>(left,lc,nf,d);
                    if (valid && std::equal(left,left+nq,right)) {
                        for(int f=0;f<nf;++f) rc[f]=lc[f];
                    } else {
                        if (!valid) for(int f=0;f<nf;++f) lc[f]=u[f][idx-sn];
                        if (!to_conserved<Phys>(right,rc,nf,d))
                            for(int f=0;f<nf;++f) rc[f]=u[f][idx];
                    }
                    local[count]=p;
                    if (++count==L) flush();
                };
                if (centers) {
                    for(int j=0;j<N;++j) for(int k=0;k<N;++k) visit(j,k);
                } else rim(visit);
                if (count) flush();
            };
            sweep(false);sweep(true);
        }
    }
}

} // namespace octotiger::ppm4::candidate

namespace octotiger::ppm4 {

template<int K,int N,int BW,class Phys,class Vectors=candidate::standard_vectors,class State,class Position,class Flux,class Step>
void block_flux_candidate(const State& u,const Position& x,double omega,Flux& flux,Step& step) {
    if (u.size()==15) candidate::run<K,N,BW,Phys,15,Vectors>(u,x,omega,flux,step);
    else candidate::run<K,N,BW,Phys,0,Vectors>(u,x,omega,flux,step);
}
#if defined(OCTOTIGER_HAVE_KOKKOS) && !defined(OCTOTIGER_HAVE_STD_EXPERIMENTAL_SIMD)
template<int K,int N,int BW,class Phys,class State,class Position,class Flux,class Step>
void block_flux_kokkos(const State& u,const Position& x,double omega,Flux& flux,Step& step) {
    block_flux_candidate<K,N,BW,Phys,candidate::kokkos_vectors>(u,x,omega,flux,step);
}
#endif
} // namespace octotiger::ppm4
