// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/ppm4_cuda_kernels.hpp"
// NVCC can diagnose the constexpr reference itself as a host member even
// though the referenced storage is device constant memory.
#ifdef __NVCC__
#pragma nv_diag_push
#pragma nv_diag_suppress 20094
#endif
#include "octotiger/unitiger/ppm4_numerics.hpp"

#include <cmath>
#include <stdexcept>

namespace octotiger::ppm4::gpu {
namespace {
__constant__ eos_config eos;
struct physics {
    static constexpr int rho_i=0, egas_i=1, tau_i=2, pot_i=3, sx_i=4, lx_i=7, spc_i=10;
    static constexpr auto& fgamma_=eos.gamma;
    static constexpr auto& de_switch_1=eos.dual_switch;
    static constexpr auto& A_=eos.A;
    static constexpr auto& B_=eos.B;
    static constexpr auto& IPR_IC_=eos.gas;
    static constexpr auto& IPR_RC_=eos.radiation;
    static constexpr auto& IPR_NR_tol=eos.tolerance;
    static constexpr auto& IPR_NR_maxiter=eos.iterations;
    static constexpr auto& IPR_eint_floor=eos.energy_floor;
    static constexpr auto& mu_=eos.mu;
};

template<class T> struct fields {
    T* base;
    int stride;
    __device__ T& operator[](int f) const { return base[f*stride]; }
};

struct axes {
    int x[3];
    __device__ int outside(int n,int width) const {
        return (x[0]<-width || x[0]>=n+width)+(x[1]<-width || x[1]>=n+width)
             +(x[2]<-width || x[2]>=n+width);
    }
    __device__ int index(int p, int ghost) const {
        return ((x[0]+ghost)*p+x[1]+ghost)*p+x[2]+ghost;
    }
};
__device__ axes decode(int index, int pitch, int ghost) {
    return {{index/(pitch*pitch)-ghost, index/pitch%pitch-ghost, index%pitch-ghost}};
}
__device__ int stride(int p, int d) { return d==0 ? p*p : d==1 ? p : 1; }

// Normal planes are contiguous batches. Within each plane the fastest index
// follows the fastest contiguous coordinate that is tangent to the face.
struct face {
    int n, y, z;
    __device__ axes coords(int dim) const {
        return dim==0 ? axes{{n,y,z}} : dim==1 ? axes{{y,n,z}} : axes{{y,z,n}};
    }
};
__device__ face decode_face(int id, int n, int rim) {
    const int width=n+2*rim;
    return {id/(width*width), id/width%width-rim, id%width-rim};
}
__device__ int face_slot(face f, int n, int rim) {
    const int p=n+2*rim;
    return (f.n*p+f.y+rim)*p+f.z+rim;
}
__device__ bool corner(int y, int z, int n) {
    return (y<0 || y>=n) && (z<0 || z>=n);
}

struct storage {
    double *raw, *average, *closure, *wl, *wr, *g, *records;
    __device__ storage(layout b,double* tmp) {
        const int nq=b.nf+1;
        raw=tmp;
        average=raw+nq*b.cells();
        closure=average+nq*b.inner();
        wl=closure+nq*4*b.plane();
        wr=wl+nq*b.rim_faces();
        g=wr+nq*b.rim_faces();
        records=g+b.nf*b.rim_faces();
    }
};
__device__ double transverse(const double* w,int a,int b) {
    return (w[-b]-w[0])+(w[b]-w[0])+(w[-a]-w[0])+(w[a]-w[0]);
}
__device__ double laplacian(const double* v, int p, int dim, int inward) {
    double sum=0.;
    for (int d=0;d<3;++d) {
        const int s=stride(p,d);
        if (d==dim && inward) {
            const int h=inward*s;
            sum+=2.*v[0]-5.*v[h]+4.*v[2*h]-v[3*h];
        } else sum+=(v[-s]-v[0])+(v[s]-v[0]);
    }
    return sum;
}

__global__ void raw_primitives(layout b, const double* inputs, double* workspace, int* invalid) {
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=b.cells()) return;
    const axes a=decode(id,b.pitch(),3);
    if (a.outside(b.n,1)==3 || a.outside(b.n,2)>1) return;
    const double* u=inputs+std::size_t(blockIdx.y)*b.input()+id;
    double* raw=workspace+std::size_t(blockIdx.y)*b.work()+id;
    fields<double> w{raw,b.cells()};
    if (!to_primitive<physics>(fields<const double>{u,b.cells()},w,b.nf)) {
        atomicExch(invalid+blockIdx.y,1);
        for (int f=0; f<=b.nf; ++f) w[f]=NAN;
    }
}

// Centered averages are common to all directions. On shared block faces,
// transform both outer limiting donors with inward one-sided curvatures.
__global__ void cell_averages(layout b,const double* inputs,double* workspace,int dim) {
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    const int count=dim<0 ? b.inner() : 4*b.plane();
    if (id>=count) return;
    const double* input=inputs+std::size_t(blockIdx.y)*b.input();
    storage w(b,workspace+std::size_t(blockIdx.y)*b.work());
    axes a; int inward=0;
    if (dim<0) {
        a=decode(id,b.n+4,2);
        if (a.outside(b.n,0)==3 || a.outside(b.n,1)>1) return;
    } else {
        const int edge=id/b.plane();
        auto f=decode_face(id%b.plane(),b.n,1);
        if (corner(f.y,f.z,b.n)) return;
        f.n=(edge>=2 ? b.n : 0)+(edge%2 ? 2 : -3);
        inward=edge%2 ? -1 : 1;
        a=f.coords(dim);
    }
    const int cell=a.index(b.pitch(),3);
    double uc[max_fields], wc[max_fields+1];
    for (int f=0; f<b.nf; ++f) {
        const double* v=input+f*b.cells()+cell;
        uc[f]=v[0]-laplacian(v,b.pitch(),dim,inward)/24.;
    }
    const bool ok=to_primitive<physics>(uc,wc,b.nf);
    fields<double> out{(dim<0 ? w.average : w.closure)+id,count};
    for (int f=0; f<=b.nf; ++f) {
        const double* v=w.raw+f*b.cells()+cell;
        out[f]=ok ? wc[f]+laplacian(v,b.pitch(),dim,inward)/24. : v[0];
    }
}

__device__ void face_position(layout b, axes a, int d, const double* input, double* xyz, double& speed) {
    const double* coords=input+b.nf*b.cells();
    for (int j=0;j<3;++j) xyz[j]=coords[j*b.pitch()+a.x[j]+3];
    xyz[d]-=0.5*coords[3*b.pitch()];
    const double omega=coords[3*b.pitch()+1];
    speed=d==0 ? -omega*xyz[1] : d==1 ? omega*xyz[0] : 0.;
}
__device__ void to_trace(const double* primitive,double* state,const double* donor,int nf,int cells,int d) {
    if (!to_conserved<physics>(primitive,state,nf,d))
        for (int f=0;f<nf;++f) state[f]=donor[f*cells];
}

__global__ void provisional(layout b, int dim, const double* inputs, double* workspace, int* invalid) {
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=b.rim_faces()) return;
    const face f=decode_face(id,b.n,1);
    if (corner(f.y,f.z,b.n)) return;
    const axes a=f.coords(dim);
    const int cell=a.index(b.pitch(),3), s=stride(b.pitch(),dim);
    const double* input=inputs+std::size_t(blockIdx.y)*b.input();
    storage w(b,workspace+std::size_t(blockIdx.y)*b.work());
    const int mid=a.index(b.n+4,2), ds=stride(b.n+4,dim);
    const bool block_face=f.n==0 || f.n==b.n;
    const int pl=id%b.plane()+(f.n==b.n ? 2*b.plane() : 0);
    double ql[max_fields+1],qr[max_fields+1],left[max_fields],right[max_fields];
    for (int field=0;field<=b.nf;++field) {
        const double* q=w.average+field*b.inner()+mid;
        const double ll=block_face ? w.closure[field*4*b.plane()+pl] : q[-3*ds];
        const double rr=block_face ? w.closure[field*4*b.plane()+pl+b.plane()] : q[2*ds];
        double lo=ppm4::face(ll,q[-2*ds],q[-ds],q[0]);
        double at=ppm4::face(q[-2*ds],q[-ds],q[0],q[ds]);
        double hi=ppm4::face(q[-ds],q[0],q[ds],rr);
        ql[field]=qr[field]=at;
        limit(ll,q[-2*ds],q[-ds],q[0],q[ds],lo,ql[field]);
        limit(q[-2*ds],q[-ds],q[0],q[ds],rr,qr[field],hi);
        w.wl[field*b.rim_faces()+id]=ql[field];
        w.wr[field*b.rim_faces()+id]=qr[field];
    }
    to_trace(ql,left,input+cell-s,b.nf,b.cells(),dim);
    to_trace(qr,right,input+cell,b.nf,b.cells(),dim);
    double xyz[3],v,speed;
    face_position(b,a,dim,input,xyz,v);
    fields<double> out{w.g+id,b.rim_faces()};
    if (!point_flux<physics>(left,right,b.nf,dim,xyz,v,out,speed)) {
        const fields<const double> donor_l{input+cell-s,b.cells()}, donor_r{input+cell,b.cells()};
        if (!point_flux<physics>(donor_l,donor_r,b.nf,dim,xyz,v,out,speed)) {
            atomicExch(invalid+blockIdx.y,1);
            for (int field=0;field<b.nf;++field) out[field]=NAN;
        }
    }
}

__global__ void integrated(layout b,int dim,const double* inputs,double* outputs,double* workspace,int* invalid) {
    const int id=blockIdx.x*blockDim.x+threadIdx.x, slice=blockIdx.y;
    storage w(b,workspace+std::size_t(slice)*b.work());
    const double* in=inputs+std::size_t(slice)*b.input();
    double* out=outputs+std::size_t(slice)*b.output();
    double left[max_fields],right[max_fields],xyz[3],speed=-1.;
    if (id<b.faces()) {
        const face f=decode_face(id,b.n,0);
        const int pos=face_slot(f,b.n,1),width=b.n+2;
        const axes a=f.coords(dim);
        const int cell=a.index(b.pitch(),3),low=cell-stride(b.pitch(),dim);
        double q[max_fields+1];
        for (int side=0;side<2;++side) {
            for (int field=0;field<=b.nf;++field) {
                const double* avg=(side ? w.wr : w.wl)+field*b.rim_faces()+pos;
                q[field]=avg[0]-transverse(avg,width,1)/24.;
            }
            to_trace(q,side ? right : left,in+(side ? cell : low),b.nf,b.cells(),dim);
        }
        double v;
        face_position(b,a,dim,in,xyz,v);
        fields<double> flux{out+(dim*b.nf)*b.faces()+id,b.faces()};
        bool good=point_flux<physics>(left,right,b.nf,dim,xyz,v,flux,speed);
        const fields<const double> donor_l{in+low,b.cells()},donor_r{in+cell,b.cells()};
        if (!good) {
            for (int field=0;field<b.nf;++field) {
                left[field]=donor_l[field];
                right[field]=donor_r[field];
            }
            good=point_flux<physics>(left,right,b.nf,dim,xyz,v,flux,speed);
        }
        if (good) {
            for (int field=0;field<b.nf;++field) {
                const double* g=w.g+field*b.rim_faces()+pos;
                flux[field]+=transverse(g,width,1)/24.;
            }
            if (b.nf>physics::spc_i) {
                double mass=0.;
                for (int field=physics::spc_i;field<b.nf;++field) mass+=flux[field];
                flux[physics::rho_i]=mass;
            }
            const auto overdraws=[&](int f) {
                return flux[f]>speed*donor_l[f] || -flux[f]>speed*donor_r[f];
            };
            bool fallback=overdraws(physics::rho_i) || overdraws(physics::tau_i);
            for (int field=physics::spc_i;!fallback && field<b.nf;++field) fallback=overdraws(field);
            if (fallback) {
                double donor_speed;
                good=point_flux<physics>(donor_l,donor_r,b.nf,dim,xyz,v,flux,donor_speed);
                if (good && donor_speed>speed) {
                    speed=donor_speed;
                    for (int field=0;field<b.nf;++field) {
                        left[field]=donor_l[field];
                        right[field]=donor_r[field];
                    }
                }
            }
        }
        if (!good) atomicExch(invalid+slice,1);
    }
    // A single winning thread spills its CFL state per thread block; use a
    // stable normal-plane ordering when equal speeds occur at multiple faces.
    __shared__ double speeds[threads];
    __shared__ int ranks[threads];
    const int local=threadIdx.x;
    speeds[local]=speed; ranks[local]=local;
    __syncthreads();
    for (int step=threads/2;step;step/=2) {
        if (local<step && (speeds[local+step]>speeds[local] ||
            (speeds[local+step]==speeds[local] && ranks[local+step]<ranks[local]))) {
            speeds[local]=speeds[local+step]; ranks[local]=ranks[local+step];
        }
        __syncthreads();
    }
    if (local==ranks[0] && id<b.faces()) {
        double* rec=w.records+(dim*b.groups()+blockIdx.x)*b.record();
        rec[0]=speed; rec[1]=dim;
        for (int j=0;j<3;++j) rec[2+j]=xyz[j];
        for (int field=0;field<b.nf;++field) {rec[5+field]=left[field];rec[5+b.nf+field]=right[field];}
    }
}

__global__ void finish(layout b,double* outputs,double* workspace,const int* invalid) {
    const int slice=blockIdx.x;
    storage w(b,workspace+std::size_t(slice)*b.work());
    double* ts=outputs+std::size_t(slice)*b.output()+3*b.nf*b.faces();
    __shared__ int best;
    if (!threadIdx.x) {
        best=0;
        for (int k=1;k<3*b.groups();++k)
            if (w.records[k*b.record()]>w.records[best*b.record()]) best=k;
    }
    __syncthreads();
    for (int j=threadIdx.x;j<b.record();j+=blockDim.x)
        ts[j]=(j==0 && invalid[slice]) ? -1. : w.records[best*b.record()+j];
}
#ifndef NDEBUG
__global__ void poison(double* v,std::size_t n) {
    for (std::size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=std::size_t(blockDim.x)*gridDim.x)
        v[i]=__longlong_as_double(0x7ff0000000000001LL);
}
#endif
} // namespace

void initialize_eos(int device,const eos_config& config,int species) {
    auto err=cudaSetDevice(device);
    if (err==cudaSuccess) err=cudaMemcpyToSymbol(eos,&config,offsetof(eos_config,mu)+species*sizeof(double));
    if (err==cudaSuccess) err=cudaStreamSynchronize(nullptr);
    if (err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

cudaError_t launch(layout b,int slices,const double* in,double* out,double* tmp,int* invalid,cudaStream_t stream) {
#ifndef NDEBUG
    auto err=cudaMemsetAsync(invalid,0xff,slices*sizeof(int),stream);
    if (err!=cudaSuccess) return err;
#else
    cudaError_t err;
#endif
    err=cudaMemsetAsync(invalid,0,slices*sizeof(int),stream);
    if (err!=cudaSuccess) return err;
    const auto blocks=[slices](int count) {return dim3((count+threads-1)/threads,slices);};
#ifndef NDEBUG
    poison<<<256,threads,0,stream>>>(tmp,std::size_t(slices)*b.work());
    poison<<<256,threads,0,stream>>>(out,std::size_t(slices)*b.output());
#endif
    raw_primitives<<<blocks(b.cells()),threads,0,stream>>>(b,in,tmp,invalid);
    cell_averages<<<blocks(b.inner()),threads,0,stream>>>(b,in,tmp,-1);
    for (int d=0;d<3;++d) {
        cell_averages<<<blocks(4*b.plane()),threads,0,stream>>>(b,in,tmp,d);
        provisional<<<blocks(b.rim_faces()),threads,0,stream>>>(b,d,in,tmp,invalid);
        integrated<<<blocks(b.faces()),threads,0,stream>>>(b,d,in,out,tmp,invalid);
    }
    finish<<<slices,32,0,stream>>>(b,out,tmp,invalid);
    return cudaGetLastError();
}
} // namespace octotiger::ppm4::gpu

#include "ppm4_cuda_variants.cuh"

#ifdef __NVCC__
#pragma nv_diag_pop
#endif
