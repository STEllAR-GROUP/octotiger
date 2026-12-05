// Distributed under the Boost Software License, Version 1.0.
#pragma once

// Included in ppm4_cuda_kernel.cpp to share its EOS constant and scalar
// helpers. The existing kernels remain an independent compiler/timing control.
namespace octotiger::ppm4::gpu {
namespace {
namespace schedules {
struct storage {
    double *raw, *average, *closure, *wl, *wr, *g, *records;
    __device__ storage(layout b,double* tmp,variant mode=variant::baseline,int dim=0) {
        const int nq=b.nf+1;
        const int closures=nq*4*b.plane();
        if (mode==variant::tiled || mode==variant::directions) {
            average=tmp;
            closure=average+nq*b.inner()+dim*closures;
            raw=tmp+b.parallel_averages();
            if (mode==variant::tiled) {
                records=raw;
                wl=wr=g=nullptr;
                return;
            }
            const int span=(3*b.nf+2)*b.rim_faces();
            wl=raw+dim*span;
            wr=wl+nq*b.rim_faces();
            g=wr+nq*b.rim_faces();
            records=raw+3*span;
            return;
        }
        raw=tmp;
        average=raw+nq*b.cells();
        closure=average+nq*b.inner();
        wl=closure+closures;
        wr=wl+nq*b.rim_faces();
        g=wr+nq*b.rim_faces();
        records=g+b.nf*b.rim_faces();
    }
};
template<int N,int NF>
__device__ __forceinline__ layout shape(layout b) {
    return {N ? N : b.n,NF ? NF : b.nf};
}

template<variant Mode=variant::baseline,int N=0,int NF=0>
__global__ void raw_primitives(layout actual, const double* inputs, double* workspace, int* invalid) {
    const layout b=shape<N,NF>(actual);
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=b.cells()) return;
    const axes a=decode(id,b.pitch(),3);
    if (a.outside(b.n,1)==3 || a.outside(b.n,2)>1) return;
    const double* u=inputs+std::size_t(blockIdx.y)*b.input()+id;
    double* raw=workspace+std::size_t(blockIdx.y)*b.work(Mode)+id;
    if constexpr (Mode==variant::directions || Mode==variant::tiled) raw+=b.parallel_averages();
    fields<double> w{raw,b.cells()};
    if (!to_primitive<physics>(fields<const double>{u,b.cells()},w,b.nf)) {
        atomicExch(invalid+blockIdx.y,1);
        for (int f=0; f<=b.nf; ++f) w[f]=NAN;
    }
}

// Centered averages are common to all directions. On shared block faces,
// transform both outer limiting donors with inward one-sided curvatures.
template<variant Mode=variant::baseline,int N=0,int NF=0>
__global__ void cell_averages(layout actual,const double* inputs,double* workspace,int dim) {
    const layout b=shape<N,NF>(actual);
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    // All centered cells and all twelve closure planes depend only on raw
    // primitives, so the simultaneous-direction schedules prepare them together.
    if constexpr (Mode==variant::directions || Mode==variant::tiled) {
        dim=-1;
        if (id>=b.inner()) {
            id-=b.inner();
            dim=id/(4*b.plane());
            if (dim>=3) return;
            id%=4*b.plane();
        }
    }
    const int count=dim<0 ? b.inner() : 4*b.plane();
    if (id>=count) return;
    const double* input=inputs+std::size_t(blockIdx.y)*b.input();
    storage w(b,workspace+std::size_t(blockIdx.y)*b.work(Mode),Mode,dim<0 ? 0 : dim);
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

__device__ __forceinline__ void provisional_face(layout b,int dim,face f,int plane_pos,
        const double* input,storage w,int pos,int plane_stride,int* invalid) {
    const axes a=f.coords(dim);
    const int cell=a.index(b.pitch(),3), s=stride(b.pitch(),dim);
    const int mid=a.index(b.n+4,2), ds=stride(b.n+4,dim);
    const bool block_face=f.n==0 || f.n==b.n;
    const int pl=plane_pos+(f.n==b.n ? 2*b.plane() : 0);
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
        w.wl[field*plane_stride+pos]=ql[field];
        w.wr[field*plane_stride+pos]=qr[field];
    }
    to_trace(ql,left,input+cell-s,b.nf,b.cells(),dim);
    to_trace(qr,right,input+cell,b.nf,b.cells(),dim);
    double xyz[3],v,speed;
    face_position(b,a,dim,input,xyz,v);
    fields<double> out{w.g+pos,plane_stride};
    if (!point_flux<physics>(left,right,b.nf,dim,v,out,speed)) {
        const fields<const double> donor_l{input+cell-s,b.cells()}, donor_r{input+cell,b.cells()};
        if (!point_flux<physics>(donor_l,donor_r,b.nf,dim,v,out,speed)) {
            atomicExch(invalid,1);
            for (int field=0;field<b.nf;++field) out[field]=NAN;
        }
    }
}


template<variant Mode=variant::baseline,int N=0,int NF=0>
__global__ void provisional(layout actual,int dim,const double* inputs,double* workspace,int* invalid) {
    const layout b=shape<N,NF>(actual);
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=b.rim_faces()) return;
    if constexpr (Mode==variant::directions) dim=blockIdx.z;
    const face f=decode_face(id,b.n,1);
    if (corner(f.y,f.z,b.n)) return;
    const int slice=blockIdx.y;
    storage w(b,workspace+std::size_t(slice)*b.work(Mode),Mode,dim);
    provisional_face(b,dim,f,id%b.plane(),inputs+std::size_t(slice)*b.input(),
        w,id,b.rim_faces(),invalid+slice);
}

__device__ __forceinline__ void integrated_face(layout b,int dim,face f,int id,
        const double* in,double* out,storage w,int pos,int width,int plane_stride,
        int* invalid,double* left,double* right,double* xyz,double& speed) {
    const axes a=f.coords(dim);
    const int cell=a.index(b.pitch(),3),low=cell-stride(b.pitch(),dim);
    double q[max_fields+1];
    for (int side=0;side<2;++side) {
        for (int field=0;field<=b.nf;++field) {
            const double* avg=(side ? w.wr : w.wl)+field*plane_stride+pos;
            q[field]=avg[0]-transverse(avg,width,1)/24.;
        }
        to_trace(q,side ? right : left,in+(side ? cell : low),b.nf,b.cells(),dim);
    }
    double v;
    face_position(b,a,dim,in,xyz,v);
    fields<double> flux{out+(dim*b.nf)*b.faces()+id,b.faces()};
    bool good=point_flux<physics>(left,right,b.nf,dim,v,flux,speed);
    const fields<const double> donor_l{in+low,b.cells()},donor_r{in+cell,b.cells()};
    if (!good) {
        for (int field=0;field<b.nf;++field) {
            left[field]=donor_l[field];
            right[field]=donor_r[field];
        }
        good=point_flux<physics>(left,right,b.nf,dim,v,flux,speed);
    }
    if (good) {
        for (int field=0;field<b.nf;++field) {
            const double* g=w.g+field*plane_stride+pos;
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
            good=point_flux<physics>(donor_l,donor_r,b.nf,dim,v,flux,donor_speed);
            if (good && donor_speed>speed) {
                speed=donor_speed;
                for (int field=0;field<b.nf;++field) {
                    left[field]=donor_l[field];
                    right[field]=donor_r[field];
                }
            }
        }
    }
    if (!good) atomicExch(invalid,1);
}

template<bool Tile=false>
__device__ __forceinline__ void save_cfl(layout b,int dim,int id,double speed,const double* xyz,
        const double* left,const double* right,double* rec) {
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
        if constexpr (Tile) rec[b.record()]=dim*b.faces()+id;
        rec[0]=speed; rec[1]=dim;
        for (int j=0;j<3;++j) rec[2+j]=xyz[j];
        for (int field=0;field<b.nf;++field) {rec[5+field]=left[field];rec[5+b.nf+field]=right[field];}
    }
}


template<variant Mode=variant::baseline,int N=0,int NF=0>
__global__ void integrated(layout actual,int dim,const double* inputs,double* outputs,double* workspace,int* invalid) {
    const layout b=shape<N,NF>(actual);
    const int id=blockIdx.x*blockDim.x+threadIdx.x, slice=blockIdx.y;
    if constexpr (Mode==variant::directions) dim=blockIdx.z;
    storage w(b,workspace+std::size_t(slice)*b.work(Mode),Mode,dim);
    double left[max_fields],right[max_fields],xyz[3],speed=-1.;
    if (id<b.faces()) {
        const face f=decode_face(id,b.n,0);
        integrated_face(b,dim,f,id,inputs+std::size_t(slice)*b.input(),
            outputs+std::size_t(slice)*b.output(),w,face_slot(f,b.n,1),b.n+2,b.rim_faces(),
            invalid+slice,left,right,xyz,speed);
    }
    save_cfl(b,dim,id,speed,xyz,left,right,w.records+(dim*b.groups()+blockIdx.x)*b.record());
}

// Each block owns one transverse tile. Its Cartesian halo supplies both face
// deconvolutions, so the provisional solves never leave shared memory.
__global__ void tiled_faces(layout b,const double* inputs,double* outputs,double* workspace,int* invalid) {
    const int slice=blockIdx.y,dim=blockIdx.z,group=blockIdx.x,tid=threadIdx.x;
    const int tile=b.tile_width(),across=b.tiles_across(),width=tile+2,area=width*width;
    const int normal=group/(across*across);
    const int oy=(group/across%across)*tile, oz=(group%across)*tile;
    storage w(b,workspace+std::size_t(slice)*b.work(variant::tiled),variant::tiled,dim);
    extern __shared__ double local[];
#ifndef NDEBUG
    for (int i=tid;i<(3*b.nf+2)*area;i+=blockDim.x)
        local[i]=__longlong_as_double(0x7ff0000000000001LL);
    __syncthreads();
#endif
    w.wl=local; w.wr=w.wl+(b.nf+1)*area; w.g=w.wr+(b.nf+1)*area;
    const double* input=inputs+std::size_t(slice)*b.input();
    if (tid<area) {
        const int y=tid/width-1,z=tid%width-1;
        const face f{normal,oy+y,oz+z};
        if (!corner(y,z,tile) && f.y<=b.n && f.z<=b.n && !corner(f.y,f.z,b.n))
            provisional_face(b,dim,f,(f.y+1)*(b.n+2)+f.z+1,input,w,tid,area,invalid+slice);
    }
    __syncthreads();
    double left[max_fields],right[max_fields],xyz[3],speed=-1.;
    int id=b.faces();
    if (tid<tile*tile) {
        const int y=tid/tile,z=tid%tile;
        const face f{normal,oy+y,oz+z};
        if (f.y<b.n && f.z<b.n) {
            id=face_slot(f,b.n,0);
            integrated_face(b,dim,f,id,input,outputs+std::size_t(slice)*b.output(),w,
                (y+1)*width+z+1,width,area,invalid+slice,left,right,xyz,speed);
        }
    }
    save_cfl<true>(b,dim,id,speed,xyz,left,right,
        w.records+(dim*b.tile_groups()+group)*(b.record()+1));
}

template<variant Mode=variant::baseline>
__global__ void finish(layout b,double* outputs,double* workspace,const int* invalid) {
    const int slice=blockIdx.x;
    storage w(b,workspace+std::size_t(slice)*b.work(Mode),Mode);
    const int groups=Mode==variant::tiled ? b.tile_groups() : b.groups();
    const int record=b.record()+(Mode==variant::tiled);
    double* ts=outputs+std::size_t(slice)*b.output()+3*b.nf*b.faces();
    __shared__ int best;
    if (!threadIdx.x) {
        best=0;
        for (int k=1;k<3*groups;++k) {
            const double a=w.records[k*record], old=w.records[best*record];
            if (a>old || (Mode==variant::tiled && a==old &&
                w.records[k*record+b.record()]<w.records[best*record+b.record()])) best=k;
        }
    }
    __syncthreads();
    for (int j=threadIdx.x;j<b.record();j+=blockDim.x)
        ts[j]=(j==0 && invalid[slice]) ? -1. : w.records[best*record+j];
}
template<int N,int NF>
void launch_specialized(layout b,int slices,const double* in,double* out,double* tmp,int* invalid,cudaStream_t stream) {
    constexpr auto mode=variant::specialized;
    const auto blocks=[slices](int count) {return dim3((count+threads-1)/threads,slices);};
    raw_primitives<mode,N,NF><<<blocks(b.cells()),threads,0,stream>>>(b,in,tmp,invalid);
    cell_averages<mode,N,NF><<<blocks(b.inner()),threads,0,stream>>>(b,in,tmp,-1);
    for (int d=0;d<3;++d) {
        cell_averages<mode,N,NF><<<blocks(4*b.plane()),threads,0,stream>>>(b,in,tmp,d);
        provisional<mode,N,NF><<<blocks(b.rim_faces()),threads,0,stream>>>(b,d,in,tmp,invalid);
        integrated<mode,N,NF><<<blocks(b.faces()),threads,0,stream>>>(b,d,in,out,tmp,invalid);
    }
    finish<<<slices,32,0,stream>>>(b,out,tmp,invalid);
}

#ifndef NDEBUG
template<variant Mode>
__global__ void poison_reused_workspace(layout b,double* tmp) {
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    const int count=b.work(Mode)-b.parallel_averages();
    if (id<count) tmp[std::size_t(blockIdx.y)*b.work(Mode)+b.parallel_averages()+id]
        =__longlong_as_double(0x7ff0000000000001LL);
}
#endif

template<variant Mode>
void launch_parallel(layout b,int slices,const double* in,double* out,double* tmp,int* invalid,cudaStream_t stream) {
    const auto blocks=[slices](int count,int directions=1) {
        return dim3((count+threads-1)/threads,slices,directions);
    };
    raw_primitives<Mode><<<blocks(b.cells()),threads,0,stream>>>(b,in,tmp,invalid);
    cell_averages<Mode><<<blocks(b.inner()+12*b.plane()),threads,0,stream>>>(b,in,tmp,-1);
#ifndef NDEBUG
    poison_reused_workspace<Mode><<<blocks(b.work(Mode)-b.parallel_averages()),threads,0,stream>>>(b,tmp);
#endif
    if constexpr (Mode==variant::directions) {
        provisional<Mode><<<blocks(b.rim_faces(),3),threads,0,stream>>>(b,0,in,tmp,invalid);
        integrated<Mode><<<blocks(b.faces(),3),threads,0,stream>>>(b,0,in,out,tmp,invalid);
    } else {
        const int width=b.tile_width()+2;
        const auto shared=std::size_t(3*b.nf+2)*width*width*sizeof(double);
        tiled_faces<<<dim3(b.tile_groups(),slices,3),threads,shared,stream>>>(b,in,out,tmp,invalid);
    }
    finish<Mode><<<slices,32,0,stream>>>(b,out,tmp,invalid);
}
} // namespace schedules
} // namespace

cudaError_t launch(variant choice,layout b,int slices,const double* in,double* out,double* tmp,
        int* invalid,cudaStream_t stream) {
    if (choice==variant::baseline) return launch(b,slices,in,out,tmp,invalid,stream);
    if (choice==variant::tiled && !b.tile_width()) choice=variant::directions;
#ifndef NDEBUG
    auto err=cudaMemsetAsync(invalid,0xff,slices*sizeof(int),stream);
    if (err!=cudaSuccess) return err;
    poison<<<256,threads,0,stream>>>(tmp,std::size_t(slices)*b.work(choice));
    poison<<<256,threads,0,stream>>>(out,std::size_t(slices)*b.output());
#else
    cudaError_t err;
#endif
    err=cudaMemsetAsync(invalid,0,slices*sizeof(int),stream);
    if (err!=cudaSuccess) return err;
    switch (choice) {
    case variant::directions:
        schedules::launch_parallel<variant::directions>(b,slices,in,out,tmp,invalid,stream);
        break;
    case variant::tiled:
        schedules::launch_parallel<variant::tiled>(b,slices,in,out,tmp,invalid,stream);
        break;
    case variant::specialized: {
#ifdef OCTOTIGER_GRIDDIM
        constexpr int n=OCTOTIGER_GRIDDIM;
#else
        constexpr int n=8;
#endif
        // Fixed one-species and configured maximum-species builds allow
        // NVCC to scalarize the local Riemann and limiter state arrays.
        if (b.n!=n) schedules::launch_specialized<0,0>(b,slices,in,out,tmp,invalid,stream);
        else if (b.nf==species_begin+1) schedules::launch_specialized<n,species_begin+1>(b,slices,in,out,tmp,invalid,stream);
        else if (b.nf==max_fields) schedules::launch_specialized<n,max_fields>(b,slices,in,out,tmp,invalid,stream);
        else schedules::launch_specialized<n,0>(b,slices,in,out,tmp,invalid,stream);
        break;
    }
    default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
} // namespace octotiger::ppm4::gpu
