// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/gravity/pan_ldg_operator.hpp"
#include "octotiger/unitiger/pan_dg_gravity.hpp"
#include "octotiger/unitiger/pan_dg_gravity_operator.hpp"
#include "octotiger/unitiger/pan_dg_poisson.hpp"
#include "octotiger/unitiger/pan_dg_octree_rhs.hpp"

#include <cuda_runtime.h>
#include "pan_periodic_time_cuda.cuh"
#include "octotiger/unitiger/pan_periodic_fv.hpp"
#include "octotiger/unitiger/pan_dg_cuda.hpp"
#include "octotiger/unitiger/pan_dg_oe.hpp"
#include "octotiger/unitiger/pan_linear.hpp"
#include "octotiger/unitiger/pan_subcell_flux.hpp"
#include "octotiger/unitiger/pan_nodes.hpp"
#include <type_traits>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

namespace octotiger::pan_dg {
namespace {
constexpr int threads = 128;
constexpr int volume_nodes = nq*nq*nq, face_nodes = nq*nq;
constexpr int surface_nodes = 6*face_nodes, nodes = volume_nodes + surface_nodes;
using size_type = std::size_t;

void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
struct release { void operator()(void* p) const { cudaFree(p); } };
template<class T> using buffer = std::unique_ptr<T,release>;

#ifndef NDEBUG
__global__ void poison(double* out, size_type count) {
    const size_type i = size_type(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i<count) out[i] = __longlong_as_double(0x7ff0000000000001LL);
}
#endif
int blocks(size_type count) {
    return static_cast<int>((count+threads-1)/threads);
}
template<class T> buffer<T> allocate(size_type count) {
    T* ptr;
    check(cudaMalloc(&ptr,count*sizeof(T)));
    buffer<T> result(ptr);
#ifndef NDEBUG
    if constexpr (std::is_same_v<T,double>) {
        poison<<<blocks(count),threads>>>(ptr,count);
        check(cudaGetLastError());
    } else if constexpr (std::is_integral_v<T>) {
        check(cudaMemset(ptr,0xff,count*sizeof(T)));
    }
#endif
    return result;
}
void copy_to_device(double* out, const double* in, size_type count) {
    check(cudaMemcpy(out,in,sizeof(double)*count,cudaMemcpyHostToDevice));
}

struct quadrature {
    node_rule rule;
    double basis_value[modes][nodes];
    double derivative_value[3][modes][volume_nodes];
    double w[volume_nodes], face_w[surface_nodes];
};

constexpr quadrature make_quadrature(node_rule rule=node_rule::legendre) {
    quadrature table{};
    table.rule=rule;
    for (int q=0; q<nodes; ++q) {
        double xyz[3]{};
        if (q<volume_nodes) {
            const int a=q/face_nodes,b=q/nq%nq,c=q%nq;
            xyz[0]=node(a,rule); xyz[1]=node(b,rule); xyz[2]=node(c,rule);
            table.w[q]=weight(a,rule)*weight(b,rule)*weight(c,rule)*0.125;
        } else {
            const int index=q-volume_nodes, side=index/face_nodes, d=side/2;
            const int a=index/nq%nq, b=index%nq;
            xyz[d]=(side&1) ? 1.0 : -1.0;
            xyz[(d+1)%3]=node(a,rule); xyz[(d+2)%3]=node(b,rule);
            table.face_w[index]= -xyz[d]*weight(a,rule)*weight(b,rule)*0.25;
        }
        for (int m=0; m<modes; ++m) {
            table.basis_value[m][q]=basis(m,xyz[0],xyz[1],xyz[2]);
            if (q<volume_nodes) for (int d=0; d<3; ++d)
                table.derivative_value[d][m][q]=derivative(m,d,xyz[0],xyz[1],xyz[2]);
        }
    }
    return table;
}

// Read-only global storage is shared by all leaf launches on a device.
__device__ const quadrature leaf_gauss=make_quadrature(node_rule::legendre);
__device__ const quadrature leaf_lobatto=make_quadrature(node_rule::lobatto);
__device__ const quadrature* leaf_table(node_rule rule) {
    return rule==node_rule::legendre ? &leaf_gauss : &leaf_lobatto;
}

__device__ double evaluate(const double* modal, const quadrature& table,
        size_type cells, size_type c, int q) {
    double value=modal[c];
    for (int m=1; m<modes; ++m) value+=modal[m*cells+c]*table.basis_value[m][q];
    return value;
}
__device__ double gradient_pressure(const double* pe, const quadrature& table,
        size_type cells, size_type c, int q, int axis, double inv_dx) {
    double value=0;
    for (int m=1; m<modes; ++m)
        value+=pe[m*cells+c]*table.derivative_value[axis][m][q];
    return 2*inv_dx*value;
}

__global__ void energy_projection(const double* state, const double* phi, double* energy,
        const quadrature* table, size_type cells, double mean, double sign,
        const double* rho_eq,const double* phi_eq) {
    if (!table) table=leaf_table(node_rule::legendre);
    __shared__ double product[volume_nodes];
    const int q=threadIdx.x;
    const size_type c=blockIdx.x;
    if (q<volume_nodes) {
        const double r=evaluate(state,*table,cells,c,q),v=evaluate(phi,*table,cells,c,q);
        const double r0=evaluate(rho_eq,*table,cells,c,q),v0=evaluate(phi_eq,*table,cells,c,q);
        product[q]=.5*((r-r0)*v+(r0-mean)*(v-v0))*table->w[q];
    }
    __syncthreads();
    if (q<modes) {
        double value=0;
        for (int v=0; v<volume_nodes; ++v) value+=product[v]*table->basis_value[q][v];
        const size_type i=q*cells+c;
        energy[i]=state[4*modes*cells+i]+sign*inv_mass(q)*value;
    }
}

struct gravity_data {
    const double *rho_eq, *p_eq, *phi, *g_delta, *g_eq, *phi_dot, *g_dot;
};
// The first pass returns the weak continuity residual for the dotted Poisson
// solve, including exactly the same HLLC flux as the conservative update.
// Volume integral of the stationary binding term subtracted in the RK state.
__global__ void binding_means(const double* rho,const double* phi,double* binding,size_type cells,double mean) {
    const size_type c=size_type(blockIdx.x)*blockDim.x+threadIdx.x;
    if (c>=cells) return;
    double sum=(rho[c]-mean)*phi[c];
    for (int m=1;m<modes;++m) sum+=rho[m*cells+c]*phi[m*cells+c]/inv_mass(m);
    binding[c]=.5*sum;
}
struct leaf_boundary {
    node_rule rule;
    const double* trace[6];
    int trace_slots;
    const double* wall_phi[6];
    double* outward;
    double* outward_hydro;
    bool outflow;
    bool reference_energy;
    bool has_reference=true;
    bool periodic,euler_only;
    double sw1;
    const octree_rhs_input* fv;
    bool finer[6];
};

__device__ int coordinate(size_type cell,int n,int axis) {
    return int(axis==0 ? cell/n/n : axis==1 ? cell/n%n : cell%n);
}

struct face_point {
    size_type left, right;
    int qleft, qright, axis, side, point, ij, n;
    bool edge;
    const double* ghost;
    int child=-1;
    // At the exterior of a leaf, the neighbor supplied its face polynomial.
    // A physical wall reflects the interior state and its normal momentum.
    template<bool octree>
    __device__ double value(bool from_right, const double* field, int slot,
            const quadrature* table, size_type cells) const {
        if constexpr (octree) {
            if (edge && from_right==bool(side&1)) {
                if (ghost) return face_trace(ghost,slot,ij,n,node(point/nq,table->rule),node(point%nq,table->rule));
                const double inside = evaluate(field,*table,cells,from_right ? left : right,
                    from_right ? qleft : qright);
                return slot==axis+1 ? -inside : inside;
            }
        }
        if constexpr (octree) if (child>=0) {
            double x[3];
            x[axis]=(side&1) ? 1 : -1;
            x[(axis+1)%3]=(node(point/nq,table->rule)+(child/2 ? 1 : -1))*0.5;
            x[(axis+2)%3]=(node(point%nq,table->rule)+(child%2 ? 1 : -1))*0.5;
            double value=field[from_right ? right : left];
            for (int m=1;m<modes;++m)
                value+=field[m*cells+(from_right ? right : left)]*basis(m,x[0],x[1],x[2]);
            return value;
        }
        return evaluate(field,*table,cells,from_right ? right : left,from_right ? qright : qleft);
    }
};

template<bool mass_only,bool octree,bool dual=false>
__device__ void numerical_face(const face_point& face,const double* state,const double* gas,
        gravity_data grav,const quadrature* table,size_type cells,double mean_ratio,
        double gamma,double four_pi_G,const leaf_boundary& boundary,double* ff) {
    const int side=face.side,axis=face.axis,n=face.n;
    const bool high=side&1;
    const size_type length=modes*cells;
        double ul[fields+int(dual)],ur[fields+int(dual)];
        for (int f=0; f<fields+int(dual); ++f) {
            const auto* field=f==4 ? gas : state+f*length;
            ul[f]=face.value<octree>(false,field,f,table,cells);
            ur[f]=face.value<octree>(true,field,f,table,cells);
        }
        const double pl=!boundary.has_reference || boundary.euler_only ? 1 : face.value<octree>(false,grav.p_eq,5,table,cells);
        const double pr=!boundary.has_reference || boundary.euler_only ? 1 : face.value<octree>(true,grav.p_eq,5,table,cells);
        const bool balanced=boundary.has_reference && boundary.reference_energy;
        if (octree && face.edge && !face.ghost && boundary.outflow) {
            const auto* inside=high ? ul : ur;
            if constexpr (dual) dual_diode_flux(inside,axis,high,gamma,boundary.sw1,ff);
            else diode_flux(inside,axis,high,gamma,ff);
            if (balanced) {
                const double ref=high ? pl : pr,v=inside[axis+1];
                const double advective=(high ? v : -v)<0 ? 0.0 : v*v/inside[0];
                ff[axis+1]=advective+pressure_perturbation(inside,ref,gamma)+(1-mean_ratio)*(gamma-1)*ref;
            }
        } else {
            if constexpr (dual) dual_hllc(ul,ur,axis,gamma,boundary.sw1,ff);
            else if (balanced) equilibrium_hllc(ul,ur,pl,pr,axis,gamma,mean_ratio,ff);
            else if (boundary.euler_only || !boundary.has_reference) hllc(ul,ur,axis,gamma,ff);
            else gravity_hllc(ul,ur,pl,pr,axis,gamma,ff);
            if (octree && face.edge && !face.ghost) {
                ff[0]=ff[4]=0;
                if constexpr (dual) ff[5]=0;
            }
        }
        if constexpr (!mass_only) {
            if (boundary.euler_only) return;
            double ph=face.value<octree>(false,grav.phi,6,table,cells);
            double pd=face.value<octree>(false,grav.phi_dot,8,table,cells);
            double gh=face.value<octree>(true,grav.g_eq+axis*length,7,table,cells);
            double gd=face.value<octree>(true,grav.g_dot+axis*length,9,table,cells);
            if constexpr (!octree) gh+=evaluate(grav.g_delta+axis*length,*table,cells,face.right,face.qright);
            if (octree && face.edge && !face.ghost) {
                // Dirichlet LDG boundary flux with C11=1. At the wall both
                // Riemann states have the same interior gravitational traces.
                if (const auto* wall=boundary.wall_phi[side]) {
                    const auto x=node(face.point/nq,table->rule), y=node(face.point%nq,table->rule);
                    const double prescribed=face_trace(wall,0,face.ij,n,x,y);
                    const double prescribed_dot=face_trace(wall,1,face.ij,n,x,y);
                    const double normal=high ? 1 : -1;
                    gh+=normal*(prescribed-ph);
                    gd+=normal*(prescribed_dot-pd);
                    ph=prescribed;
                    pd=prescribed_dot;
                }
            } else {
                // Interior alternating LDG traces share the gradient jump
                // penalty used by the Poisson operator.
                gh+=face.value<octree>(true,grav.phi,6,table,cells)-ph;
                gd+=face.value<octree>(true,grav.phi_dot,8,table,cells)-pd;
            }
            if (boundary.has_reference && !balanced) ff[axis+1]-=mean_ratio*equilibrium_face_pressure(pl,pr);
            ff[4]+=gravity_energy_flux(ff[0],ph,gh,pd,gd,four_pi_G);
        }
}

// One block owns the four fine panels of a single coarse cell face. Both
// sides integrate the same ordered Riemann states at the same physical nodes.
template<bool mass_only,bool dual=false>
__global__ void add_mortar(const double* state,const double* gas,double* rhs,gravity_data grav,
        leaf_boundary boundary,int side,int n,size_type cells,double inv_dx,double gamma,double four_pi_G) {
    constexpr int nf=mass_only ? 1 : fields+int(dual);
    __shared__ double fluxes[nf][4*face_nodes];
    const int tid=threadIdx.x,ij=blockIdx.x,axis=side/2,a=(axis+1)%3,b=(axis+2)%3;
    const bool high=side&1;
    const int stride[3]={n*n,n,1};
    const int cell=(high ? n-1 : 0)*stride[axis]+ij/n*stride[a]+ij%n*stride[b];
    if (boundary.fv && boundary.fv->fv.index && boundary.fv->fv.index[cell]>=0) return;
    if (tid<4*face_nodes) {
        const int child=tid/face_nodes,p=tid%face_nodes;
        int panel;
        const int id=mortar_cell(ij,child,n,panel);
        const auto* ghost=boundary.trace[side]+panel*boundary.trace_slots*face_modes*n*n;
        face_point point{size_type(cell),size_type(cell),0,0,axis,side,p,id,n,true,ghost,child};
        const double ratio=mass_only || boundary.euler_only || !boundary.has_reference ? 1 : state[cell]/grav.rho_eq[cell];
        double ff[fields+int(dual)];
        if (boundary.fv && subcell_interface(*boundary.fv,cell,side,child).active())
            for (int f=0;f<nf;++f) ff[f]=0;
        else numerical_face<mass_only,true,dual>(point,state,gas,grav,leaf_table(boundary.rule),cells,ratio,gamma,four_pi_G,boundary,ff);
        for (int f=0;f<nf;++f) fluxes[f][tid]=(high ? -1 : 1)*weight(p/nq,boundary.rule)*weight(p%nq,boundary.rule)*ff[f]/16;
    }
    __syncthreads();
    if (tid<nf*modes) {
        const int f=tid/modes,m=tid%modes;
        double sum=0;
        for (int k=0;k<4*face_nodes;++k) {
            const int child=k/face_nodes,p=k%face_nodes;
            const double x=(node(p/nq,boundary.rule)+(child/2 ? 1 : -1))*0.5;
            const double y=(node(p%nq,boundary.rule)+(child%2 ? 1 : -1))*0.5;
            sum+=fluxes[f][k]*legendre(degree(m,a),x)*legendre(degree(m,b),y);
        }
        rhs[tid*cells+cell]+=inv_mass(m)*inv_dx*(high || !(degree(m,axis)&1) ? sum : -sum);
    }
}

template<bool mass_only,bool octree=false,bool dual=false>
__global__ void stage(const double* state, const double* gas, const double* base, double* next,
        const quadrature* table, gravity_data grav, int n, size_type cells, double inv_dx,
        double gamma, double four_pi_G, double dt, double beta, leaf_boundary boundary={}) {
    constexpr int nf=mass_only ? 1 : fields+int(dual);
    __shared__ double volume[3][nf][volume_nodes], surface[nf][surface_nodes];
    __shared__ double source[mass_only ? 1 : 3][mass_only ? 1 : volume_nodes];
    const unsigned q=threadIdx.x;
    const size_type c=blockIdx.x, length=modes*cells;
    if (!table) table=leaf_table(boundary.rule);
    if constexpr (octree) if (boundary.fv && boundary.fv->fv.index && boundary.fv->fv.index[c]>=0) {
        if (!q && boundary.outward) boundary.outward[c]=0;
        if (q<4 && boundary.outward_hydro) boundary.outward_hydro[q*cells+c]=0;
        return;
    }
    const double mean_ratio=mass_only || boundary.euler_only || !boundary.has_reference ? 1.0 : state[c]/grav.rho_eq[c];
    if (q<volume_nodes) {
        if constexpr (mass_only) {
            for (int d=0; d<3; ++d)
                volume[d][0][q]=evaluate(state+(d+1)*length,*table,cells,c,q)*table->w[q];
        } else {
            double u[fields+int(dual)];
            for (int f=0; f<fields-1; ++f) u[f]=evaluate(state+f*length,*table,cells,c,q);
            u[4]=evaluate(gas,*table,cells,c,q);
            double inv,p;
            if constexpr (dual) {
                u[5]=evaluate(state+5*length,*table,cells,c,q);
                inv=1.0/u[0]; p=dual_pressure(u,inv,gamma,boundary.sw1);
            }
            if (boundary.euler_only) {
                for (int d=0;d<3;++d) {
                    double fv[nf];
                    if constexpr (dual) dual_flux(u,d,inv,p,fv);
                    else flux(u,d,gamma,fv);
                    source[d][q]=0;
                    for (int f=0;f<nf;++f) volume[d][f][q]=fv[f]*table->w[q];
                }
            } else {
            const double ref=boundary.has_reference ? evaluate(grav.p_eq,*table,cells,c,q) : 0.;
            const bool balanced=boundary.has_reference && boundary.reference_energy;
            const double scale=balanced ? gamma-1 : 1;
            const double pe=scale*ref;
            const double re=boundary.has_reference ? evaluate(grav.rho_eq,*table,cells,c,q) : 0.;
            const double phi=evaluate(grav.phi,*table,cells,c,q);
            const double phi_dot=evaluate(grav.phi_dot,*table,cells,c,q);
            for (int d=0; d<3; ++d) {
                double fv[nf];
                if constexpr (dual) dual_flux(u,d,inv,p,fv);
                else flux(u,d,gamma,fv);
                const double gd=boundary.has_reference ? evaluate(grav.g_delta+d*length,*table,cells,c,q) : 0.;
                const double g=(octree ? 0.0 : gd)+evaluate(grav.g_eq+d*length,*table,cells,c,q);
                const double gdot=evaluate(grav.g_dot+d*length,*table,cells,c,q);
                const double force=boundary.has_reference ? gravity_momentum_source(u[0],re,mean_ratio,
                    scale*gradient_pressure(grav.p_eq,*table,cells,c,q,d,inv_dx),gd) : -u[0]*g;
                source[d][q]=table->w[q]*force;
                if (balanced)
                    fv[d+1]=u[d+1]*u[d+1]/u[0]+pressure_perturbation(u,ref,gamma)+(1-mean_ratio)*pe;
                else if (boundary.has_reference) fv[d+1]-=mean_ratio*pe;
                fv[4]+=gravity_energy_flux(fv[0],phi,g,phi_dot,gdot,four_pi_G);
                for (int f=0; f<nf; ++f) volume[d][f][q]=fv[f]*table->w[q];
            }
            }
        }
    }
    if (q<surface_nodes) {
        const int side=q/face_nodes, axis=side/2;
        const bool high=side&1;
        const size_type other=ldg_neighbor(n,c,axis,high);
        const size_type left=high ? c : other, right=high ? other : c;
        const int qleft=volume_nodes+(side|1)*face_nodes+q%face_nodes, qright=qleft-face_nodes;
        face_point face{left,right,qleft,qright,axis,side,int(q%face_nodes),0,n,false,nullptr};
        if constexpr (octree) {
            face.edge=!boundary.periodic && coordinate(c,n,axis)==(high ? n-1 : 0);
            face.ghost=boundary.trace[side];
            face.ij=coordinate(c,n,(axis+1)%3)*n+coordinate(c,n,(axis+2)%3);
        }
        double ff[fields+int(dual)];
        if (octree && ((face.edge && boundary.finer[side]) ||
                (boundary.fv && subcell_interface(*boundary.fv,int(c),side).active()))) {
            for (int f=0;f<nf;++f) ff[f]=0;
        } else numerical_face<mass_only,octree,dual>(face,state,gas,grav,table,cells,mean_ratio,
            gamma,four_pi_G,boundary,ff);
        for (int f=0; f<nf; ++f) surface[f][q]=table->face_w[q]*ff[f];
    }
    __syncthreads();
    if constexpr (octree && !mass_only) {
        if ((q==4 && boundary.outward) || (q<4 && boundary.outward_hydro)) {
            double escaped=0;
            for (int side=0;side<6;++side) {
                if (boundary.periodic || boundary.trace[side] || coordinate(c,n,side/2)!=(side%2 ? n-1 : 0)) continue;
                for (int v=0;v<face_nodes;++v) {
                    const int p=side*face_nodes+v;
                    escaped-=surface[q][p];
                    if (!boundary.euler_only && boundary.has_reference && q==side/2+1) escaped-=mean_ratio*(boundary.reference_energy ? gamma-1 : 1)*table->face_w[p]*
                        evaluate(grav.p_eq,*table,cells,c,volume_nodes+p);
                }
            }
            double* total=q==4 ? boundary.outward : boundary.outward_hydro+q*cells;
            total[c]=escaped/(inv_dx*inv_dx);
        }
    }
    if (q<nf*modes) {
        const int f=q/modes, m=q%modes;
        double residual=0;
        for (int d=0; d<3; ++d) {
            if (degree(m,d)==0) continue;
            for (int v=0; v<volume_nodes; ++v)
                residual+=2*volume[d][f][v]*table->derivative_value[d][m][v];
        }
        for (int s=0; s<surface_nodes; ++s)
            residual+=surface[f][s]*table->basis_value[m][volume_nodes+s];
        residual*=inv_dx;
        if constexpr (!mass_only) {
            if (f>=1 && f<=3)
                for (int v=0; v<volume_nodes; ++v) residual+=source[f-1][v]*table->basis_value[m][v];
        }
        const size_type i=q*cells+c;
        next[i]=inv_mass(m)*residual;
    }
}

__global__ void fv_internal(octree_rhs_input leaf) {
    const int id=blockIdx.x;
    for (int s=threadIdx.x;s<343;s+=blockDim.x) subcell_internal(leaf,id,s);
}
__global__ void fv_faces(octree_rhs_input v,int side,double* rhs,double* escaped,double* hydro) {
    const int cell=blockIdx.x,tid=threadIdx.x,nf=v.euler_only || v.phi_dot ? fields+int(v.dual_energy) : 1;
    const int cells=v.n*v.n*v.n;
    const auto base=subcell_interface(v,cell,side);
    const bool split=base.external && v.finer[side];
    __shared__ double data[fields+1][49],normal[49];
    for (int k=0;k<(split?4:1);++k) {
        const auto face=split?subcell_interface(v,cell,side,k):base;
        if (!face.active()) continue;
        if (tid<49) {
            double f[fields+1],pe;
            hybrid_flux(v,face,tid,f,pe);
            for (int a=0;a<nf;++a) data[a][tid]=f[a];
            if (face.wall && hydro && nf>1) normal[tid]=f[face.axis+1]+hybrid_ratio(v,face,tid)*pe;
        }
        __syncthreads();
        if (face.id>=0) {
            for (int i=tid;i<nf*49;i+=blockDim.x)
                hybrid_lift_fv(v,face,data[i/49],i/49,i%49);
        } else if (tid<nf*modes) hybrid_lift_dg(v,face,data[tid/modes],tid/modes,tid%modes,rhs);
        if (face.wall && nf>1 && ((tid==4 && escaped)||(tid<4 && hydro))) {
            double sum=0;const auto* row=tid==face.axis+1?normal:data[tid];
            for (int b=0;b<49;++b) sum+=row[b];
            const double w=(side&1 ? 1 : -1)*v.dx*v.dx/49;
            if (tid==4) escaped[cell]+=w*sum;else hydro[tid*cells+cell]+=w*sum;
        }
        __syncthreads();
    }
}
__global__ void fv_restore_rhs(octree_rhs_input v,double* rhs) {
    const int id=blockIdx.x,tid=threadIdx.x,stride=fields+int(v.dual_energy);
    const int nf=v.euler_only || v.phi_dot ? stride : 1;
    __shared__ double means[fields+1];
    if (tid<nf) means[tid]=subcell_mean(v.fv.rhs+(id*stride+tid)*343);
    __syncthreads();
    if (tid>=nf*modes) return;
    const int f=tid/modes,m=tid%modes;
    const auto* sub=v.fv.rhs+(id*stride+f)*343;
    const double mean=means[f];
    double result=mean;
    if (m) {
        double sum=0;
        for (int s=0;s<343;++s) sum+=(sub[s]-mean)*subcell_dual(m,s/49,s/7%7,s%7);
        result=sum/343;
    }
    rhs[tid*v.n*v.n*v.n+v.fv.selected[id]]=result;
}

// Keep density fixed after its Poisson solve. The thermal anchor has the
// cell-mean velocity and gas energy per unit mass at each local density.
template<bool density_only>
__global__ void limit_stage(double* state,double* gas,const quadrature* table,size_type cells,
        double gamma,int* invalid,node_rule rule,const int* selected=nullptr) {
    if (!table) table=leaf_table(node_rule::legendre);
    __shared__ double factors[threads];
    const int t=threadIdx.x;
    const size_type cell=selected ? selected[blockIdx.x] : blockIdx.x,span=modes*cells;
    double mean[fields];
    mean[0]=state[cell];
    if constexpr (!density_only) {
        for (int f=1;f<4;++f) mean[f]=state[f*span+cell];
        mean[4]=gas[cell];
    }
    double theta=1;
    if (!(mean[0]>0.) || !isfinite(mean[0])) theta=-1.;
    if constexpr (!density_only) if (!admissible_mean(mean,gamma)) theta=-1;
    for (int q=t;theta>=0 && q<nodes*(1+(rule==node_rule::lobatto));q+=threads) {
        const auto& positivity_table=q<nodes ? *table : *leaf_table(node_rule::lobatto);
        const int point=q%nodes;
        double u[fields];
        u[0]=evaluate(state,positivity_table,cells,cell,point);
        if (!isfinite(u[0])) { theta=-1; break; }
        if constexpr (density_only) {
            const double floor=1.e-12*mean[0];
            if (u[0]<=floor)
                theta=fmin(theta,(1.-128*2.220446049250313e-16)*(mean[0]-floor)/(mean[0]-u[0]));
        } else {
            double anchor[fields];
            if (!(u[0]>0)) { theta=-1; break; }
            anchor[0]=u[0];
            for (int f=1;f<fields;++f) {
                u[f]=evaluate(f==4 ? gas : state+f*span,positivity_table,cells,cell,point);
                anchor[f]=(mean[f]/mean[0])*u[0];
            }
            theta=fmin(theta,positivity_point(anchor,u,gamma));
        }
    }
    factors[t]=theta;
    __syncthreads();
    for (int step=threads/2;step;step/=2) {
        if (t<step) factors[t]=fmin(factors[t],factors[t+step]);
        __syncthreads();
    }
    theta=factors[0];
    if (theta<0) { if (!t) atomicExch(invalid,1); return; }
    if (theta==1) return;
    if constexpr (density_only) {
        if (t>0 && t<modes) state[t*cells+cell]*=theta;
    } else if (t>=modes && t<fields*modes && t%modes) {
        const int f=t/modes;
        const size_type i=(t%modes)*cells+cell;
        double& v=(f==4 ? gas : state+f*span)[i];
        const double anchor=(mean[f]/mean[0])*state[i], next=(1-theta)*anchor+theta*v;
        if (f==4) state[4*span+i]+=next-v;
        v=next;
    }
}

__global__ void positive_euler(double* u,int cells,double gamma,node_rule rule,
        bool cell_major,int* invalid,const int* selected) {
    __shared__ double coeff[fields*modes],factors[threads];
    const int t=threadIdx.x,c=selected ? selected[blockIdx.x] : blockIdx.x;
    const size_type stride=cell_major ? 1 : cells,offset=cell_major ? size_type(c)*fields*modes : c;
    if (t<fields*modes) coeff[t]=u[offset+t*stride];
    __syncthreads();
    double mean[fields];
    for (int f=0;f<fields;++f) mean[f]=coeff[f*modes];
    double theta=1;
    for (int q=t;q<nodes*(1+(rule==node_rule::lobatto));q+=threads) {
        const auto* data=leaf_table(q<nodes ? node_rule::legendre : node_rule::lobatto);
        double point[fields];
        for (int f=0;f<fields;++f) {
            double v=mean[f];
            for (int m=1;m<modes;++m) v+=coeff[f*modes+m]*data->basis_value[m][q%nodes];
            point[f]=v;
        }
        theta=fmin(theta,positivity_point(mean,point,gamma));
    }
    factors[t]=theta;
    __syncthreads();
    for (int s=threads/2;s;s/=2) {
        if (t<s) factors[t]=fmin(factors[t],factors[t+s]);
        __syncthreads();
    }
    if (factors[0]<0) { if (!t) atomicExch(invalid,1); }
    else if (factors[0]<1 && t<fields*modes && t%modes)
        u[offset+t*stride]=factors[0]*coeff[t];
}
__global__ void divide_pressure(double* out,const double* p,size_type count,double gamma) {
    const size_type i=size_type(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i<count) out[i]=p[i]/(gamma-1);
}
__global__ void validate_state(const double* state, const quadrature* table,
        size_type cells, double gamma, int* invalid, node_rule rule) {
    if (!table) table=leaf_table(rule);
    const int q=threadIdx.x;
    const size_type c=blockIdx.x;
    if (q>=nodes) return;
    double u[fields];
    for (int f=0; f<fields; ++f) u[f]=evaluate(state+f*modes*cells,*table,cells,c,q);
    const double p=pressure(u,1/u[0],gamma);
    if (!(u[0]>0 && p>0 && isfinite(u[0]) && isfinite(p))) atomicExch(invalid,1);
}

__device__ double block_sum(double value) {
    __shared__ double partial[threads];
    partial[threadIdx.x]=value;
    __syncthreads();
    for (int stride=threads/2; stride; stride/=2) {
        if (threadIdx.x<stride) partial[threadIdx.x]+=partial[threadIdx.x+stride];
        __syncthreads();
    }
    return partial[0];
}
__global__ void reduce_sum(double* partial, int count) {
    double sum=0;
    for (int i=threadIdx.x; i<count; i+=threads) sum+=partial[i];
    sum=block_sum(sum);
    if (!threadIdx.x) partial[0]=sum;
}
__global__ void mean_partial(const double* a,const double* b,double* out,size_type cells,bool centered) {
    const size_type c=size_type(blockIdx.x)*threads+threadIdx.x;
    const double origin=centered ? a[0]-(b ? b[0] : 0) : 0;
    const double sum=block_sum(c<cells ? (a[c]-(b ? b[c] : 0))-origin : 0);
    if (!threadIdx.x) out[blockIdx.x]=sum;
}
struct mode_weights {
    double inverse_diagonal[modes], mass[modes];
};
__global__ void initialize_cg(const double* rhs,const double* subtract,double mean,double factor,
        double* phi,double* residual,double* partial,size_type cells) {
    const size_type i=size_type(blockIdx.x)*threads+threadIdx.x;
    double contribution=0;
    if (i<modes*cells) {
        const int m=int(i/cells);
        const double value=rhs[i]-(subtract ? subtract[i] : 0);
        const double origin=rhs[0]-(subtract ? subtract[0] : 0);
        const double r=-factor*(m==0 ? (value-origin)-mean : value);
        phi[i]=0; residual[i]=r;
        contribution=m==0 ? r : 0;
    }
    const double sum=block_sum(contribution);
    if (!threadIdx.x) partial[blockIdx.x]=sum;
}
__global__ void derivative_kernel(const double* phi,double* gradient,int n,size_type cells,double inv_dx) {
    const size_type i=size_type(blockIdx.x)*threads+threadIdx.x;
    if (i>=modes*cells) return;
    const int m=int(i/cells);
    for (int d=0; d<3; ++d)
        gradient[d*modes*cells+i]=ldg_gradient(phi,n,inv_dx,i%cells,m,d);
}
__global__ void laplacian_kernel(const double* direction,const double* gradient,double* applied,
        double* partial,int n,size_type cells,double inv_dx,mode_weights weights) {
    const size_type i=size_type(blockIdx.x)*threads+threadIdx.x;
    double contribution=0;
    if (i<modes*cells) {
        const int m=int(i/cells);
        double value=0;
        for (int d=0; d<3; ++d)
            value+=ldg_negative_laplacian_axis(direction,gradient+d*modes*cells,
                n,inv_dx,i%cells,m,d);
        applied[i]=value;
        contribution=direction[i]*value*weights.mass[m];
    }
    const double sum=block_sum(contribution);
    if (!threadIdx.x) partial[blockIdx.x]=sum;
}
__global__ void update_cg(double* phi,double* residual,const double* direction,
        const double* applied,double alpha,double* partial,size_type cells) {
    const size_type i=size_type(blockIdx.x)*threads+threadIdx.x;
    double contribution=0;
    if (i<modes*cells) {
        const int m=int(i/cells);
        phi[i]+=alpha*direction[i];
        const double r=residual[i]-alpha*applied[i];
        residual[i]=r;
        contribution=m==0 ? r : 0;
    }
    const double sum=block_sum(contribution);
    if (!threadIdx.x) partial[blockIdx.x]=sum;
}
__global__ void project_residual(double* residual,const double* sum,size_type cells) {
    const size_type c=size_type(blockIdx.x)*threads+threadIdx.x;
    if (c<cells) residual[c]-=sum[0]/cells;
}
template<bool initial>
__global__ void norm_partial(const double* residual,double* direction,double* partial,
        size_type cells,mode_weights weights) {
    const size_type i=size_type(blockIdx.x)*threads+threadIdx.x;
    double contribution=0;
    if (i<modes*cells) {
        const int m=int(i/cells);
        const double z=weights.inverse_diagonal[m]*residual[i];
        if constexpr (initial) direction[i]=z;
        contribution=z*residual[i]*weights.mass[m];
    }
    const double sum=block_sum(contribution);
    if (!threadIdx.x) partial[blockIdx.x]=sum;
}
__global__ void update_direction(double* direction,const double* residual,double beta,
        size_type cells,mode_weights weights) {
    const size_type i=size_type(blockIdx.x)*threads+threadIdx.x;
    if (i<modes*cells)
        direction[i]=weights.inverse_diagonal[i/cells]*residual[i]+beta*direction[i];
}
__global__ void shift_phi(double* phi,double mean,size_type cells) {
    const size_type c=size_type(blockIdx.x)*threads+threadIdx.x;
    if (c<cells) phi[c]-=mean;
}
__global__ void add_phi(double* phi,const double* eq,size_type length) {
    const size_type i=size_type(blockIdx.x)*threads+threadIdx.x;
    if (i<length) phi[i]+=eq[i];
}

class device_poisson {
    int n_, blocks_;
    size_type cells_;
    double inv_dx_;
    mode_weights weights_;
    buffer<double> residual_, direction_, applied_, partial_;
    double reduced(int count) {
        reduce_sum<<<1,threads>>>(partial_.get(),count);
        double sum;
        check(cudaMemcpy(&sum,partial_.get(),sizeof(double),cudaMemcpyDeviceToHost));
        return sum;
    }
    template<bool initial>
    double projected_norm() {
        reduce_sum<<<1,threads>>>(partial_.get(),blocks(cells_));
        project_residual<<<blocks(cells_),threads>>>(residual_.get(),partial_.get(),cells_);
        norm_partial<initial><<<blocks_,threads>>>(residual_.get(),direction_.get(),partial_.get(),
            cells_,weights_);
        return reduced(blocks_);
    }
public:
    device_poisson(int n,size_type cells,double dx):
        n_(n),blocks_(blocks(modes*cells)),cells_(cells),inv_dx_(1/dx),
        residual_(allocate<double>(modes*cells)),direction_(allocate<double>(modes*cells)),
        applied_(allocate<double>(modes*cells)),partial_(allocate<double>(blocks_)) {
        for (int m=0; m<modes; ++m) {
            weights_.mass[m]=1/inv_mass(m);
            weights_.inverse_diagonal[m]=ldg_inverse_diagonal(m,inv_dx_);
        }
    }
    double mean(const double* a,const double* b=nullptr,bool centered=false) {
        const int groups=blocks(cells_);
        mean_partial<<<groups,threads>>>(a,b,partial_.get(),cells_,centered);
        return reduced(groups)/cells_;
    }
    // The operator image is unused until after the RHS has been copied into
    // the residual. Let the continuity stage write its modal RHS there.
    double* source_workspace() { return applied_.get(); }
    void solve(const double* source,const double* subtract,double coupling,
            double* phi,double* gradient) {
        // Center the constant modes about one cell before summation. A uniform
        // non-binary density then produces an exactly zero periodic source.
        const double mean_source=mean(source,subtract,true);
        initialize_cg<<<blocks_,threads>>>(source,subtract,mean_source,coupling,phi,
            residual_.get(),partial_.get(),cells_);
        double norm=projected_norm<true>();
        const double tolerance=norm*1e-26;
        for (int i=0; norm>tolerance; ++i) {
            if (i>=128*n_+256) throw std::runtime_error("Pan CUDA Poisson solve failed to converge");
            derivative_kernel<<<blocks_,threads>>>(direction_.get(),gradient,n_,cells_,inv_dx_);
            laplacian_kernel<<<blocks_,threads>>>(direction_.get(),gradient,applied_.get(),
                partial_.get(),n_,cells_,inv_dx_,weights_);
            const double denom=reduced(blocks_);
            if (!(denom>0 && std::isfinite(denom)))
                throw std::runtime_error("Pan CUDA Poisson solve lost positive definiteness");
            update_cg<<<blocks_,threads>>>(phi,residual_.get(),direction_.get(),applied_.get(),
                norm/denom,partial_.get(),cells_);
            const double new_norm=projected_norm<false>();
            if (new_norm>tolerance)
                update_direction<<<blocks_,threads>>>(direction_.get(),residual_.get(),
                    new_norm/norm,cells_,weights_);
            norm=new_norm;
        }
        if (!std::isfinite(norm)) throw std::domain_error("nonfinite Pan CUDA Poisson source");
        const double gauge=mean(phi);
        shift_phi<<<blocks(cells_),threads>>>(phi,gauge,cells_);
        derivative_kernel<<<blocks_,threads>>>(phi,gradient,n_,cells_,inv_dx_);
    }
};
} // namespace

namespace {
template<bool gradient>
__global__ void leaf_ldg_kernel(const double* phi,const double* g,ldg_octree_traces traces,
        int n,double inv_dx,size_type cells,double* out) {
    const auto i=size_type(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=modes*cells) return;
    const int mode=int(i/cells);
    const auto cell=i%cells;
    if constexpr (gradient) {
        for (int axis=0;axis<3;++axis)
            out[axis*modes*cells+i]=octree_ldg_gradient(phi,traces,n,inv_dx,cell,mode,axis);
    } else {
        out[i]=octree_ldg_action(phi,g,traces,n,inv_dx,cell,mode);
    }
}
template<bool gradient>
void apply_leaf_ldg(const double* phi,const double* g,const ldg_octree_traces& traces,
        int n,double inv_dx,double* out) {
    const size_type cells=size_type(n)*n*n, length=modes*cells;
    const size_type face_length=size_type(face_modes)*n*n;
    const size_type output_size=(gradient ? 3 : 1)*length;
    // The alternating gradient reads only the lower neighbor's potential;
    // the action reads both potentials and the upper neighbor's gradient.
    auto neighbor_size=[&](int side) -> size_type {
        if (!(side&1)) return face_length;
        return gradient ? 0 : 2*face_length;
    };
    size_type size=length+(gradient ? 0 : 3*length)+output_size;
    for (int s=0; s<6; ++s) {
        if (traces.ghost[s]) size+=neighbor_size(s);
        else if (traces.wall[s]) size+=face_length;
    }
    auto data=allocate<double>(size);
    auto* cursor=data.get();
    auto upload=[&](const double* host,size_type count) {
        auto* device=cursor;
        cursor+=count;
        copy_to_device(device,host,count);
        return device;
    };
    const double* device_phi=upload(phi,length);
    const double* device_g=nullptr;
    if constexpr (!gradient) device_g=upload(g,3*length);
    ldg_octree_traces device{};
    for (int s=0; s<6; ++s) {
        if (traces.ghost[s]) {
            const auto count=neighbor_size(s);
            // A non-null upper ghost distinguishes the neighbor from a wall.
            device.ghost[s]=count ? upload(traces.ghost[s],count) : device_phi;
        }
        else if (traces.wall[s]) device.wall[s]=upload(traces.wall[s],face_length);
    }
    leaf_ldg_kernel<gradient><<<blocks(length),threads>>>(device_phi,device_g,device,n,inv_dx,cells,cursor);
    check(cudaGetLastError());
    check(cudaMemcpy(out,cursor,output_size*sizeof(double),cudaMemcpyDeviceToHost));
}
} // namespace

void octree_ldg_gradient_cuda(const double* phi,const ldg_octree_traces& traces,
        int n,double inv_dx,double* g) {
    apply_leaf_ldg<true>(phi,nullptr,traces,n,inv_dx,g);
}

void octree_ldg_action_cuda(const double* phi,const double* g,const ldg_octree_traces& traces,
        int n,double inv_dx,double* negative_laplacian) {
    apply_leaf_ldg<false>(phi,g,traces,n,inv_dx,negative_laplacian);
}

namespace {
template<bool mass_only,bool dual>
void launch_leaf_dg(const octree_rhs_input& leaf,double* rhs,const leaf_boundary& boundary,
        gravity_data grav,size_type cells) {
    stage<mass_only,true,dual><<<cells,threads>>>(leaf.gas,leaf.energy,nullptr,rhs,nullptr,
        grav,leaf.n,cells,1/leaf.dx,leaf.gamma,leaf.four_pi_G,0,0,boundary);
    for (int side=0;side<6;++side) if (leaf.finer[side])
        add_mortar<mass_only,dual><<<leaf.n*leaf.n,threads>>>(leaf.gas,leaf.energy,rhs,grav,
            boundary,side,leaf.n,cells,1/leaf.dx,leaf.gamma,leaf.four_pi_G);
}
void launch_leaf(const octree_rhs_input& leaf,double* rhs,double* escaped,double* hydro) {
    const size_type cells=size_type(leaf.n)*leaf.n*leaf.n;
    const bool mass_only=!leaf.euler_only && !leaf.phi_dot;
    leaf_boundary boundary{};
    boundary.rule=leaf.nodes;boundary.outflow=leaf.outflow;boundary.periodic=leaf.periodic;
    boundary.has_reference=leaf.has_reference;boundary.trace_slots=leaf.trace_slots;
    boundary.sw1=leaf.dual_energy_sw1;
    boundary.reference_energy=leaf.eq_energy!=nullptr;boundary.euler_only=leaf.euler_only;
    boundary.outward=escaped;boundary.outward_hydro=hydro;
    bool hybrid=leaf.fv.count>0;
    for (int s=0;s<6;++s) {
        boundary.trace[s]=leaf.ghost[s];boundary.wall_phi[s]=leaf.wall_phi[s];
        boundary.finer[s]=leaf.finer[s];hybrid|=leaf.fv_index[s]!=nullptr;
    }
    buffer<octree_rhs_input> metadata;
    if (hybrid) {
        metadata=allocate<octree_rhs_input>(1);
        check(cudaMemcpy(metadata.get(),&leaf,sizeof(leaf),cudaMemcpyHostToDevice));
        boundary.fv=metadata.get();
    }
    gravity_data grav{leaf.rho_eq,leaf.eq_energy?leaf.eq_energy:leaf.p_eq,leaf.phi,
        leaf.delta_g,leaf.g,leaf.phi_dot,leaf.g_dot};
    if (leaf.dual_energy) {
        if (mass_only) launch_leaf_dg<true,true>(leaf,rhs,boundary,grav,cells);
        else launch_leaf_dg<false,true>(leaf,rhs,boundary,grav,cells);
    } else if (mass_only) launch_leaf_dg<true,false>(leaf,rhs,boundary,grav,cells);
    else launch_leaf_dg<false,false>(leaf,rhs,boundary,grav,cells);
    if (hybrid) {
        if (leaf.fv.count) fv_internal<<<leaf.fv.count,threads>>>(leaf);
        for (int side=0;side<6;++side) fv_faces<<<cells,threads>>>(leaf,side,rhs,escaped,hydro);
        if (leaf.fv.count) fv_restore_rhs<<<leaf.fv.count,threads>>>(leaf,rhs);
    }
    check(cudaGetLastError());
}
}
void octree_rhs_cuda_device(const octree_rhs_input& leaf,double* rhs) {
    launch_leaf(leaf,rhs,nullptr,nullptr);
}
void octree_rhs_cuda(const octree_rhs_input& leaf,double* rhs,double* outward) {
    const size_type cells=size_type(leaf.n)*leaf.n*leaf.n,length=modes*cells;
    const bool mass_only=!leaf.euler_only && !leaf.phi_dot;
    const int nf=fields+int(leaf.dual_energy);
    const size_type output_length=(mass_only?1:nf)*length;
    const size_type slot=face_modes*leaf.n*leaf.n;
    const int slots=leaf.euler_only ? nf : mass_only ? fields+int(leaf.has_reference || leaf.dual_energy) : trace_fields;
    const size_type trace_length=slots*slot;
    const size_type fv_face_width=(fields+int(leaf.has_reference || leaf.dual_energy))*subcell_face;
    const size_type fv_count=size_type(leaf.fv.count)*subcells_per_cell;
    const bool reference=!leaf.euler_only && leaf.has_reference;
    const bool gravity_fields=!leaf.euler_only && !mass_only;
    const size_type source_fields=nf+int(reference)+int(gravity_fields)*(8+4*int(reference));
    size_type size=source_fields*length+output_length;
    if (!mass_only && outward) size+=cells;
    if (!mass_only && leaf.outward_hydro) size+=4*cells;
    size+=fv_count*(nf*2+(leaf.fv.gas_energy?1:0));
    if (leaf.fv.reference_scale) size+=leaf.fv.count;
    size_type integers=(leaf.fv.index?cells:0)+leaf.fv.count;
    for (int s=0;s<6;++s) {
        const int pieces=leaf.finer[s]?4:1;
        if (leaf.ghost[s]) size+=pieces*trace_length;
        if (!mass_only && leaf.wall_phi[s]) size+=2*slot;
        if (leaf.fv_index[s]) {
            integers+=pieces*leaf.n*leaf.n;
            size+=size_type(leaf.fv_faces[s])*fv_face_width;
        }
    }
    auto storage=allocate<double>(size);
    auto index_storage=integers?allocate<int>(integers):buffer<int>{};
    auto* cursor=storage.get();
    auto* index_cursor=index_storage.get();
    auto upload=[&](const double* host,size_type count) {
        double* result=cursor;cursor+=count;copy_to_device(result,host,count);return result;
    };
    auto upload_index=[&](const int* host,size_type count) {
        int* result=index_cursor;index_cursor+=count;
        check(cudaMemcpy(result,host,count*sizeof(int),cudaMemcpyHostToDevice));return result;
    };
    octree_rhs_input v=leaf;v.trace_slots=slots;
    v.gas=upload(leaf.gas,4*length);v.energy=upload(leaf.energy,length);
    // Device gas has the same offsets as the RK state. Field 4 on device
    // already contains the recovered gas energy used by every flux.
    if (leaf.dual_energy) upload(leaf.gas+5*length,length);
    if (reference) {
        if (leaf.eq_energy) v.eq_energy=upload(leaf.eq_energy,length);
        else v.p_eq=upload(leaf.p_eq,length);
        if (gravity_fields) {
            v.rho_eq=upload(leaf.rho_eq,length);
            v.delta_g=upload(leaf.delta_g,3*length);
        }
    }
    if (gravity_fields) {
        v.phi=upload(leaf.phi,length);v.g=upload(leaf.g,3*length);
        v.phi_dot=upload(leaf.phi_dot,length);v.g_dot=upload(leaf.g_dot,3*length);
    }
    if (leaf.fv.index) v.fv.index=upload_index(leaf.fv.index,cells);
    if (leaf.fv.count) {
        v.fv.selected=upload_index(leaf.fv.selected,leaf.fv.count);
        if (leaf.fv.reference_scale) v.fv.reference_scale=upload(leaf.fv.reference_scale,leaf.fv.count);
        v.fv.conserved=upload(leaf.fv.conserved,nf*fv_count);
        if (leaf.fv.gas_energy) v.fv.gas_energy=upload(leaf.fv.gas_energy,fv_count);
        v.fv.rhs=cursor;cursor+=nf*fv_count;
    }
    for (int s=0;s<6;++s) {
        const int pieces=leaf.finer[s]?4:1;
        if (leaf.ghost[s]) {
            v.ghost[s]=cursor;
            for (int k=0;k<pieces;++k) upload(leaf.ghost[s]+k*leaf.trace_slots*slot,trace_length);
        }
        if (!mass_only && leaf.wall_phi[s]) v.wall_phi[s]=upload(leaf.wall_phi[s],2*slot);
        if (leaf.fv_index[s]) {
            v.fv_index[s]=upload_index(leaf.fv_index[s],pieces*leaf.n*leaf.n);
            v.fv_face[s]=upload(leaf.fv_face[s],size_type(leaf.fv_faces[s])*fv_face_width);
        }
    }
    double* output=cursor;
    double* escaped=!mass_only && outward ? output+output_length : nullptr;
    double* hydro=!mass_only && leaf.outward_hydro ? output+output_length+(escaped?cells:0) : nullptr;
    launch_leaf(v,output,escaped,hydro);
    if (outward) {
        if (mass_only) *outward=0;
        else {
            reduce_sum<<<1,threads>>>(escaped,int(cells));
            check(cudaMemcpy(outward,escaped,sizeof(double),cudaMemcpyDeviceToHost));
        }
    }
    if (hydro) for (int f=0;f<4;++f) {
        double* sums=hydro+f*cells;
        reduce_sum<<<1,threads>>>(sums,int(cells));
        check(cudaMemcpy(leaf.outward_hydro+f,sums,sizeof(double),cudaMemcpyDeviceToHost));
    }
    if (leaf.fv.count) {
        const size_type pitch=nf*subcells_per_cell*sizeof(double);
        check(cudaMemcpy2D(leaf.fv.rhs,pitch,v.fv.rhs,pitch,(mass_only?1:nf)*343*sizeof(double),
            leaf.fv.count,cudaMemcpyDeviceToHost));
    }
    check(cudaMemcpy(rhs,output,output_length*sizeof(double),cudaMemcpyDeviceToHost));
}

namespace {
__global__ void sense_fv(const double* state,const double* gas,const double* re,
        const double* ee,int cells,double gamma,unsigned char* flags) {
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if (c<cells) flags[c]=subcell_troubled(state,gas,re,ee,cells,c,gamma);
}
__global__ void fv_reference_scale(const double* rho,const double* energy,const int* selected,
        double* scale,int size,int cells,double gamma) {
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if (id<size) scale[id]=subcell_equilibrium_scale(rho,energy,cells,selected[id],gamma);
}
class device_fv_layout {
    buffer<unsigned char> flags_;
    buffer<int> index_,previous_,selected_;
    std::vector<unsigned char> host_flags_;
    buffer<double> reference_scale_;
    const double *reference_rho_=nullptr,*reference_energy_=nullptr;
    double gamma_=0;
public:
    subcell_layout choose(const double* state,const double* gas,const double* re,
            const double* ee,int cells,double gamma,bool force) {
        reference_rho_=re;reference_energy_=ee;gamma_=gamma;
        if (!force) {
            if (!flags_) {flags_=allocate<unsigned char>(cells);host_flags_.resize(cells);}
            sense_fv<<<blocks(cells),threads>>>(state,gas,re,ee,cells,gamma,flags_.get());
            check(cudaMemcpy(host_flags_.data(),flags_.get(),cells,cudaMemcpyDeviceToHost));
        }
        subcell_layout result;
        result.index.assign(cells,-1);
        for (int i=0;i<cells;++i) if (force || host_flags_[i]) {
            result.index[i]=int(result.selected.size());
            result.selected.push_back(i);
        }
        return result;
    }
    fv_indices install(const subcell_layout& next,const subcell_layout& old) {
        if (&next!=&old) {
            std::swap(index_,previous_);
            if (!index_) index_=allocate<int>(next.index.size());
            check(cudaMemcpy(index_.get(),next.index.data(),next.index.size()*sizeof(int),cudaMemcpyHostToDevice));
            if (!next.selected.empty()) {
                if (!selected_ || next.selected.size()!=old.selected.size())
                    selected_=allocate<int>(next.selected.size());
                check(cudaMemcpy(selected_.get(),next.selected.data(),next.selected.size()*sizeof(int),cudaMemcpyHostToDevice));
                if (reference_rho_) {
                    if (!reference_scale_ || next.selected.size()!=old.selected.size())
                        reference_scale_=allocate<double>(next.selected.size());
                    fv_reference_scale<<<blocks(next.selected.size()),threads>>>(reference_rho_,reference_energy_,
                        selected_.get(),reference_scale_.get(),next.selected.size(),next.index.size(),gamma_);
                }
            }
        }
        return {index_.get(),selected_.get(),previous_.get(),reference_scale_.get()};
    }
};
struct total_gravity_gradient {
    const double *reference,*perturbation;
    double* out;
    __device__ void operator()(size_type i) const { out[i]=reference[i]+perturbation[i]; }
};
template<class F> void map_fv_device(size_type size,F op) {
    apply_time_operation<<<blocks(size),threads>>>(size,op);
}
void copy_fv_device(double* dst,const double* src,size_type size) {
    check(cudaMemcpyAsync(dst,src,size*sizeof(double),cudaMemcpyDeviceToDevice));
}
} // namespace

void periodic_euler_positivity_cuda(double* state,int cells,double gamma,node_rule rule,
        bool cell_major,int* invalid,const int* selected,int selected_count) {
    positive_euler<<<selected ? selected_count : cells,threads>>>(state,cells,gamma,rule,cell_major,invalid,selected);
}
double advance_fv_euler_cuda(double* state,int n,double dx,double gamma,double dt,
        int steps,bool analytic,const evolution_options& options) {
    const int cells=n*n*n;
    const auto span=std::size_t(modes)*cells,face_size=std::size_t(fields)*face_modes*n*n;
    auto base=allocate<double>(fields*span);
    copy_to_device(base.get(),state,fields*span);
    const bool limited=options.limiter!=modal_limiter::none;
    auto work=options.limiter==modal_limiter::oe ?
        allocate<double>(12*size_type(cells)+fields*std::min(cells,threads)+3*fields) : buffer<double>{};
    auto boundary=analytic ? allocate<double>(6*face_size) : buffer<double>{};
    auto invalid=allocate<int>(1);
    check(cudaMemset(invalid.get(),0,sizeof(int)));
    auto positive=[&](double* u,double* sub,const int* selected,int size) {
        if (sub) {
            map_fv_device(size,repair_fv_density{sub,invalid.get()});
            map_fv_device(size,repair_fv_thermal{sub,nullptr,nullptr,nullptr,selected,cells,gamma,invalid.get()});
            map_fv_device(size*fields,restore_fv_field{selected,sub,u,cells});
        }
        periodic_euler_positivity_cuda(u,cells,gamma,options.nodes,false,invalid.get(),selected,size);
    };
    auto filter=[&](double* u,double* scratch,bool predictor) {
        if (!limited) return;
        if (!predictor) {
            if (options.limiter==modal_limiter::oe)
                gravity_oe_cuda(u,u+4*span,nullptr,nullptr,scratch,work.get(),n,dx,gamma,dt);
            else limit_linear_periodic_cuda(u,scratch,n,gamma,false,invalid.get());
        }
        positive(u,nullptr,nullptr,cells);
    };
    auto spatial=[&](const double* u,double* rhs,double t,const subcell_view& fv) {
        octree_rhs_input v{};
        v.gas=u;v.energy=u+4*span;v.n=n;v.dx=dx;v.gamma=gamma;
        v.nodes=options.nodes;v.fv=fv;v.periodic=!analytic;v.euler_only=true;v.trace_slots=fields;
        if (analytic) {
            map_fv_device(6*face_size,analytic_face_modes{boundary.get(),dx,t,gamma,n});
            for (int side=0;side<6;++side) v.ghost[side]=boundary.get()+side*face_size;
        }
        octree_rhs_cuda_device(v,rhs);
    };
    auto map=[](size_type size,auto op) { map_fv_device(size,op); };
    auto energy=[&](const double* u){return u+4*span;};
    device_fv_layout layout;
    auto choose=[&](const double* u,const double* gas) {
        return layout.choose(u,gas,nullptr,nullptr,cells,gamma,options.fallback==fv_fallback::always);
    };
    auto install=[&](const subcell_layout& a,const subcell_layout& b){return layout.install(a,b);};
    const auto start=std::chrono::steady_clock::now();
    filter(base.get(),nullptr,true);
    periodic_fv_steps(base.get(),cells,gamma,dt,steps,options.integrator,allocate<double>,map,
        copy_fv_device,energy,choose,install,spatial,filter,positive);
    check(cudaGetLastError());
    {
        int bad;
        check(cudaMemcpy(&bad,invalid.get(),sizeof(int),cudaMemcpyDeviceToHost));
        if (bad) throw std::domain_error("inadmissible Pan CUDA FV cell mean");
    }
    check(cudaMemcpy(state,base.get(),fields*span*sizeof(double),cudaMemcpyDeviceToHost));
    return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
}

double advance_gravity_cuda(double* state,const double* rho_eq,const double* p_eq,
        int n,double dx,double gamma,double four_pi_G,double dt,int steps,double* total_energy) {
    return advance_gravity_cuda(state,rho_eq,p_eq,n,dx,gamma,four_pi_G,dt,steps,total_energy,evolution_options{});
}

double advance_gravity_cuda(double* state,const double* rho_eq,const double* p_eq,
        int n,double dx,double gamma,double four_pi_G,double dt,int steps,double* total_energy,
        const evolution_options& options) {
    if (!rho_eq || !p_eq) throw std::invalid_argument("missing periodic Pan gravity reference");
    const size_type cells=gravity_cells(state,rho_eq,p_eq,n,dx,gamma,four_pi_G,dt,steps,options.nodes);
    if (cells>std::numeric_limits<int>::max()) throw std::invalid_argument("Pan CUDA grid too large");
    const size_type length=modes*cells, count=fields*length;
    auto base=allocate<double>(count);
    auto re=allocate<double>(length), pe=allocate<double>(length);
    auto phi_eq=allocate<double>(length), g_eq=allocate<double>(3*length);
    auto phi=allocate<double>(length), g_delta=allocate<double>(3*length);
    auto phi_dot=allocate<double>(length), g_dot=allocate<double>(3*length);
    auto gas=allocate<double>(length);
    {
        fv_equilibrium setup(state,rho_eq,p_eq,cells,gamma,options.fallback);
        copy_to_device(base.get(),setup.fluid ? setup.fluid.get() : state,count);
        copy_to_device(re.get(),setup.rho ? setup.rho.get() : rho_eq,length);
        copy_to_device(pe.get(),setup.pressure ? setup.pressure.get() : p_eq,length);
    }

    device_poisson solve(n,cells,dx);
    const double mean=solve.mean(base.get());
    const auto start=std::chrono::steady_clock::now();
    solve.solve(re.get(),nullptr,four_pi_G,phi_eq.get(),g_eq.get());
    const auto potential=[&](const double* u) {
        solve.solve(u,re.get(),four_pi_G,phi.get(),g_delta.get());
        add_phi<<<blocks(length),threads>>>(phi.get(),phi_eq.get(),length);
    };
    potential(base.get());
    energy_projection<<<cells,volume_nodes>>>(base.get(),phi.get(),base.get()+4*length,
        nullptr,cells,mean,1,re.get(),phi_eq.get());
    const gravity_data grav{re.get(),pe.get(),phi.get(),g_delta.get(),g_eq.get(),phi_dot.get(),g_dot.get()};
    const bool limited=options.limiter!=modal_limiter::none;
    auto work=options.limiter==modal_limiter::oe ?
        allocate<double>(12*cells+fields*std::min<size_type>(cells,128)+3*fields) : buffer<double>{};
    auto invalid=allocate<int>(1);
    check(cudaMemset(invalid.get(),0,sizeof(int)));
    leaf_boundary periodic{};
    periodic.rule=options.nodes;
    periodic.reference_energy=true;
    divide_pressure<<<blocks(length),threads>>>(pe.get(),pe.get(),length,gamma);
    buffer<double> sub_thermal,total_gradient;
    size_type thermal_capacity=0;
    auto mixed=[&](const double* u,double* rhs,double,subcell_view fv) {
        potential(u);
        energy_projection<<<cells,volume_nodes>>>(u,phi.get(),gas.get(),nullptr,cells,mean,-1,re.get(),phi_eq.get());
        if (fv.count) {
            const size_type size=size_type(fv.count)*subcells_per_cell;
            if (thermal_capacity<size) {sub_thermal=allocate<double>(size);thermal_capacity=size;}
            if (!total_gradient) total_gradient=allocate<double>(3*length);
            map_fv_device(3*length,total_gravity_gradient{g_eq.get(),g_delta.get(),total_gradient.get()});
            map_fv_device(size,fv_gas_energy{u+4*length,gas.get(),fv.conserved,fv.selected,sub_thermal.get(),int(cells)});
            fv.gas_energy=sub_thermal.get();
            octree_rhs_input v{};
            v.gas=u;v.energy=gas.get();v.rho_eq=re.get();v.eq_energy=pe.get();v.phi=phi.get();
            v.g=total_gradient.get();v.delta_g=g_delta.get();v.n=n;v.dx=dx;v.gamma=gamma;
            v.four_pi_G=four_pi_G;v.nodes=options.nodes;v.periodic=true;v.fv=fv;
            octree_rhs_cuda_device(v,solve.source_workspace());
            solve.solve(solve.source_workspace(),nullptr,four_pi_G,phi_dot.get(),g_dot.get());
            v.phi_dot=phi_dot.get();v.g_dot=g_dot.get();
            octree_rhs_cuda_device(v,rhs);
        } else {
            stage<true><<<cells,threads>>>(u,gas.get(),nullptr,solve.source_workspace(),nullptr,grav,
                n,cells,1/dx,gamma,four_pi_G,0,0,periodic);
            solve.solve(solve.source_workspace(),nullptr,four_pi_G,phi_dot.get(),g_dot.get());
            stage<false><<<cells,threads>>>(u,gas.get(),nullptr,rhs,nullptr,grav,
                n,cells,1/dx,gamma,four_pi_G,0,0,periodic);
        }
    };
    auto map=[](size_type size,auto op) { apply_time_operation<<<blocks(size),threads>>>(size,op); };
    auto copy=[](double* dst,const double* src,size_type size) {
        check(cudaMemcpyAsync(dst,src,size*sizeof(double),cudaMemcpyDeviceToDevice));
    };
    auto limit=[&](double* u,double* scratch,bool predictor) {
        if (!limited) return;
        auto recover=[&] {
            potential(u);
            energy_projection<<<cells,volume_nodes>>>(u,phi.get(),gas.get(),nullptr,cells,mean,-1,re.get(),phi_eq.get());
        };
        if (!predictor) {
            recover();
            if (options.limiter==modal_limiter::oe)
                gravity_oe_cuda(u,gas.get(),re.get(),pe.get(),scratch,work.get(),n,dx,gamma,dt);
            else limit_linear_periodic_cuda(u,scratch,n,gamma,false,invalid.get(),re.get(),pe.get(),gas.get());
        }
        limit_stage<true><<<cells,threads>>>(u,nullptr,nullptr,cells,gamma,invalid.get(),options.nodes);
        recover();
        limit_stage<false><<<cells,threads>>>(u,gas.get(),nullptr,cells,gamma,invalid.get(),options.nodes);
    };
    if (options.fallback==fv_fallback::off) {
        auto first=allocate<double>(count),second=allocate<double>(count);
        auto evaluate=[&](const double* u,double* out,double t){mixed(u,out,t,{});};
        periodic_time_steps(base.get(),first.get(),second.get(),count,dt,steps,options.integrator,
            allocate<double>,map,copy,evaluate,limit);
    } else {
        device_fv_layout layout;
        auto recover=[&](const double* u) {
            potential(u);
            energy_projection<<<cells,volume_nodes>>>(u,phi.get(),gas.get(),nullptr,cells,mean,-1,re.get(),phi_eq.get());
            return gas.get();
        };
        auto choose=[&](const double* u,const double* energy) {
            return layout.choose(u,energy,re.get(),pe.get(),cells,gamma,options.fallback==fv_fallback::always);
        };
        auto install=[&](const subcell_layout& a,const subcell_layout& b){return layout.install(a,b);};
        auto positive=[&](double* u,double* sub,const int* selected,int size) {
            map_fv_device(size,repair_fv_density{sub,invalid.get()});
            map_fv_device(size*fields,restore_fv_field{selected,sub,u,int(cells)});
            limit_stage<true><<<size,threads>>>(u,nullptr,nullptr,cells,gamma,invalid.get(),options.nodes,selected);
            recover(u);
            const auto need=size_type(size)*subcells_per_cell;
            if (need>thermal_capacity) {sub_thermal=allocate<double>(need);thermal_capacity=need;}
            map_fv_device(need,fv_gas_energy{u+4*length,gas.get(),sub,selected,sub_thermal.get(),int(cells)});
            map_fv_device(size,repair_fv_thermal{sub,sub_thermal.get(),u,gas.get(),selected,int(cells),gamma,invalid.get()});
            limit_stage<false><<<size,threads>>>(u,gas.get(),nullptr,cells,gamma,invalid.get(),options.nodes,selected);
        };
        periodic_fv_steps(base.get(),cells,gamma,dt,steps,options.integrator,allocate<double>,
            map,copy,recover,choose,install,mixed,limit,positive);
    }
    double integral=0;
    if (total_energy) {
        binding_means<<<blocks(cells),threads>>>(re.get(),phi_eq.get(),phi_dot.get(),cells,mean);
        integral=(solve.mean(base.get()+4*length)+solve.mean(phi_dot.get()))*cells*dx*dx*dx;
    }
    potential(base.get());
    energy_projection<<<cells,volume_nodes>>>(base.get(),phi.get(),base.get()+4*length,nullptr,cells,mean,-1,re.get(),phi_eq.get());
    validate_state<<<cells,nodes>>>(base.get(),nullptr,cells,gamma,invalid.get(),node_rule::legendre);
    if (options.nodes==node_rule::lobatto)
        validate_state<<<cells,nodes>>>(base.get(),nullptr,cells,gamma,invalid.get(),options.nodes);
    check(cudaGetLastError());
    int rejected;
    check(cudaMemcpy(&rejected,invalid.get(),sizeof(int),cudaMemcpyDeviceToHost));
    if (rejected) throw std::domain_error("inadmissible Pan CUDA gravity state");
    const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    check(cudaMemcpy(state,base.get(),count*sizeof(double),cudaMemcpyDeviceToHost));
    if (total_energy) *total_energy=integral;
    return elapsed;
}
} // namespace octotiger::pan_dg
