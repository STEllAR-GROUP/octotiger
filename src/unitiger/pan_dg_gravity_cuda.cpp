// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/gravity/pan_ldg_operator.hpp"
#include "octotiger/unitiger/pan_dg_gravity.hpp"
#include "octotiger/unitiger/pan_dg_gravity_operator.hpp"
#include "octotiger/unitiger/pan_dg_poisson.hpp"
#include "octotiger/unitiger/pan_dg_octree_rhs.hpp"

#include <cuda_runtime.h>
#include "octotiger/unitiger/pan_mortar.hpp"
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
    double basis_value[modes][nodes];
    double derivative_value[3][modes][volume_nodes];
    double w[volume_nodes], face_w[surface_nodes];
};

constexpr quadrature make_quadrature() {
    quadrature table{};
    for (int q=0; q<nodes; ++q) {
        double xyz[3]{};
        if (q<volume_nodes) {
            const int a=q/face_nodes,b=q/nq%nq,c=q%nq;
            xyz[0]=node(a); xyz[1]=node(b); xyz[2]=node(c);
            table.w[q]=weight(a)*weight(b)*weight(c)*0.125;
        } else {
            const int index=q-volume_nodes, side=index/face_nodes, d=side/2;
            const int a=index/nq%nq, b=index%nq;
            xyz[d]=(side&1) ? 1.0 : -1.0;
            xyz[(d+1)%3]=node(a); xyz[(d+2)%3]=node(b);
            table.face_w[index]= -xyz[d]*weight(a)*weight(b)*0.25;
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
__device__ const quadrature leaf_quadrature=make_quadrature();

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
        const quadrature* table, size_type cells, double mean, double sign) {
    __shared__ double product[volume_nodes];
    const int q=threadIdx.x;
    const size_type c=blockIdx.x;
    if (q<volume_nodes)
        product[q]=0.5*(evaluate(state,*table,cells,c,q)-mean)
            *evaluate(phi,*table,cells,c,q)*table->w[q];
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
struct leaf_boundary {
    const double* trace[6];
    const double* wall_phi[6];
    double* outward;
    double* outward_hydro;
    bool outflow;
    bool reference_energy;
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
                if (ghost) return face_trace(ghost,slot,ij,n,node(point/nq),node(point%nq));
                const double inside = evaluate(field,*table,cells,from_right ? left : right,
                    from_right ? qleft : qright);
                return slot==axis+1 ? -inside : inside;
            }
        }
        if constexpr (octree) if (child>=0) {
            double x[3];
            x[axis]=(side&1) ? 1 : -1;
            x[(axis+1)%3]=(node(point/nq)+(child/2 ? 1 : -1))*0.5;
            x[(axis+2)%3]=(node(point%nq)+(child%2 ? 1 : -1))*0.5;
            double value=field[from_right ? right : left];
            for (int m=1;m<modes;++m)
                value+=field[m*cells+(from_right ? right : left)]*basis(m,x[0],x[1],x[2]);
            return value;
        }
        return evaluate(field,*table,cells,from_right ? right : left,from_right ? qright : qleft);
    }
};

template<bool mass_only,bool octree>
__device__ void numerical_face(const face_point& face,const double* state,const double* gas,
        gravity_data grav,const quadrature* table,size_type cells,double mean_ratio,
        double gamma,double four_pi_G,const leaf_boundary& boundary,double* ff) {
    const int side=face.side,axis=face.axis,n=face.n;
    const bool high=side&1;
    const size_type length=modes*cells;
        double ul[fields],ur[fields];
        for (int f=0; f<fields; ++f) {
            const auto* field=f==4 ? gas : state+f*length;
            ul[f]=face.value<octree>(false,field,f,table,cells);
            ur[f]=face.value<octree>(true,field,f,table,cells);
        }
        const double pl=face.value<octree>(false,grav.p_eq,5,table,cells);
        const double pr=face.value<octree>(true,grav.p_eq,5,table,cells);
        const bool balanced=octree && boundary.reference_energy;
        if (octree && face.edge && !face.ghost && boundary.outflow) {
            const auto* inside=high ? ul : ur;
            diode_flux(inside,axis,high,gamma,ff);
            if (balanced) {
                const double ref=high ? pl : pr,v=inside[axis+1];
                const double advective=(high ? v : -v)<0 ? 0.0 : v*v/inside[0];
                ff[axis+1]=advective+pressure_perturbation(inside,ref,gamma)+(1-mean_ratio)*(gamma-1)*ref;
            }
        } else {
            if (balanced) equilibrium_hllc(ul,ur,pl,pr,axis,gamma,mean_ratio,ff);
            else gravity_hllc(ul,ur,pl,pr,axis,gamma,ff);
            if (octree && face.edge && !face.ghost) ff[0]=ff[4]=0;
        }
        if constexpr (!mass_only) {
            double ph=face.value<octree>(false,grav.phi,6,table,cells);
            double pd=face.value<octree>(false,grav.phi_dot,8,table,cells);
            double gh=face.value<octree>(true,grav.g_eq+axis*length,7,table,cells);
            double gd=face.value<octree>(true,grav.g_dot+axis*length,9,table,cells);
            if constexpr (!octree) gh+=evaluate(grav.g_delta+axis*length,*table,cells,face.right,face.qright);
            if (octree && face.edge && !face.ghost) {
                // Dirichlet LDG boundary flux with C11=1. At the wall both
                // Riemann states have the same interior gravitational traces.
                if (const auto* wall=boundary.wall_phi[side]) {
                    const auto x=node(face.point/nq), y=node(face.point%nq);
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
            if (!balanced) ff[axis+1]-=mean_ratio*equilibrium_face_pressure(pl,pr);
            ff[4]+=gravity_energy_flux(ff[0],ph,gh,pd,gd,four_pi_G);
        }
}

// One block owns the four fine panels of a single coarse cell face. Both
// sides integrate the same ordered Riemann states at the same physical nodes.
template<bool mass_only>
__global__ void add_mortar(const double* state,const double* gas,double* rhs,gravity_data grav,
        leaf_boundary boundary,int side,int n,size_type cells,double inv_dx,double gamma,double four_pi_G) {
    constexpr int nf=mass_only ? 1 : fields;
    __shared__ double fluxes[nf][4*face_nodes];
    const int tid=threadIdx.x,ij=blockIdx.x,axis=side/2,a=(axis+1)%3,b=(axis+2)%3;
    const bool high=side&1;
    const int stride[3]={n*n,n,1};
    const int cell=(high ? n-1 : 0)*stride[axis]+ij/n*stride[a]+ij%n*stride[b];
    if (tid<4*face_nodes) {
        const int child=tid/face_nodes,p=tid%face_nodes;
        int panel;
        const int id=mortar_cell(ij,child,n,panel);
        const int slots=mass_only ? 6 : trace_fields;
        const auto* ghost=boundary.trace[side]+panel*slots*face_modes*n*n;
        face_point point{size_type(cell),size_type(cell),0,0,axis,side,p,id,n,true,ghost,child};
        const double ratio=mass_only ? 1 : state[cell]/grav.rho_eq[cell];
        double ff[fields];
        numerical_face<mass_only,true>(point,state,gas,grav,&leaf_quadrature,cells,ratio,gamma,four_pi_G,boundary,ff);
        for (int f=0;f<nf;++f) fluxes[f][tid]=(high ? -1 : 1)*weight(p/nq)*weight(p%nq)*ff[f]/16;
    }
    __syncthreads();
    if (tid<nf*modes) {
        const int f=tid/modes,m=tid%modes;
        double sum=0;
        for (int k=0;k<4*face_nodes;++k) {
            const int child=k/face_nodes,p=k%face_nodes;
            const double x=(node(p/nq)+(child/2 ? 1 : -1))*0.5;
            const double y=(node(p%nq)+(child%2 ? 1 : -1))*0.5;
            sum+=fluxes[f][k]*legendre(degree(m,a),x)*legendre(degree(m,b),y);
        }
        rhs[tid*cells+cell]+=inv_mass(m)*inv_dx*(high || !(degree(m,axis)&1) ? sum : -sum);
    }
}

template<bool mass_only,bool octree=false>
__global__ void stage(const double* state, const double* gas, const double* base, double* next,
        const quadrature* table, gravity_data grav, int n, size_type cells, double inv_dx,
        double gamma, double four_pi_G, double dt, double beta, leaf_boundary boundary={}) {
    constexpr int nf=mass_only ? 1 : fields;
    __shared__ double volume[3][nf][volume_nodes], surface[nf][surface_nodes];
    __shared__ double source[mass_only ? 1 : 3][mass_only ? 1 : volume_nodes];
    const unsigned q=threadIdx.x;
    const size_type c=blockIdx.x, length=modes*cells;
    if constexpr (octree) table=&leaf_quadrature;
    const double mean_ratio=mass_only ? 1.0 : state[c]/grav.rho_eq[c];
    if (q<volume_nodes) {
        if constexpr (mass_only) {
            for (int d=0; d<3; ++d)
                volume[d][0][q]=evaluate(state+(d+1)*length,*table,cells,c,q)*table->w[q];
        } else {
            double u[fields];
            for (int f=0; f<fields-1; ++f) u[f]=evaluate(state+f*length,*table,cells,c,q);
            u[4]=evaluate(gas,*table,cells,c,q);
            const double ref=evaluate(grav.p_eq,*table,cells,c,q);
            const bool balanced=octree && boundary.reference_energy;
            const double scale=balanced ? gamma-1 : 1;
            const double pe=scale*ref;
            const double re=evaluate(grav.rho_eq,*table,cells,c,q);
            const double phi=evaluate(grav.phi,*table,cells,c,q);
            const double phi_dot=evaluate(grav.phi_dot,*table,cells,c,q);
            for (int d=0; d<3; ++d) {
                double fv[fields];
                flux(u,d,gamma,fv);
                const double gd=evaluate(grav.g_delta+d*length,*table,cells,c,q);
                const double g=(octree ? 0.0 : gd)+evaluate(grav.g_eq+d*length,*table,cells,c,q);
                const double gdot=evaluate(grav.g_dot+d*length,*table,cells,c,q);
                source[d][q]=table->w[q]*gravity_momentum_source(u[0],re,mean_ratio,
                    scale*gradient_pressure(grav.p_eq,*table,cells,c,q,d,inv_dx),gd);
                if (balanced)
                    fv[d+1]=u[d+1]*u[d+1]/u[0]+pressure_perturbation(u,ref,gamma)+(1-mean_ratio)*pe;
                else fv[d+1]-=mean_ratio*pe;
                fv[4]+=gravity_energy_flux(fv[0],phi,g,phi_dot,gdot,four_pi_G);
                for (int f=0; f<nf; ++f) volume[d][f][q]=fv[f]*table->w[q];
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
            face.edge=coordinate(c,n,axis)==(high ? n-1 : 0);
            face.ghost=boundary.trace[side];
            face.ij=coordinate(c,n,(axis+1)%3)*n+coordinate(c,n,(axis+2)%3);
        }
        double ff[fields];
        if (octree && face.edge && boundary.finer[side]) {
            for (int f=0;f<nf;++f) ff[f]=0;
        } else numerical_face<mass_only,octree>(face,state,gas,grav,table,cells,mean_ratio,
            gamma,four_pi_G,boundary,ff);
        for (int f=0; f<nf; ++f) surface[f][q]=table->face_w[q]*ff[f];
    }
    __syncthreads();
    if constexpr (octree && !mass_only) {
        if ((q==4 && boundary.outward) || (q<4 && boundary.outward_hydro)) {
            double escaped=0;
            for (int side=0;side<6;++side) {
                if (boundary.trace[side] || coordinate(c,n,side/2)!=(side%2 ? n-1 : 0)) continue;
                for (int v=0;v<face_nodes;++v) {
                    const int p=side*face_nodes+v;
                    escaped-=surface[q][p];
                    if (q==side/2+1) escaped-=mean_ratio*(boundary.reference_energy ? gamma-1 : 1)*table->face_w[p]*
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
        if constexpr (mass_only || octree) next[i]=inv_mass(m)*residual;
        else next[i]=state[i]+(1-beta)*(base[i]-state[i])+beta*dt*inv_mass(m)*residual;
    }
}

__global__ void validate_state(const double* state, const quadrature* table,
        size_type cells, double gamma, int* invalid) {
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

void octree_rhs_cuda(const octree_rhs_input& leaf,double* rhs,double* outward) {
    const size_type cells=size_type(leaf.n)*leaf.n*leaf.n, length=modes*cells;
    const bool mass_only=leaf.phi_dot==nullptr;
    const size_type output_length=(mass_only ? 1 : fields)*length;
    const size_type trace_length=(mass_only ? 6 : trace_fields)*face_modes*leaf.n*leaf.n;
    // Pack only the data this residual uses. One allocation bounds memory by
    // the active leaf, independent of the number of leaves on the locality.
    size_type size=(mass_only ? 6 : 18)*length+output_length+(!mass_only && outward ? cells : 0);
    if (!mass_only && leaf.outward_hydro) size+=4*cells;
    for (int s=0;s<6;++s) if (leaf.ghost[s]) size+=(leaf.finer[s]?4:1)*trace_length;
    const size_type wall_length=2*face_modes*leaf.n*leaf.n;
    if (!mass_only) for (const auto* wall:leaf.wall_phi) if (wall) size+=wall_length;
    auto storage=allocate<double>(size);
    auto* cursor=storage.get();
    auto upload=[&](const double* host,size_type count) {
        auto* result=cursor;
        cursor+=count;
        copy_to_device(result,host,count);
        return result;
    };
    const auto* state=upload(leaf.gas,4*length);
    const auto* gas=upload(leaf.energy,length);
    gravity_data gravity{};
    gravity.p_eq=upload(leaf.eq_energy ? leaf.eq_energy : leaf.p_eq,length);
    if (!mass_only) {
        gravity.rho_eq=upload(leaf.rho_eq,length);
        gravity.phi=upload(leaf.phi,length);
        gravity.g_eq=upload(leaf.g,3*length);
        gravity.g_delta=upload(leaf.delta_g,3*length);
        gravity.phi_dot=upload(leaf.phi_dot,length);
        gravity.g_dot=upload(leaf.g_dot,3*length);
    }
    leaf_boundary boundary{};
    boundary.outflow=leaf.outflow;
    boundary.reference_energy=leaf.eq_energy!=nullptr;
    for (int face=0;face<6;++face) if (leaf.ghost[face]) {
        boundary.finer[face]=leaf.finer[face];
        boundary.trace[face]=cursor;
        for (int k=0;k<(leaf.finer[face]?4:1);++k)
            upload(leaf.ghost[face]+k*trace_fields*face_modes*leaf.n*leaf.n,trace_length);
    }
    if (!mass_only) for (int side=0; side<6; ++side)
        if (leaf.wall_phi[side]) boundary.wall_phi[side]=upload(leaf.wall_phi[side],wall_length);
    double* output=cursor;
    if (mass_only) {
        stage<true,true><<<cells,threads>>>(state,gas,nullptr,output,nullptr,gravity,leaf.n,cells,
            1/leaf.dx,leaf.gamma,leaf.four_pi_G,0,0,boundary);
        if (outward) *outward=0;
    } else {
        if (outward) boundary.outward=output+output_length;
        if (leaf.outward_hydro) boundary.outward_hydro=output+output_length+(outward ? cells : 0);
        stage<false,true><<<cells,threads>>>(state,gas,nullptr,output,nullptr,gravity,leaf.n,cells,
            1/leaf.dx,leaf.gamma,leaf.four_pi_G,0,0,boundary);
        if (leaf.outward_hydro) for (int f=0;f<4;++f) {
            double* sums=boundary.outward_hydro+f*cells;
            reduce_sum<<<1,threads>>>(sums,int(cells));
            check(cudaMemcpy(leaf.outward_hydro+f,sums,sizeof(double),cudaMemcpyDeviceToHost));
        }
        if (outward) {
            reduce_sum<<<1,threads>>>(boundary.outward,int(cells));
            check(cudaMemcpy(outward,boundary.outward,sizeof(double),cudaMemcpyDeviceToHost));
        }
    }
    for (int side=0;side<6;++side) if (leaf.finer[side]) {
        if (mass_only) add_mortar<true><<<leaf.n*leaf.n,threads>>>(state,gas,output,gravity,boundary,
            side,leaf.n,cells,1/leaf.dx,leaf.gamma,leaf.four_pi_G);
        else add_mortar<false><<<leaf.n*leaf.n,threads>>>(state,gas,output,gravity,boundary,
            side,leaf.n,cells,1/leaf.dx,leaf.gamma,leaf.four_pi_G);
    }
    check(cudaGetLastError());
    check(cudaMemcpy(rhs,output,output_length*sizeof(double),cudaMemcpyDeviceToHost));
}

double advance_gravity_cuda(double* state,const double* rho_eq,const double* p_eq,
        int n,double dx,double gamma,double four_pi_G,double dt,int steps,double* total_energy) {
    const size_type cells=gravity_cells(state,rho_eq,p_eq,n,dx,gamma,four_pi_G,dt,steps);
    if (cells>std::numeric_limits<int>::max()) throw std::invalid_argument("Pan CUDA grid too large");
    const size_type length=modes*cells, count=fields*length;
    auto base=allocate<double>(count), first=allocate<double>(count), second=allocate<double>(count);
    auto re=allocate<double>(length), pe=allocate<double>(length);
    auto phi_eq=allocate<double>(length), g_eq=allocate<double>(3*length);
    auto phi=allocate<double>(length), g_delta=allocate<double>(3*length);
    auto phi_dot=allocate<double>(length), g_dot=allocate<double>(3*length);
    auto gas=allocate<double>(length);
    auto table=allocate<quadrature>(1);
    const auto quad=make_quadrature();
    check(cudaMemcpy(table.get(),&quad,sizeof(quad),cudaMemcpyHostToDevice));
    copy_to_device(base.get(),state,count);
    copy_to_device(re.get(),rho_eq,length);
    copy_to_device(pe.get(),p_eq,length);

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
        table.get(),cells,mean,1);
    const gravity_data grav{re.get(),pe.get(),phi.get(),g_delta.get(),g_eq.get(),phi_dot.get(),g_dot.get()};
    const double beta[3]={1,0.25,2.0/3.0};
    for (int step=0; step<steps; ++step) {
        for (int s=0; s<3; ++s) {
            const double* u=s==0 ? base.get() : s==1 ? first.get() : second.get();
            double* out=s==0 ? first.get() : s==1 ? second.get() : base.get();
            if (step!=0 || s!=0) potential(u);
            energy_projection<<<cells,volume_nodes>>>(u,phi.get(),gas.get(),table.get(),cells,mean,-1);
            stage<true><<<cells,threads>>>(u,gas.get(),nullptr,solve.source_workspace(),table.get(),grav,
                n,cells,1/dx,gamma,four_pi_G,dt,beta[s]);
            solve.solve(solve.source_workspace(),nullptr,four_pi_G,phi_dot.get(),g_dot.get());
            stage<false><<<cells,threads>>>(u,gas.get(),base.get(),out,table.get(),grav,
                n,cells,1/dx,gamma,four_pi_G,dt,beta[s]);
        }
    }
    const double integral = total_energy ? solve.mean(base.get()+4*length)*cells*dx*dx*dx : 0;
    potential(base.get());
    energy_projection<<<cells,volume_nodes>>>(base.get(),phi.get(),base.get()+4*length,table.get(),cells,mean,-1);
    auto invalid=allocate<int>(1);
    check(cudaMemset(invalid.get(),0,sizeof(int)));
    validate_state<<<cells,nodes>>>(base.get(),table.get(),cells,gamma,invalid.get());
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
