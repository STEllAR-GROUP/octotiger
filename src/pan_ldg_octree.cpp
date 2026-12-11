// Distributed under the Boost Software License, Version 1.0.
#include "pan_ldg_multilevel.hpp"

namespace octotiger::pan_dg {
struct octree_ldg::implementation {
    MPI_Comm comm;
    pan_exchange& exchange;
    int n, ranks, limit;
    double inv_dx;
    std::size_t cells,span;
    bool cuda;
    ldg_multilevel coarse;
    std::vector<std::size_t> leaves;
    std::unique_ptr<double[]> work, face_work;
    std::vector<double*> residual,direction,action;
    std::vector<octree_rhs_input> in;
    double diagonal[modes];

    implementation(MPI_Comm c,pan_exchange& halo,int width,double dx,
            const std::vector<std::array<int,3>>& xyz,int level,
            const std::vector<multigrid::mesh_block>& blocks,bool device)
      :comm(c),exchange(halo),n(width),limit(256+128*n*(1<<level)),inv_dx(1/dx),
        cells(cell_count(n)),span(modes*cells),cuda(device),coarse(c,n,dx,level,xyz,blocks),
        residual(blocks.size()),direction(blocks.size()),action(blocks.size()),in(blocks.size()) {
        MPI_Comm_size(comm,&ranks);
#ifndef OCTOTIGER_HAVE_PAN_CUDA
        if (cuda) throw std::invalid_argument("Pan LDG CUDA kernels are unavailable");
#endif
        for (std::size_t b=0;b<blocks.size();++b) if (!blocks[b].refined) leaves.push_back(b);
        work=allocate_field(3*span*leaves.size());
        if (!cuda && !leaves.empty()) face_work=allocate_field(2*(cells+std::size_t(n)*n));
        for (std::size_t j=0;j<leaves.size();++j) {
            auto b=leaves[j];
            residual[b]=work.get()+3*j*span;
            direction[b]=residual[b]+span;
            action[b]=direction[b]+span;
        }
        for (int m=0;m<modes;++m) diagonal[m]=ldg_inverse_diagonal(m,inv_dx);
    }
    double global(double sum) const {
        if (ranks>1) MPI_Allreduce(MPI_IN_PLACE,&sum,1,MPI_DOUBLE,MPI_SUM,comm);
        return sum;
    }
    using wall_data=std::vector<std::array<const double*,6>>;
    ldg_octree_traces traces(std::size_t b,const wall_data* wall) const {
        ldg_octree_traces t;
        for (int side=0;side<6;++side) {
            t.ghost[side]=in[b].ghost[side];
            t.wall[side]=wall ? (*wall)[b][side] : nullptr;
        }
        return t;
    }
    // A face jump is common to all normal Legendre degrees. Form it once in
    // a contiguous stream per tangential mode, then lift into the volume
    // modes. The same scratch is reused for every axis, column and leaf.
    template<bool gradient>
    void block_operator(const double* phi,double* g,const ldg_octree_traces& traces,double* action) {
        const std::size_t area=std::size_t(n)*n, face_cells=cells+area;
        double* jump=face_work.get();
        double* djump=jump+face_cells;
        for (int d=0;d<3;++d) {
            const std::size_t stride=d==0 ? area : (d==1 ? n : 1), row=n*stride;
            double* normal=g+d*span;
            for (int mode=0;mode<modes;++mode) {
                if (degree(mode,d)) continue;
                const auto col=ldg_modes(mode,d);
                const auto fm=face_mode(degree(mode,(d+1)%3),degree(mode,(d+2)%3))*area;
                const double* lo=traces.ghost[2*d] ? traces.ghost[2*d] : traces.wall[2*d];
                const double* hi=traces.ghost[2*d+1] ? traces.ghost[2*d+1] : traces.wall[2*d+1];
                for (std::size_t strip=0,base=0,fb=0;base<cells;++strip,base+=row,fb+=row+stride) {
                    for (std::size_t i=0;i<stride;++i) {
                        const auto fi=fm+(d==1 ? i*n+strip : strip*stride+i);
                        const auto l=base+i,r=l+row-stride;
                        jump[fb+i]=octree_cell_trace(phi,col,cells,l,false)-(lo ? lo[fi] : 0.);
                        jump[fb+row+i]=(hi ? hi[fi] : 0.)-octree_cell_trace(phi,col,cells,r,true);
                        if (!gradient) djump[fb+row+i]=traces.ghost[2*d+1] ?
                            traces.ghost[2*d+1][face_modes*area+fi]-octree_cell_trace(normal,col,cells,r,true) : 0.;
                    }
                    for (std::size_t i=stride;i<row;++i) {
                        jump[fb+i]=ldg_jump(phi,col,cells,base+i-stride,base+i);
                        if (!gradient) djump[fb+i]=ldg_jump(normal,col,cells,base+i-stride,base+i);
                    }
                }
                for (int j=0;j<col.size;++j) {
                    const auto* src=gradient ? phi : normal;
                    const auto* p1=j+1<col.size ? src+col.mode[j+1]*cells : nullptr;
                    const auto* p3=j+3<col.size ? src+col.mode[j+3]*cells : nullptr;
                    auto derivative=[&](std::size_t c) {
                        return p1 ? 2*(p1[c]+(p3 ? p3[c] : 0.)) : 0.;
                    };
                    const double parity=(j&1) ? -1 : 1;
                    const double factor=(gradient ? 1 : -1)*(2*j+1)*inv_dx;
                    double* out=(gradient ? normal : action)+col.mode[j]*cells;
                    for (std::size_t base=0,fb=0;base<cells;base+=row,fb+=row+stride) {
                        if constexpr (gradient) {
                            for (std::size_t i=0;i<row;++i)
                                out[base+i]=factor*(derivative(base+i)+parity*jump[fb+i]);
                            if (!traces.ghost[2*d+1]) for (std::size_t i=row-stride;i<row;++i)
                                out[base+i]+=factor*jump[fb+i+stride];
                        } else {
                            for (std::size_t i=0;i<row;++i) {
                                const double value=factor*(derivative(base+i)+
                                    djump[fb+i+stride]+jump[fb+i+stride]-parity*jump[fb+i]);
                                out[base+i]=(d ? out[base+i] : 0.)+value;
                            }
                        }
                    }
                }
            }
        }
    }
    void apply(const std::vector<double*>& phi,const std::vector<double*>& g,const wall_data* wall,bool laplace) {
        for (auto b:leaves) { in[b].phi=phi[b]; in[b].g=g[b]; }
        exchange.fill(in,6,7);
        for (auto b:leaves) {
            const auto t=traces(b,wall);
#ifdef OCTOTIGER_HAVE_PAN_CUDA
            if (cuda) { octree_ldg_gradient_cuda(phi[b],t,n,inv_dx,g[b]); continue; }
#endif
            block_operator<true>(phi[b],g[b],t,nullptr);
        }
        if (!laplace) return;
        exchange.fill(in,7,8);
        for (auto b:leaves) {
            const auto t=traces(b,wall);
#ifdef OCTOTIGER_HAVE_PAN_CUDA
            if (cuda) { octree_ldg_action_cuda(phi[b],g[b],t,n,inv_dx,action[b]); continue; }
#endif
            block_operator<false>(phi[b],g[b],t,action[b]);
        }
    }
    double dot(const std::vector<double*>& u,const std::vector<double*>& v) const {
        double out=0;
        for (auto b:leaves) for (int m=0;m<modes;++m) {
            const auto* l=u[b]+m*cells;
            const auto* r=v[b]+m*cells;
            double mode=0;
            for (std::size_t k=0;k<cells;++k) mode+=l[k]*r[k];
            out+=mode/inv_mass(m);
        }
        return global(out);
    }
    double precondition(const std::vector<double*>& out) {
        for (auto b:leaves) for (int m=0;m<modes;++m) {
            const auto* r=residual[b]+m*cells;
            auto* z=out[b]+m*cells;
            for (std::size_t k=0;k<cells;++k) z[k]=diagonal[m]*r[k];
        }
        coarse.add(residual,out);
        return dot(residual,out);
    }
    void solve(const std::vector<const double*>& rhs,const std::vector<double*>& phi,
            const std::vector<double*>& g,const wall_data& wall) {
        if (rhs.size()!=in.size() || phi.size()!=in.size() || g.size()!=in.size() || wall.size()!=in.size())
            throw std::invalid_argument("Pan LDG requires arrays in native node order");
        apply(phi,g,&wall,true);
        for (auto b:leaves) for (std::size_t k=0;k<span;++k) residual[b][k]=-rhs[b][k]-action[b][k];
        double product=precondition(direction);
        if (product==0) return;
        const double tolerance=1e-24*product;
        for (int iteration=0;iteration<limit;++iteration) {
            apply(direction,g,nullptr,true);
            const double curvature=dot(direction,action);
            if (!(curvature>0) || !std::isfinite(product))
                throw std::runtime_error("Pan LDG Poisson operator lost positive definiteness");
            const double alpha=product/curvature;
            for (auto b:leaves) for (std::size_t k=0;k<span;++k) {
                phi[b][k]+=alpha*direction[b][k];
                residual[b][k]-=alpha*action[b][k];
            }
            const double next=precondition(action);
            if (next<=tolerance) { apply(phi,g,&wall,false); return; }
            const double beta=next/product;
            for (auto b:leaves) for (std::size_t k=0;k<span;++k)
                direction[b][k]=action[b][k]+beta*direction[b][k];
            product=next;
        }
        throw std::runtime_error("Pan LDG multigrid Poisson solve did not converge");
    }
};
octree_ldg::octree_ldg(MPI_Comm comm,pan_exchange& halo,int n,double dx,
        const std::vector<std::array<int,3>>& locations,int level,
        const std::vector<multigrid::mesh_block>& blocks,bool cuda)
  :impl_(std::make_unique<implementation>(comm,halo,n,dx,locations,level,blocks,cuda)) {}
octree_ldg::~octree_ldg()=default;
void octree_ldg::solve(const std::vector<const double*>& rhs,const std::vector<double*>& phi,
        const std::vector<double*>& g,const std::vector<std::array<const double*,6>>& boundary) {
    impl_->solve(rhs,phi,g,boundary);
}
}
