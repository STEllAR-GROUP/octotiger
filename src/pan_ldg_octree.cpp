// Distributed under the Boost Software License, Version 1.0.
#include "pan_ldg_multilevel.hpp"

namespace octotiger::pan_dg {
namespace {
// A P3 trace is a sum over at most four normal Legendre coefficients.
template<int count>
struct ldg_normal_modes {
    const double* term[count];
    ldg_normal_modes(const double* field,const ldg_column& col,std::size_t cells) {
        for (int k=0;k<count;++k) term[k]=field+cells*col.mode[k];
    }
    template<bool upper>
    double trace(std::size_t c) const {
        double v=term[0][c];
        if constexpr (count>=2) v+=upper ? term[1][c] : -term[1][c];
        if constexpr (count>=3) v+=term[2][c];
        if constexpr (count>=4) v+=upper ? term[3][c] : -term[3][c];
        return v;
    }
    double jump(std::size_t lo,std::size_t hi) const {
        double v=term[0][hi]-term[0][lo];
        if constexpr (count>=2) v+=-term[1][hi]-term[1][lo];
        if constexpr (count>=3) v+=term[2][hi]-term[2][lo];
        if constexpr (count>=4) v+=-term[3][hi]-term[3][lo];
        return v;
    }
};

constexpr auto face_columns=[] {
    std::array<std::array<ldg_column,face_modes>,3> columns{};
    for (int d=0;d<3;++d) for (int m=0;m<modes;++m) if (!degree(m,d)) {
        const int f=face_mode(degree(m,(d+1)%3),degree(m,(d+2)%3));
        columns[d][f]=ldg_modes(m,d);
    }
    return columns;
}();
}
struct octree_ldg::implementation {
    MPI_Comm comm;
    pan_exchange& exchange;
    int n, ranks, limit;
    struct leaf_scale { double inv_dx,volume; std::array<double,modes> diagonal[8]; };
    std::vector<leaf_scale> scale;
    std::size_t cells,span;
    bool cuda;
    ldg_multilevel coarse;
    std::vector<std::size_t> leaves;
    std::unique_ptr<double[]> work, face_work;
    std::vector<double*> residual,direction,action;
    std::vector<octree_rhs_input> in;
    std::vector<int> local_level;
    std::vector<unsigned char> upper_wall;

    implementation(MPI_Comm c,pan_exchange& halo,int width,double dx,
            const std::vector<std::array<int,3>>& xyz,int level,
            const std::vector<multigrid::mesh_block>& blocks,bool device,const std::vector<int>& levels)
      :comm(c),exchange(halo),n(width),limit(256+128*n*(1<<level)),scale(level+1),
        cells(cell_count(n)),span(modes*cells),cuda(device),coarse(c,halo,n,dx,level,xyz,blocks),
        residual(blocks.size()),direction(blocks.size()),action(blocks.size()),in(blocks.size()),local_level(levels),upper_wall(blocks.size()) {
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
        if (local_level.empty()) {
            local_level.resize(blocks.size());
            for (auto b:leaves) local_level[b]=halo.level(b);
        }
        if (local_level.size()!=blocks.size()) throw std::invalid_argument("inconsistent Pan LDG geometry");
        for (auto b:leaves) {
            const int l=local_level[b];
            if (l<0 || l>level || l!=halo.level(b)) throw std::invalid_argument("inconsistent Pan leaf level");
            const int edge=(1<<l)-1;
            upper_wall[b]=(xyz[b][0]==edge)+2*(xyz[b][1]==edge)+4*(xyz[b][2]==edge);
        }
        for (int l=0;l<=level;++l) {
            auto& data=scale[l];
            data.inv_dx=std::ldexp(1/dx,l-level);
            data.volume=std::ldexp(1.0,3*(level-l));
            for (unsigned mask=0;mask<8;++mask) for (int m=0;m<modes;++m)
                data.diagonal[mask][m]=octree_ldg_inverse_diagonal(m,data.inv_dx,mask);
        }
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
    template<bool gradient,int d,int width>
    void block_axis(const double* __restrict__ phi,double* __restrict__ g,
            const ldg_octree_traces& traces,double inv_dx,double* __restrict__ action) {
        const std::size_t wn=width ? width : n,area=wn*wn,ncells=area*wn;
        const std::size_t stride=d==0 ? area : (d==1 ? wn : 1),row=wn*stride;
        double* __restrict__ jump=face_work.get();
        double* __restrict__ djump=jump+ncells+area;
        double* normal=g+d*modes*ncells;
        const double* lo=traces.ghost[2*d] ? traces.ghost[2*d] : traces.wall[2*d];
        const double* hi=traces.ghost[2*d+1] ? traces.ghost[2*d+1] : traces.wall[2*d+1];
        const double* g_hi=traces.ghost[2*d+1] ? traces.ghost[2*d+1]+face_modes*area : nullptr;
        for (int face_mode=0;face_mode<face_modes;++face_mode) {
            const auto& col=face_columns[d][face_mode];
            const auto fm=face_mode*area;
            auto build_jumps=[&](auto length) {
                constexpr int count=decltype(length)::value;
                const ldg_normal_modes<count> p(phi,col,ncells),vel(normal,col,ncells);
                for (std::size_t strip=0,base=0,fb=0;base<ncells;++strip,base+=row,fb+=row+stride) {
                    for (std::size_t i=0;i<stride;++i) {
                        const auto fi=fm+(d==1 ? i*wn+strip : strip*stride+i);
                        const auto l=base+i,r=l+row-stride;
                        jump[fb+i]=p.template trace<false>(l)-(lo ? lo[fi] : 0.);
                        jump[fb+row+i]=(hi ? hi[fi] : 0.)-p.template trace<true>(r);
                        if constexpr (!gradient) djump[fb+row+i]=g_hi ? g_hi[fi]-vel.template trace<true>(r) : 0.;
                    }
#pragma omp simd
                    for (std::size_t i=stride;i<row;++i) {
                        jump[fb+i]=p.jump(base+i-stride,base+i);
                        if constexpr (!gradient) djump[fb+i]=vel.jump(base+i-stride,base+i);
                    }
                }
            };
            switch (col.size) {
            case 1: build_jumps(std::integral_constant<int,1>{});break;
            case 2: build_jumps(std::integral_constant<int,2>{});break;
            case 3: build_jumps(std::integral_constant<int,3>{});break;
            default: build_jumps(std::integral_constant<int,4>{});break;
            }
            for (int j=0;j<col.size;++j) {
                const auto* src=gradient ? phi : normal;
                const auto* p1=j+1<col.size ? src+col.mode[j+1]*ncells : nullptr;
                const auto* p3=j+3<col.size ? src+col.mode[j+3]*ncells : nullptr;
                auto derivative=[&](std::size_t c) {
                    return p1 ? 2*(p1[c]+(p3 ? p3[c] : 0.)) : 0.;
                };
                const double parity=(j&1) ? -1 : 1;
                const double factor=(gradient ? 1 : -1)*(2*j+1)*inv_dx;
                double* out=(gradient ? normal : action)+col.mode[j]*ncells;
                for (std::size_t base=0,fb=0;base<ncells;base+=row,fb+=row+stride) {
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
    template<bool gradient>
    void block_operator(const double* phi,double* g,const ldg_octree_traces& traces,double inv_dx,double* action) {
        auto apply_axes=[&](auto width) {
            block_axis<gradient,0,width.value>(phi,g,traces,inv_dx,action);
            block_axis<gradient,1,width.value>(phi,g,traces,inv_dx,action);
            block_axis<gradient,2,width.value>(phi,g,traces,inv_dx,action);
        };
        if (n==8) apply_axes(std::integral_constant<int,8>{});
        else apply_axes(std::integral_constant<int,0>{});
    }
    // Accumulate each mode in native cell order, retaining the original
    // reduction order across modes and leaves.
    double add_dot(std::size_t b,const double* left,const double* right,double total) const {
        for (int m=0;m<modes;++m) {
            double mode=0;
            for (std::size_t i=0;i<cells;++i) mode+=left[i]*right[i];
            total+=mode*scale[local_level[b]].volume/inv_mass(m);
            left+=cells;
            right+=cells;
        }
        return total;
    }
    double dot(const std::vector<double*>& u,const std::vector<double*>& v) const {
        double sum=0;
        for (auto b:leaves) sum=add_dot(b,u[b],v[b],sum);
        return global(sum);
    }
    template<bool curvature=false>
    double apply(const std::vector<double*>& phi,const std::vector<double*>& g,const wall_data* wall,bool laplace) {
        for (auto b:leaves) { in[b].phi=phi[b]; in[b].g=g[b]; }
        exchange.fill(in,6,7);
        for (auto b:leaves) {
            const auto t=traces(b,wall);
            const double inv_dx=scale[local_level[b]].inv_dx;
#ifdef OCTOTIGER_HAVE_PAN_CUDA
            if (cuda) { octree_ldg_gradient_cuda(phi[b],t,n,inv_dx,g[b]); continue; }
#endif
            block_operator<true>(phi[b],g[b],t,inv_dx,nullptr);
        }
        if (!laplace) return 0.;
        double sum=0;
        exchange.fill(in,7,8);
        for (auto b:leaves) {
            const auto t=traces(b,wall);
            const double inv_dx=scale[local_level[b]].inv_dx;
#ifdef OCTOTIGER_HAVE_PAN_CUDA
            if (cuda) octree_ldg_action_cuda(phi[b],g[b],t,n,inv_dx,action[b]);
            else
#endif
                block_operator<false>(phi[b],g[b],t,inv_dx,action[b]);
            if constexpr (curvature) sum=add_dot(b,phi[b],action[b],sum);
        }
        if constexpr (curvature) return global(sum);
        return 0.;
    }
    // Consume the freshly updated residual while the block is in cache.
    template<class Update>
    double precondition(const std::vector<double*>& out,Update update) {
        for (auto b:leaves) {
            update(b);
            for (int m=0;m<modes;++m) {
                const auto* r=residual[b]+m*cells;
                auto* z=out[b]+m*cells;
                const auto& diag=scale[local_level[b]].diagonal;
                const unsigned wall=upper_wall[b];
                if (wall==0) {
                    const double factor=diag[0][m];
                    for (std::size_t k=0;k<cells;++k) z[k]=factor*r[k];
                } else {
                    const bool upper_z=wall&4;
                    const int length=n-int(upper_z);
                    std::size_t cell=0;
                    for (int i=0;i<n;++i) for (int j=0;j<n;++j,cell+=n) {
                        const unsigned mask=wall&((i==n-1)+2*(j==n-1));
                        const double factor=diag[mask][m];
                        for (int k=0;k<length;++k) z[cell+k]=factor*r[cell+k];
                        if (upper_z) z[cell+length]=diag[mask|4][m]*r[cell+length];
                    }
                }
            }
        }
        coarse.add(residual,out);
        return dot(residual,out);
    }
    void solve(const std::vector<const double*>& rhs,const std::vector<double*>& phi,
            const std::vector<double*>& g,const wall_data& wall) {
        if (rhs.size()!=in.size() || phi.size()!=in.size() || g.size()!=in.size() || wall.size()!=in.size())
            throw std::invalid_argument("Pan LDG requires arrays in native node order");
        apply(phi,g,&wall,true);
        double product=precondition(direction,[&](auto b) {
            auto* __restrict__ r=residual[b];
            const auto* __restrict__ source=rhs[b];
            const auto* __restrict__ image=action[b];
            for (std::size_t k=0;k<span;++k) r[k]=-source[k]-image[k];
        });
        if (product==0) return;
        const double tolerance=1e-24*product;
        for (int iteration=0;iteration<limit;++iteration) {
            const double curvature=apply<true>(direction,g,nullptr,true);
            if (!(curvature>0) || !std::isfinite(product))
                throw std::runtime_error("Pan LDG Poisson operator lost positive definiteness");
            const double alpha=product/curvature;
            const double next=precondition(action,[&](auto b) {
                auto* __restrict__ potential=phi[b];
                auto* __restrict__ r=residual[b];
                const auto* __restrict__ search=direction[b];
                const auto* __restrict__ image=action[b];
                for (std::size_t k=0;k<span;++k) {
                    potential[k]+=alpha*search[k];
                    r[k]-=alpha*image[k];
                }
            });
            if (next<=tolerance) { apply(phi,g,&wall,false); return; }
            const double beta=next/product;
            for (auto b:leaves) {
                auto* __restrict__ search=direction[b];
                const auto* __restrict__ z=action[b];
                for (std::size_t k=0;k<span;++k) search[k]=z[k]+beta*search[k];
            }
            product=next;
        }
        throw std::runtime_error("Pan LDG multigrid Poisson solve did not converge");
    }
};
octree_ldg::octree_ldg(MPI_Comm comm,pan_exchange& halo,int n,double dx,
        const std::vector<std::array<int,3>>& locations,int level,
        const std::vector<multigrid::mesh_block>& blocks,bool cuda,const std::vector<int>& levels)
  :impl_(std::make_unique<implementation>(comm,halo,n,dx,locations,level,blocks,cuda,levels)) {}
octree_ldg::~octree_ldg()=default;
void octree_ldg::solve(const std::vector<const double*>& rhs,const std::vector<double*>& phi,
        const std::vector<double*>& g,const std::vector<std::array<const double*,6>>& boundary) {
    impl_->solve(rhs,phi,g,boundary);
}
}
