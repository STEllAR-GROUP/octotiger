// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/gravity/pan_octree_oe.hpp"
#include <cstdio>
#include "octotiger/unitiger/pan_linear.hpp"
#include "octotiger/unitiger/pan_dual_energy.hpp"
#include "octotiger/unitiger/pan_dg.hpp"
#include "octotiger/unitiger/pan_octree_oe_kernel.hpp"

namespace octotiger::pan_dg {

void apply_octree_linear(MPI_Comm comm,pan_exchange& halo,const std::vector<octree_oe_block>& blocks,
        int n,double gamma,bool cuda) {
    const int cells=n*n*n;
    auto view=[&](const octree_oe_block& b) {
        return linear_state{b.state,b.gas_energy,b.rho_eq,b.gas_energy_eq,std::size_t(cells),gamma,false,b.dual_energy,b.sw1};
    };
    std::vector<std::size_t> troubled;
    for (std::size_t i=0;i<blocks.size();++i) if (blocks[i].state) {
        const auto v=view(blocks[i]);
        for (int c=0;c<cells;++c) if (linear_troubled(v,c)) {
            troubled.push_back(i);
            break;
        }
    }
    int active=!troubled.empty();
    MPI_Allreduce(MPI_IN_PLACE,&active,1,MPI_INT,MPI_MAX,comm);
    if (!active) return;
    std::vector<octree_rhs_input> exchanged(blocks.size());
    for (std::size_t i=0;i<blocks.size();++i) {
        const auto& b=blocks[i];
        if (!b.state) continue;
        const auto v=view(b);
        for (int c=0;c<cells;++c) {
            double w[fields];
            linear_mean(v,c,w);
            for (int f=0;f<fields;++f) b.scratch[f*cells+c]=w[f];
        }
        exchanged[i].gas=b.scratch;
    }
    halo.fill_means(exchanged);
    for (const auto i:troubled) {
        const auto& b=blocks[i];
        const auto v=view(b);
        const auto& in=exchanged[i];
        linear_leaf_faces faces;
        faces.outflow=b.outflow;
        std::copy_n(in.ghost,6,faces.ghost);
        std::copy_n(in.finer,6,faces.finer);
        std::copy_n(in.coarser,6,faces.coarser);
        if (cuda) {
#ifdef OCTOTIGER_HAVE_PAN_CUDA
            limit_linear_leaf_cuda(v,b.scratch,faces,n);
#else
            throw std::logic_error("Pan CUDA linear limiter is unavailable");
#endif
        } else for (int c=0;c<cells;++c) linear_cell(v,c,linear_leaf_neighbor{v,b.scratch,faces,n,c});
    }
}

void apply_octree_oe(MPI_Comm comm,pan_exchange& halo,const std::vector<octree_oe_block>& local,
        int n,double dx,double gamma,double dt,bool cuda,const oe_stage_context* context) {
    const int cells=n*n*n, count=modes*cells, face_count=(n+1)*n*n;
    // Perturbation means, physical means, absolute total energy, cell count,
    // and a collective error indicator fit into one small reduction.
    double stats[2*fields+3]{};
    constexpr int energy_scale=2*fields, cell_count=energy_scale+1, invalid=cell_count+1;
    for (const auto& b:local) if (b.state) {
        const double h=b.dx>0 ? b.dx : dx, volume=h*h*h;
        for (int f=0;f<fields;++f) {
            const auto* ref=f==0 ? b.rho_eq : f==4 ? b.total_energy_eq : nullptr;
            const double* state=b.state+f*count;
            double* perturb=b.scratch+f*count;
            if (ref) {
#pragma omp simd
                for (int i=0;i<count;++i) perturb[i]=state[i]-ref[i];
            } else std::copy_n(state,count,perturb);
            for (int c=0;c<cells;++c) {
                stats[f]+=volume*perturb[c];
                stats[fields+f]+=volume*(f==4 ? b.gas_energy[c] : state[c]);
            }
        }
        for (int c=0;c<cells;++c) {
            const double mean[]={b.state[c],b.state[count+c],b.state[2*count+c],
                b.state[3*count+c],b.gas_energy[c]};
            const double kinetic=mean[0]>0 ?
                0.5*(1.0/mean[0])*(mean[1]*mean[1]+mean[2]*mean[2]+mean[3]*mean[3]) :
                std::numeric_limits<double>::quiet_NaN();
            const double tau=b.dual_energy ? b.state[fields*count+c] : 0.0;
            const double heat=b.dual_energy ? dual_internal_energy(mean[4],kinetic,tau,gamma,b.sw1) : mean[4]-kinetic;
            if (b.dual_energy && dual_uses_tau(mean[4],kinetic,b.sw1))
                stats[fields+4]+=volume*((kinetic+heat)-mean[4]);
            const bool valid=mean[0]>0 && heat>0 && std::isfinite(mean[0]) && std::isfinite((gamma-1)*heat)
                && std::isfinite(kinetic) && std::isfinite(mean[4])
                && (!b.dual_energy || (tau>0 && std::isfinite(tau)));
            if (!stats[invalid] && !valid) {
                stats[invalid]=1;
                const std::size_t i=&b-local.data();
                const auto xyz=context ? context->leaf_coordinates[i] : std::array<int,3>{-1,-1,-1};
                const double p=(gamma-1)*heat;
                int rank;
                MPI_Comm_rank(comm,&rank);
                std::fprintf(stderr,"Pan OE inadmissible mean rank=%d level=%d leaf=(%d,%d,%d) "
                    "cell=(%d,%d,%d) time=%.17g dt=%.17g batch_step=%d integrator=%s stage=%d "
                    "rho=%.17g mx=%.17g my=%.17g mz=%.17g conserved_energy=%.17g "
                    "gas_energy=%.17g raw_internal=%.17g tau=%.17g pressure=%.17g\n",rank,halo.level(i),xyz[0],xyz[1],xyz[2],
                    c/(n*n),c/n%n,c%n,context ? context->time : 0.,dt,context ? context->step : -1,
                    context ? context->integrator : "unknown",context ? context->stage : -1,
                    mean[0],mean[1],mean[2],mean[3],b.state[4*count+c],mean[4],mean[4]-kinetic,tau,p);
            }
            stats[energy_scale]+=volume*std::abs(b.state[4*count+c]);
        }
        stats[cell_count]+=volume*cells;
    }
    MPI_Allreduce(MPI_IN_PLACE,stats,2*fields+3,MPI_DOUBLE,MPI_SUM,comm);
    if (stats[invalid]!=0 || stats[cell_count]==0)
        throw std::domain_error("Pan OE requires positive finite gas means");
    for (int i=0;i<=energy_scale;++i) stats[i]/=stats[cell_count];

    double scale[fields], maximum[fields]{};
    for (int f=0;f<fields;++f) scale[f]=oe_reference_scale(f,stats+fields,gamma);
    scale[4]=std::max(scale[4],stats[energy_scale]);
    for (const auto& b:local) if (b.state) for (int f=0;f<fields;++f) {
        const double* p=b.scratch+f*count;
        const double threshold=32*std::numeric_limits<double>::epsilon()*scale[f];
        for (int c=0;c<cells;++c) {
            // |P_j| <= 1. Skip quadrature only when it cannot affect this
            // maximum or cannot activate a constant component's jump sensor.
            double bound=std::abs(p[c]-stats[f]);
            for (int m=1;m<modes;++m) bound+=std::abs(p[m*cells+c]);
            if (bound>std::max(threshold,maximum[f]))
                maximum[f]=std::max(maximum[f],oe_deviation(p+c,cells,stats[f]));
        }
    }
    MPI_Allreduce(MPI_IN_PLACE,maximum,fields,MPI_DOUBLE,MPI_MAX,comm);
    oe_faces faces{};
    bool active=false;
    for (int f=0;f<fields;++f) {
        faces.inverse[f]=inverse_deviation(maximum[f],scale[f]);
        active|=faces.inverse[f]!=0;
    }
    if (!active) return;

    // Reuse the hydrodynamic face plan and its storage. Derivatives through
    // third order on a face require the 20 volume coefficients of each field.
    std::vector<octree_rhs_input> faces_by_leaf(local.size());
    for (std::size_t b=0;b<local.size();++b) faces_by_leaf[b].gas=local[b].scratch;
    halo.fill_oe(faces_by_leaf);
    auto speeds=allocate_field(3*cells), factors=allocate_field(3*cells);
    auto scores=cuda ? std::unique_ptr<double[]>{} : allocate_field(4*face_count);
    for (std::size_t i=0;i<local.size();++i) {
        const auto& b=local[i];
        if (!b.state) continue;
        std::copy_n(faces_by_leaf[i].ghost,6,faces.ghost);
        std::copy_n(faces_by_leaf[i].finer,6,faces.finer);
        faces.outflow=b.outflow;
        const double dt_over_dx=dt/(b.dx>0 ? b.dx : dx);
        for (int c=0;c<cells;++c) {
            const double mean[]={b.state[c],b.state[count+c],b.state[2*count+c],
                b.state[3*count+c],b.gas_energy[c]};
            const double inv_rho=1.0/mean[0];
            const double kinetic=0.5*inv_rho*(mean[1]*mean[1]+mean[2]*mean[2]+mean[3]*mean[3]);
            const double heat=b.dual_energy ? dual_internal_energy(mean[4],kinetic,b.state[fields*count+c],gamma,b.sw1)
                : mean[4]-kinetic;
            const double cs=std::sqrt(gamma*inv_rho*((gamma-1)*heat));
            for (int d=0;d<3;++d) speeds[d*cells+c]=std::abs(mean[d+1]*inv_rho)+cs;
        }
#ifdef OCTOTIGER_HAVE_PAN_CUDA
        if (cuda) octree_oe_factors_cuda(b.scratch,faces,speeds.get(),n,dt_over_dx,factors.get());
        else
#endif
        {
            if (cuda) throw std::logic_error("Pan OE CUDA kernel is unavailable");
            for (int d=0;d<3;++d) {
                for (int face=0;face<face_count;++face)
                    oe_face(b.scratch,faces,n,d,face,scores.get()+4*face);
                for (int c=0;c<cells;++c) oe_accumulate(factors.get(),scores.get(),speeds.get(),n,d,c,dt_over_dx);
            }
        }
        for (int m=1;m<modes;++m) {
            const int order=degree(m,0)+degree(m,1)+degree(m,2);
            const double* factor=factors.get()+(order-1)*cells;
            if (b.dual_energy) {
                double* tau=b.state+(fields*modes+m)*cells;
#pragma omp simd
                for (int c=0;c<cells;++c) tau[c]+=factor[c]*tau[c];
            }
            for (int f=0;f<fields;++f) {
                const int off=(f*modes+m)*cells;
#pragma omp simd
                for (int c=0;c<cells;++c) b.state[off+c]+=factor[c]*b.scratch[off+c];
            }
        }
    }
}
}
