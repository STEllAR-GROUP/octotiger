// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/unitiger/pan_dg.hpp"
#include "octotiger/unitiger/pan_dg_octree_rhs.hpp"
#include "octotiger/unitiger/pan_dg_wave.hpp"
#include "octotiger/unitiger/pan_periodic_time.hpp"

namespace octotiger::pan_dg {

// A reference may be positive at all nodal points yet have a negative
// subcell average. Condition its P3 coefficients before the equilibrium
// Poisson solve. Smooth admissible references need no copies.
struct fv_equilibrium {
    std::unique_ptr<double[]> fluid,rho,pressure;
    fv_equilibrium(const double* u,const double* re,const double* pe,std::size_t cells,
            double gamma,fv_fallback fallback) {
        if (fallback==fv_fallback::off) return;
        if (cells>std::numeric_limits<int>::max()) throw std::invalid_argument("Pan FV grid too large");
        const auto length=cells*modes;
        for (std::size_t c=0;c<cells;++c) {
            const auto theta=subcell_equilibrium_scale(re,pe,cells,c,gamma,true);
            if (theta==1) continue;
            if (theta<0) throw std::domain_error("Invalid Pan FV equilibrium cell mean");
            if (!fluid) {
                fluid=allocate_field(fields*length);rho=allocate_field(length);pressure=allocate_field(length);
                std::copy_n(u,fields*length,fluid.get());std::copy_n(re,length,rho.get());std::copy_n(pe,length,pressure.get());
            }
            for (int m=1;m<modes;++m) {
                const auto i=m*cells+c;
                rho[i]=theta*re[i];pressure[i]=theta*pe[i];
                for (int f=0;f<4;++f) fluid[f*length+i]=theta*u[f*length+i];
                const double perturb=u[4*length+i]-pe[i]/(gamma-1);
                fluid[4*length+i]=pressure[i]/(gamma-1)+theta*perturb;
            }
        }
    }
};

// One thread owns one new compact cell during changes of representation.
// Previously selected cells retain every evolved subcell value.
struct initialize_fv_cell {
    const double *modal,*energy,*old_sub;
    const int *selected,*previous;
    double *sub;
    int cells;
    double gamma;
    UNITIGER_HD void operator()(std::size_t id) const {
        const int c=selected[id],old=previous ? previous[c] : -1;
        constexpr int width=fields*subcells_per_cell;
        double* target=sub+id*width;
        if (old>=0) {
            for (int i=0;i<width;++i) target[i]=old_sub[std::size_t(old)*width+i];
            return;
        }
        double mean[fields];
        for (int f=0;f<fields;++f) mean[f]=(f==4 ? energy : modal+f*modes*cells)[c];
        double theta=1;
        for (int s=0;s<subcells_per_cell;++s) {
            double point[fields];
            for (int f=0;f<fields;++f)
                point[f]=target[f*subcells_per_cell+s]=subcell_average(modal+f*modes*cells+c,cells,s);
            if (energy!=modal+4*modes*cells) point[4]=subcell_average(energy+c,cells,s);
            const double bound=positivity_point(mean,point,gamma);
            theta=theta<bound ? theta : bound;
        }
        if (theta<1) for (int f=0;f<fields;++f) {
            const double center=modal[f*modes*cells+c];
            for (int s=0;s<subcells_per_cell;++s) {
                auto& a=target[f*subcells_per_cell+s]; a=center+theta*(a-center);
            }
        }
    }
};

struct restore_fv_field {
    const int* selected;
    const double* sub;
    double* modal;
    int cells;
    UNITIGER_HD void operator()(std::size_t i) const {
        const int c=selected[i/fields],f=i%fields;
        subcell_reconstruct(sub+i*subcells_per_cell,modal+f*modes*cells+c,cells);
    }
};

// Only the raw density can change before Poisson. Recover subcell thermal
// energy using the corrected density before deciding on momentum/energy repair.
struct repair_fv_density {
    double* sub;
    int* invalid;
    UNITIGER_HD void operator()(std::size_t id) const {
        if (subcell_limit_density(sub+id*fields*subcells_per_cell)>=0) return;
#ifdef __CUDA_ARCH__
        atomicExch(invalid,1);
#else
        throw std::domain_error("Invalid compact FV density mean");
#endif
    }
};
struct repair_fv_thermal {
    double *sub,*thermal,*modal,*gas;
    const int* selected;
    int cells;
    double gamma;
    int* invalid;
    UNITIGER_HD void operator()(std::size_t id) const {
        double* u=sub+id*fields*subcells_per_cell;
        double* e=thermal ? thermal+id*subcells_per_cell : u+4*subcells_per_cell;
        const double scale=subcell_limit_thermal(u,e,gamma);
        if (scale<0) {
#ifdef __CUDA_ARCH__
            atomicExch(invalid,1);
#else
            throw std::domain_error("Invalid compact FV internal energy mean");
#endif
        } else if (scale<1 && modal) {
            const int c=selected[id];
            double* total=modal+4*modes*cells+c;
            double binding[modes];
            for (int m=0;m<modes;++m) binding[m]=total[m*cells]-gas[m*cells+c];
            for (int f=1;f<fields;++f)
                subcell_reconstruct(u+f*subcells_per_cell,modal+f*modes*cells+c,cells);
            for (int m=0;m<modes;++m) gas[m*cells+c]=total[m*cells]-binding[m];
        }
    }
};

struct fv_gas_energy {
    const double *total,*gas,*sub;
    const int* selected;
    double* thermal;
    int cells;
    UNITIGER_HD void operator()(std::size_t i) const {
        const auto id=i/subcells_per_cell;
        const int c=selected[id],s=i%subcells_per_cell;
        double binding=gas[c]-total[c];
        for (int m=1;m<modes;++m)
            binding+=(gas[m*cells+c]-total[m*cells+c])*subcell_trial(m,s/49,s/7%7,s%7);
        thermal[i]=sub[(id*fields+4)*subcells_per_cell+s]+binding;
    }
};

struct analytic_face_modes {
    double *data,dx,time,gamma;
    int n;
    UNITIGER_HD void operator()(std::size_t entry) const {
        const int ij=entry%(n*n),m=entry/(n*n)%face_modes,f=entry/(n*n*face_modes)%fields;
        const int side=entry/(n*n*face_modes*fields),a=side/2,i=ij/n,j=ij%n;
        int b=0,d=0;
        for (int order=0;order<4;++order) if (m>=(order*(order+1))/2) {
            d=m-order*(order+1)/2;b=order-d;
        }
        double x[3],u[fields],moment=0;
        x[a]=(side&1) ? 1.0 : -1.0;
        for (int k=0;k<nq;++k) for (int l=0;l<nq;++l) {
            x[(a+1)%3]=-1+(i+(1+node(k))/2)*dx;
            x[(a+2)%3]=-1+(j+(1+node(l))/2)*dx;
            wave_state(x[0],x[1],x[2],time,gamma,u);
            moment+=u[f]*legendre(b,node(k))*legendre(d,node(l))*weight(k)*weight(l);
        }
        data[entry]=moment*((2*b+1)*(2*d+1)*0.25);
    }
};

// The backend supplies its compact index arrays, selection and data movement.
// Combine modal and subcell rates in the same RK/ADER state, so both sides of
// a mixed face use the same time weights as well as the same numerical flux.
template<class Allocate,class Map,class Copy,class Recover,class Select,class Layout,
    class Evaluate,class Limit,class Positive>
void periodic_fv_steps(double* modal,int cells,double gamma,double dt,int steps,time_integrator method,
        Allocate allocate,Map map,Copy copy,Recover recover,Select select,Layout install_layout,
        Evaluate evaluate,Limit limit,Positive positive) {
    const auto span=std::size_t(fields)*modes*cells;
    using buffer_type=decltype(allocate(span));
    buffer_type packed,stage,rhs,temporal;
    subcell_layout old;
    for (int step=0;step<steps;++step) {
        const double* current=packed ? packed.get() : modal;
        const double* energy=recover(current);
        auto next=select(current,energy);
        const auto selected=next.selected.size();
        const auto count=span+selected*fields*subcells_per_cell;
        const bool changed=!stage || next.selected!=old.selected;
        if (changed) {
            const auto arrays=install_layout(next,old);
            if (selected) {
                auto replacement=allocate(count);
                copy(replacement.get(),current,span);
                map(selected,initialize_fv_cell{current,energy,packed ? packed.get()+span : nullptr,
                    arrays.selected,old.selected.empty() ? nullptr : arrays.previous,
                    replacement.get()+span,cells,gamma});
                packed=std::move(replacement);
            } else if (packed) {
                copy(modal,packed.get(),span);
                packed.reset();
            }
            if (selected!=old.selected.size() || !stage) {
                stage.reset();rhs.reset();temporal.reset();
                stage=allocate(count);rhs=allocate(count);
                const auto needed=time_workspace_size(method,count);
                if (needed) temporal=allocate(needed);
            }
            old=std::move(next);
        }
        double* accepted=packed ? packed.get() : modal;
        const auto arrays=install_layout(old,old);
        auto readout=[&](double* u) {
            if (!selected) return;
            positive(u,u+span,arrays.selected,int(selected));
        };
        if (changed) readout(accepted);
        const auto view=[&](const double* u,double* out) {
            return subcell_view{arrays.index,arrays.selected,int(selected),u+span,nullptr,out+span,arrays.reference_scale};
        };
        auto spatial=[&](const double* u,double* out,double t) {
            evaluate(u,out,t+step*dt,view(u,out));
        };
        auto filter=[&](double* u,double* scratch,bool predictor) {
            limit(u,scratch,predictor);
            readout(u);
        };
        try {
            periodic_time_steps(accepted,stage.get(),rhs.get(),count,dt,1,method,
                allocate,map,copy,spatial,filter,temporal.get());
        } catch (...) {
            if (packed) copy(modal,packed.get(),span);
            throw;
        }
    }
    if (packed) copy(modal,packed.get(),span);
}
struct fv_indices { const int *index,*selected,*previous; const double* reference_scale; };
inline fv_indices host_fv_indices(const subcell_layout& next,const subcell_layout& previous) {
    return {next.index.data(),next.selected.data(),previous.index.data(),
        next.reference_scale.empty() ? nullptr : next.reference_scale.data()};
}
}
