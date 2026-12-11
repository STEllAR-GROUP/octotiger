// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_dg.hpp"
#include "octotiger/unitiger/pan_dg_gravity.hpp"
#include "octotiger/unitiger/pan_dual_energy.hpp"
#include "octotiger/unitiger/pan_dg_gravity_operator.hpp"
#include "octotiger/unitiger/pan_periodic_fv.hpp"
#include "octotiger/unitiger/pan_dg_oe.hpp"
#include "octotiger/gravity/pan_projection.hpp"
#include "octotiger/unitiger/pan_linear.hpp"
#include "octotiger/unitiger/pan_nodes.hpp"
#include "octotiger/unitiger/pan_dg_poisson.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <numeric>

namespace octotiger::pan_dg {
namespace {
constexpr int volume_nodes = nq*nq*nq;
constexpr int all_nodes = volume_nodes + 6*nq*nq;
struct projection_tables {
    double value[all_nodes][modes];
    constexpr projection_tables(node_rule rule) : value{} {
        for (int q = 0; q < all_nodes; ++q) {
            double x[3]{};
            if (q < volume_nodes) {
                x[0] = node(q/(nq*nq),rule);
                x[1] = node(q/nq%nq,rule);
                x[2] = node(q%nq,rule);
            } else {
                const int face = (q-volume_nodes)/(nq*nq);
                x[face/2] = face%2 ? 1 : -1;
                x[(face/2+1)%3] = node(q/nq%nq,rule);
                x[(face/2+2)%3] = node(q%nq,rule);
            }
            for (int m = 0; m < modes; ++m) {
                value[q][m] = basis(m,x[0],x[1],x[2]);
            }
        }
    }
};
constexpr projection_tables table{node_rule::legendre},lobatto_check{node_rule::lobatto};

// Contiguous rows follow the inner loop in each direction of the transform.
struct binding_quadrature {
    double basis[modes][volume_nodes];
    double project[volume_nodes][modes];
    constexpr binding_quadrature() : basis{},project{} {
        for (int q=0;q<volume_nodes;++q) for (int m=0;m<modes;++m) {
            basis[m][q]=table.value[q][m];
            project[q][m]=inv_mass(m)*basis[m][q]*0.125*
                weight(q/(nq*nq))*weight(q/nq%nq)*weight(q%nq);
        }
    }
};
constexpr binding_quadrature binding_table{};

void density_potential_values(const double* rho,const double* phi,std::size_t stride,
        double (&density)[volume_nodes],double (&potential)[volume_nodes]) {
    std::fill_n(density,volume_nodes,*rho);
    std::fill_n(potential,volume_nodes,*phi);
    for (int m=1;m<modes;++m) {
        const double r=rho[m*stride],v=phi[m*stride];
        for (int q=0;q<volume_nodes;++q) {
            density[q]+=binding_table.basis[m][q]*r;
            potential[q]+=binding_table.basis[m][q]*v;
        }
    }
}

double evaluate(const double* u, std::size_t cells, const double* row) {
    double result = u[0];
    for (int m=1; m<modes; ++m) result += row[m]*u[m*cells];
    return result;
}

// Eqs. (3.28), (3.32), with the uniform periodic background of Example 5.5.
// Use identical quadrature when adding and subtracting the binding energy.
} // namespace

static void convert_relative_energy(double* out, const double* energy, const double* rho,
        const double* phi, double mean, double sign, std::size_t cells, int threads,
        const double* rho_eq,const double* phi_eq) {
#pragma omp parallel for num_threads(threads) if(threads>1)
    for (std::size_t c=0; c<cells; ++c) {
        bool stationary=rho_eq!=nullptr;
        for (int m=0;stationary && m<modes;++m)
            stationary=rho[m*cells+c]==rho_eq[m*cells+c] && phi[m*cells+c]==phi_eq[m*cells+c];
        if (stationary) {
            for (int m=0;m<modes;++m) out[m*cells+c]=energy[m*cells+c];
            continue;
        }
        double density[volume_nodes],binding[volume_nodes];
        density_potential_values(rho+c,phi+c,cells,density,binding);
        if (rho_eq) {
            double ref_density[volume_nodes],ref_phi[volume_nodes];
            density_potential_values(rho_eq+c,phi_eq+c,cells,ref_density,ref_phi);
            for (int q=0;q<volume_nodes;++q)
                binding[q]=0.5*((density[q]-ref_density[q])*binding[q]+
                    (ref_density[q]-mean)*(binding[q]-ref_phi[q]));
        } else {
            for (int q=0;q<volume_nodes;++q) binding[q]*=0.5*(density[q]-mean);
        }
        double moment[modes]{};
        for (int q=0;q<volume_nodes;++q) for (int m=0;m<modes;++m)
            moment[m]+=binding_table.project[q][m]*binding[q];
        for (int m=0;m<modes;++m) {
            const auto i=m*cells+c;
            out[i]=energy[i]+sign*moment[m];
        }
    }
}

void convert_energy(double* out,const double* energy,const double* rho,const double* phi,
        double mean,double sign,std::size_t cells,int threads) {
    convert_relative_energy(out,energy,rho,phi,mean,sign,cells,threads,nullptr,nullptr);
}

std::size_t gravity_cells(const double* state, const double* rho_eq, const double* p_eq,
        int n, double dx, double gamma, double four_pi_G, double dt, int steps,node_rule rule,bool dual_energy,double sw1) {
    const auto cells = cell_count(n);
    if (!state || (dual_energy && (rho_eq || !(sw1>=0 && sw1<=1))) || (bool(rho_eq)!=bool(p_eq)) || !(dx>0 && dt>0 && gamma>1 && four_pi_G>0)
            || !std::isfinite(dx+dt+gamma+four_pi_G) || steps<1)
        throw std::invalid_argument("invalid Pan DG gravity parameters");
    for (std::size_t c=0; c<cells; ++c) {
        // Each tensor Legendre basis function is bounded by one. These
        // intervals certify every point at once. The margin covers rounding
        // in both the modal bound and the twenty-term nodal evaluation.
        const double* field[]={state+c,state+modes*cells+c,state+2*modes*cells+c,
            state+3*modes*cells+c,state+4*modes*cells+c,rho_eq ? rho_eq+c : nullptr,p_eq ? p_eq+c : nullptr};
        double center[7],radius[7];
        constexpr double margin=64*std::numeric_limits<double>::epsilon();
        for (int f=0;f<(rho_eq ? 7 : 5);++f) {
            center[f]=*field[f];
            double spread=0;
            for (int m=1;m<modes;++m) spread+=std::abs(field[f][m*cells]);
            radius[f]=spread+(std::abs(center[f])+spread)*margin;
        }
        const double* tau=dual_energy ? state+fields*modes*cells+c : nullptr;
        bool tau_positive=true;
        if (tau) {
            double spread=0;
            for (int m=1;m<modes;++m) spread+=std::abs(tau[m*cells]);
            tau_positive=tau[0]-spread>(std::abs(tau[0])+spread)*margin;
        }
        const double rho_min=center[0]-radius[0],energy_min=center[4]-radius[4];
        double momentum2=0;
        for (int d=1;d<=3;++d) {
            const double bound=std::abs(center[d])+radius[d];
            momentum2+=bound*bound;
        }
        const double ref_max=rho_eq ? center[5]+radius[5]+center[6]+radius[6] : 0.;
        const double max_sum=center[0]+radius[0]+ref_max+(gamma-1)*(center[4]+radius[4]);
        if (tau_positive && rho_min>std::numeric_limits<double>::min() && std::isfinite(max_sum)
                && (!rho_eq || (center[5]>radius[5] && center[6]>radius[6]))
                && (gamma-1)*(energy_min-0.5*(momentum2/rho_min)*(1+margin))>std::numeric_limits<double>::min())
            continue;
        for (int set=0;set<=(rule==node_rule::lobatto);++set)
        for (const auto& row : (set ? lobatto_check : table).value) {
            const double density=rho_eq ? evaluate(rho_eq+c,cells,row) : 0.0;
            const double equilibrium_pressure=p_eq ? evaluate(p_eq+c,cells,row) : 0.0;
            double u[fields];
            for (int f=0; f<fields; ++f)
                u[f] = evaluate(state+f*modes*cells+c,cells,row);
            if (!(u[0]>0) || (rho_eq && !(density>0 && equilibrium_pressure>0))
                    || !std::isfinite(density+equilibrium_pressure+u[0]))
                throw std::domain_error("invalid density or equilibrium pressure at a DG node");
            double p;
            if (tau) {
                const double tracer=evaluate(tau,cells,row);
                const double kinetic=(0.5/u[0])*(u[1]*u[1]+u[2]*u[2]+u[3]*u[3]);
                if (!(tracer>0 && std::isfinite(tracer) && std::isfinite(kinetic) && std::isfinite(u[4])))
                    throw std::domain_error("Invalid dual-energy state at a Pan DG node");
                p=(gamma-1)*dual_internal_energy(u[4],kinetic,tracer,gamma,sw1);
            } else p=pressure(u,1.0/u[0],gamma);
            if (!(p>0 && std::isfinite(p)))
                throw std::domain_error("invalid gas pressure at a DG node");
        }
    }
    return cells;
}

double advance_gravity_simd(double* state, const double* rho_eq, const double* p_eq,
        int n, double dx, double gamma, double four_pi_G, double dt, int steps, int threads,
        double* total_energy) {
    return advance_gravity_simd(state,rho_eq,p_eq,n,dx,gamma,four_pi_G,dt,steps,threads,
        total_energy,evolution_options{});
}

double advance_gravity_simd(double* state,const double* rho_eq,const double* p_eq,
        int n,double dx,double gamma,double four_pi_G,double dt,int steps,int threads,
        double* total_energy,const evolution_options& options) {
    if (!rho_eq || !p_eq) throw std::invalid_argument("missing periodic Pan gravity reference");
    if (threads<1) throw std::invalid_argument("invalid Pan DG CPU thread count");
#ifndef _OPENMP
    if (threads!=1) throw std::invalid_argument("Pan DG gravity build supports one CPU thread");
#endif
    const auto cells = gravity_cells(state,rho_eq,p_eq,n,dx,gamma,four_pi_G,dt,steps,options.nodes);
    fv_equilibrium setup(state,rho_eq,p_eq,cells,gamma,options.fallback);
    const auto* initial=setup.fluid ? setup.fluid.get() : state;
    if (setup.fluid) {rho_eq=setup.rho.get();p_eq=setup.pressure.get();}
    const auto count = modes*cells;
    const auto mean = double(std::accumulate(initial,initial+cells,0.0L)/cells);
    periodic_poisson solve(n,dx);
    auto phi_eq=allocate_field(count), g_eq=allocate_field(3*count);
    auto phi=allocate_field(count), g_delta=allocate_field(3*count);
    auto phi_dot=allocate_field(count), g_dot=allocate_field(3*count);
    auto gas_energy=allocate_field(count);
    auto base=allocate_field(fields*count);
    const bool limited=options.limiter!=modal_limiter::none;
    auto ref_energy=allocate_field(count);
    const auto begin=std::chrono::steady_clock::now();
    for (std::size_t i=0; i<count; ++i) phi_dot[i]=four_pi_G*rho_eq[i];
    solve.solve(phi_dot.get(),phi_eq.get(),g_eq.get());
    // phi_dot is free before each spatial residual and on the post-stage filter.
    auto potential = [&](const double* rho, double* gradient) {
        for (std::size_t i=0; i<count; ++i) phi_dot[i]=four_pi_G*(rho[i]-rho_eq[i]);
        solve.solve(phi_dot.get(),phi.get(),gradient);
        for (std::size_t i=0; i<count; ++i) phi[i]+=phi_eq[i];
    };

    std::copy_n(initial,fields*count,base.get());
    setup.fluid.reset();
    potential(base.get(),g_delta.get());
    convert_relative_energy(base.get()+4*count,base.get()+4*count,base.get(),phi.get(),mean,1,cells,threads,rho_eq,phi_eq.get());
    for (std::size_t i=0;i<count;++i) ref_energy[i]=p_eq[i]/(gamma-1);
    std::unique_ptr<double[]> thermal,total_gradient;
    std::size_t thermal_size=0;
    auto mixed=[&](const double* u,double* out,double,subcell_view fv) {
        potential(u,g_delta.get());
        convert_relative_energy(gas_energy.get(),u+4*count,u,phi.get(),mean,-1,cells,threads,rho_eq,phi_eq.get());
        if (fv.count) {
            const auto need=std::size_t(fv.count)*subcells_per_cell;
            if (need>thermal_size) {thermal=allocate_field(need);thermal_size=need;}
            if (!total_gradient) total_gradient=allocate_field(3*count);
            for (std::size_t i=0;i<3*count;++i) total_gradient[i]=g_eq[i]+g_delta[i];
            fv_gas_energy extract{u+4*count,gas_energy.get(),fv.conserved,fv.selected,thermal.get(),int(cells)};
            for (std::size_t i=0;i<need;++i) extract(i);
            fv.gas_energy=thermal.get();
        }
        auto spatial_rhs=[&](const double* pdot,const double* grad_dot) {
            if (fv.count) {
                octree_rhs_input v{};
                v.gas=u;v.energy=gas_energy.get();v.rho_eq=rho_eq;v.p_eq=p_eq;v.eq_energy=ref_energy.get();v.phi=phi.get();
                v.g=total_gradient.get();v.delta_g=g_delta.get();v.phi_dot=pdot;v.g_dot=grad_dot;
                v.n=n;v.dx=dx;v.gamma=gamma;v.four_pi_G=four_pi_G;v.nodes=options.nodes;v.fv=fv;v.periodic=true;
                octree_rhs_simd(v,out,nullptr);
                return;
            }
            gravity_rhs_simd(u,gas_energy.get(),rho_eq,p_eq,phi.get(),g_eq.get(),
                g_delta.get(),pdot,grad_dot,out,n,dx,gamma,four_pi_G,threads,options.nodes,ref_energy.get());
        };
        spatial_rhs(nullptr,nullptr);
        for (std::size_t i=0;i<count;++i) out[i]*=four_pi_G;
        solve.solve(out,phi_dot.get(),g_dot.get());
        spatial_rhs(phi_dot.get(),g_dot.get());
    };
    auto map=[&](std::size_t size,auto operation) {
#pragma omp parallel for simd num_threads(threads) if(threads>1) schedule(static)
        for (std::size_t i=0;i<size;++i) operation(i);
    };
    auto copy=[](double* dst,const double* src,std::size_t size) { std::copy_n(src,size,dst); };
    auto limit=[&](double* u,double* scratch,bool predictor) {
        if (!limited) return;
        if (!predictor) {
            potential(u,nullptr);
            convert_relative_energy(gas_energy.get(),u+4*count,u,phi.get(),mean,-1,cells,threads,rho_eq,phi_eq.get());
            if (options.limiter==modal_limiter::oe)
                apply_gravity_oe(u,scratch,rho_eq,ref_energy.get(),gas_energy.get(),n,dx,gamma,dt,threads);
            else limit_linear_periodic(u,n,gamma,threads,rho_eq,ref_energy.get(),gas_energy.get());
        }
        for (std::size_t c=0;c<cells;++c) limit_density_cell(u+c,cells,options.nodes);
        potential(u,nullptr);
        convert_relative_energy(gas_energy.get(),u+4*count,u,phi.get(),mean,-1,cells,threads,rho_eq,phi_eq.get());
        for (std::size_t c=0;c<cells;++c) limit_thermal_cell(u+c,gas_energy.get()+c,cells,gamma,options.nodes);
    };
    if (options.fallback==fv_fallback::off) {
        auto stage=allocate_field(fields*count),rhs=allocate_field(fields*count);
        auto eval=[&](const double* u,double* out,double t) { mixed(u,out,t,{}); };
        periodic_time_steps(base.get(),stage.get(),rhs.get(),fields*count,dt,steps,options.integrator,
            allocate_field,map,copy,eval,limit);
    } else {
        if (cells>std::numeric_limits<int>::max()) throw std::invalid_argument("Pan FV grid too large");
        auto recover=[&](const double* u) {
            potential(u,nullptr);
            convert_relative_energy(gas_energy.get(),u+4*count,u,phi.get(),mean,-1,cells,threads,rho_eq,phi_eq.get());
            return gas_energy.get();
        };
        auto choose=[&](const double* u,const double* gas) {
            subcell_layout l;
            l.choose(u,gas,rho_eq,ref_energy.get(),cells,gamma,options.fallback==fv_fallback::always);
            return l;
        };
        auto positive=[&](double* u,double* sub,const int* selected,int size) {
            for (int id=0;id<size;++id) repair_fv_density{sub,nullptr}(id);
            map(size*fields,restore_fv_field{selected,sub,u,int(cells)});
            for (int id=0;id<size;++id) limit_density_cell(u+selected[id],cells,options.nodes);
            recover(u);
            const auto length=std::size_t(size)*subcells_per_cell;
            if (length>thermal_size) {thermal=allocate_field(length);thermal_size=length;}
            map(length,fv_gas_energy{u+4*count,gas_energy.get(),sub,selected,thermal.get(),int(cells)});
            for (int id=0;id<size;++id) {
                repair_fv_thermal{sub,thermal.get(),u,gas_energy.get(),selected,int(cells),gamma,nullptr}(id);
                const int c=selected[id];
                limit_thermal_cell(u+c,gas_energy.get()+c,cells,gamma,options.nodes);
            }
        };
        periodic_fv_steps(base.get(),cells,gamma,dt,steps,options.integrator,allocate_field,map,
            copy,recover,choose,host_fv_indices,mixed,limit,positive);
    }
    double integral=0;
    if (total_energy) {
        long double sum=std::accumulate(base.get()+4*count,base.get()+4*count+cells,0.0L);
        for (int m=0;m<modes;++m) for (std::size_t c=0;c<cells;++c) {
            const auto i=m*cells+c;
            sum+=.5*(rho_eq[i]-(m==0 ? mean : 0))*phi_eq[i]/inv_mass(m);
        }
        integral=double(sum*dx*dx*dx);
    }
    potential(base.get(),nullptr);
    convert_relative_energy(base.get()+4*count,base.get()+4*count,base.get(),phi.get(),mean,-1,cells,threads,rho_eq,phi_eq.get());
    gravity_cells(base.get(),rho_eq,p_eq,n,dx,gamma,four_pi_G,dt,steps,options.nodes);
    std::copy_n(base.get(),fields*count,state);
    if (total_energy) *total_energy=integral;
    return std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
}
}
