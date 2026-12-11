// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_dg.hpp"
#include "octotiger/unitiger/pan_dg_gravity.hpp"
#include "octotiger/unitiger/pan_dg_gravity_operator.hpp"
#include "octotiger/unitiger/pan_dg_poisson.hpp"

#include <array>
#include <chrono>
#include <numeric>

namespace octotiger::pan_dg {
namespace {
constexpr int volume_nodes = nq*nq*nq;
constexpr int all_nodes = volume_nodes + 6*nq*nq;
struct projection_tables {
    double value[all_nodes][modes];
    double project[modes][volume_nodes];
    constexpr projection_tables() : value{}, project{} {
        for (int q = 0; q < all_nodes; ++q) {
            double x[3]{};
            if (q < volume_nodes) {
                x[0] = node(q/(nq*nq));
                x[1] = node(q/nq%nq);
                x[2] = node(q%nq);
            } else {
                const int face = (q-volume_nodes)/(nq*nq);
                x[face/2] = face%2 ? 1 : -1;
                x[(face/2+1)%3] = node(q/nq%nq);
                x[(face/2+2)%3] = node(q%nq);
            }
            for (int m = 0; m < modes; ++m) {
                value[q][m] = basis(m,x[0],x[1],x[2]);
                if (q < volume_nodes)
                    project[m][q] = inv_mass(m)*value[q][m]*0.125*
                        weight(q/(nq*nq))*weight(q/nq%nq)*weight(q%nq);
            }
        }
    }
};
constexpr projection_tables table{};

double evaluate(const double* u, std::size_t cells, const double* row) {
    double result = u[0];
    for (int m=1; m<modes; ++m) result += row[m]*u[m*cells];
    return result;
}

// Eqs. (3.28), (3.32), with the uniform periodic background of Example 5.5.
// Use identical quadrature when adding and subtracting the binding energy.
} // namespace

void convert_energy(double* out, const double* energy, const double* rho,
        const double* phi, double mean, double sign, std::size_t cells, int threads) {
#pragma omp parallel for num_threads(threads) if(threads>1)
    for (std::size_t c=0; c<cells; ++c) {
        double binding[volume_nodes];
        for (int q=0; q<volume_nodes; ++q)
            binding[q] = 0.5*(evaluate(rho+c,cells,table.value[q])-mean)
                *evaluate(phi+c,cells,table.value[q]);
        for (int m=0; m<modes; ++m) {
            double moment = 0.0;
            for (int q=0; q<volume_nodes; ++q) moment += table.project[m][q]*binding[q];
            const auto i=m*cells+c;
            out[i] = energy[i]+sign*moment;
        }
    }
}

std::size_t gravity_cells(const double* state, const double* rho_eq, const double* p_eq,
        int n, double dx, double gamma, double four_pi_G, double dt, int steps) {
    const auto cells = cell_count(n);
    if (!state || !rho_eq || !p_eq || !(dx>0 && dt>0 && gamma>1 && four_pi_G>0)
            || !std::isfinite(dx+dt+gamma+four_pi_G) || steps<1)
        throw std::invalid_argument("invalid Pan DG gravity parameters");
    for (std::size_t c=0; c<cells; ++c) {
        for (const auto& row : table.value) {
            const double density = evaluate(rho_eq+c,cells,row);
            const double equilibrium_pressure = evaluate(p_eq+c,cells,row);
            double u[fields];
            for (int f=0; f<fields; ++f)
                u[f] = evaluate(state+f*modes*cells+c,cells,row);
            if (!(density>0 && equilibrium_pressure>0 && u[0]>0)
                    || !std::isfinite(density+equilibrium_pressure+u[0]))
                throw std::domain_error("invalid density or equilibrium pressure at a DG node");
            const double p = pressure(u,1.0/u[0],gamma);
            if (!(p>0 && std::isfinite(p)))
                throw std::domain_error("invalid gas pressure at a DG node");
        }
    }
    return cells;
}

double advance_gravity_simd(double* state, const double* rho_eq, const double* p_eq,
        int n, double dx, double gamma, double four_pi_G, double dt, int steps, int threads,
        double* total_energy) {
    if (threads<1) throw std::invalid_argument("invalid Pan DG CPU thread count");
#ifndef _OPENMP
    if (threads!=1) throw std::invalid_argument("Pan DG gravity build supports one CPU thread");
#endif
    const auto cells = gravity_cells(state,rho_eq,p_eq,n,dx,gamma,four_pi_G,dt,steps);
    const auto count = modes*cells;
    const auto mean = double(std::accumulate(state,state+cells,0.0L)/cells);
    periodic_poisson solve(n,dx);
    auto phi_eq=allocate_field(count), g_eq=allocate_field(3*count);
    auto phi=allocate_field(count), g_delta=allocate_field(3*count);
    auto phi_dot=allocate_field(count), g_dot=allocate_field(3*count);
    auto gas_energy=allocate_field(count);
    auto base=allocate_field(fields*count), stage=allocate_field(fields*count);
    auto rhs=allocate_field(fields*count);
    const auto begin=std::chrono::steady_clock::now();
    for (std::size_t i=0; i<count; ++i) rhs[i]=four_pi_G*rho_eq[i];
    solve.solve(rhs.get(),phi_eq.get(),g_eq.get());
    auto potential = [&](const double* rho, double* gradient) {
        for (std::size_t i=0; i<count; ++i) rhs[i]=four_pi_G*(rho[i]-rho_eq[i]);
        solve.solve(rhs.get(),phi.get(),gradient);
        for (std::size_t i=0; i<count; ++i) phi[i]+=phi_eq[i];
    };

    std::copy_n(state,fields*count,base.get());
    potential(state,g_delta.get());
    convert_energy(base.get()+4*count,state+4*count,state,phi.get(),mean,1,cells,threads);
    constexpr double beta[] = {1.0,0.25,2.0/3.0};
    for (int step=0; step<steps; ++step) {
        for (int s=0; s<3; ++s) {
            const double* u = s==0 ? base.get() : stage.get();
            if (step!=0 || s!=0) potential(u,g_delta.get());
            convert_energy(gas_energy.get(),u+4*count,u,phi.get(),mean,-1,cells,threads);
            auto spatial_rhs = [&](const double* pdot,const double* grad_dot) {
                gravity_rhs_simd(u,gas_energy.get(),rho_eq,p_eq,phi.get(),g_eq.get(),
                    g_delta.get(),pdot,grad_dot,rhs.get(),n,dx,gamma,four_pi_G,threads);
            };
            spatial_rhs(nullptr,nullptr);
            for (std::size_t i=0; i<count; ++i) rhs[i]*=four_pi_G;
            solve.solve(rhs.get(),phi_dot.get(),g_dot.get());
            spatial_rhs(phi_dot.get(),g_dot.get());
            for (std::size_t i=0; i<fields*count; ++i)
                stage[i]=base[i]+beta[s]*((u[i]-base[i])+dt*rhs[i]);
        }
        base.swap(stage);
    }
    const double integral = total_energy ? double(std::accumulate(
        base.get()+4*count,base.get()+4*count+cells,0.0L)*dx*dx*dx) : 0;
    potential(base.get(),nullptr);
    convert_energy(base.get()+4*count,base.get()+4*count,base.get(),phi.get(),mean,-1,cells,threads);
    gravity_cells(base.get(),rho_eq,p_eq,n,dx,gamma,four_pi_G,dt,steps);
    std::copy_n(base.get(),fields*count,state);
    if (total_energy) *total_energy=integral;
    return std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
}
}
