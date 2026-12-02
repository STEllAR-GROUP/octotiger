// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/unitiger/mms_profile.hpp"
#include "octotiger/test_problems/amr/mms.hpp"
#include "octotiger/unitiger/convergence_norms.hpp"
#include "octotiger/unitiger/time_integrator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>

namespace {

constexpr int fields = 15;
constexpr double time0 = 0.173;
using unitiger_riemann::solver;
using state = std::array<double, fields>;

std::unique_ptr<double[]> buffer(int size) {
    std::unique_ptr<double[]> data(new double[size]);
#ifndef NDEBUG
    std::fill_n(data.get(), size, std::numeric_limits<double>::signaling_NaN());
#endif
    return data;
}

// The production potential field evolves separately from gas energy without
// gravity. Compare every field, including virtual physical ghost cells, to
// the independently evaluated Unitiger continuum equations in that form.
void check_amr_samples(int n) {
    const double h=1.0/n;
    unitiger_mms::profile gas(n,solver::legacy);
    auto expected=buffer(n*n*n);
    for (const auto t : {0.0,time0}) {
        for (const auto which : {amr_mms::quantity::state,amr_mms::quantity::forcing}) {
            const auto a=amr_mms::sample(h,t,which);
            if (a!=amr_mms::sample(h,t,which)) throw std::runtime_error("AMR unnecessarily rebuilt an RK snapshot");
            for (int f=0; f<fields; ++f) {
                if (which==amr_mms::quantity::state) gas.state(t,f,expected.get());
                else gas.source(t,f,expected.get());
                const int ghosts=which==amr_mms::quantity::state ? 3 : 0;
                for (int i=-ghosts; i<n+ghosts; ++i) for (int j=-ghosts; j<n+ghosts; ++j)
                    for (int k=-ghosts; k<n+ghosts; ++k) {
                    const auto x=[&](int q){return (q+0.5)*h-0.5;};
                    const int wrapped=(((i+n)%n)*n+(j+n)%n)*n+(k+n)%n;
                    const double v=a->field(f)[a->index(x(i),x(j),x(k))];
                    if (!(std::abs(v-expected[wrapped])<1e-13))
                        throw std::runtime_error("AMR manufactured average or gas-only forcing is inconsistent");
                }
            }
        }
    }
}

// A coarse cell average must equal the mean over its eight fine children,
// for both the manufactured state and the volume-integrated forcing.
void check_restriction(solver selected, unitiger_mms::eos_parameters eos) {
    constexpr int n = 8, m = 2*n;
    unitiger_mms::profile coarse(n,selected,unitiger_riemann::energy_flux::gas_plus_potential,eos);
    unitiger_mms::profile fine(m,selected,unitiger_riemann::energy_flux::gas_plus_potential,eos);
    auto a = buffer(n*n*n), b = buffer(m*m*m);
    for (auto evaluate : {&unitiger_mms::profile::state, &unitiger_mms::profile::source}) {
        for (int f = 0; f < fields; ++f) {
            (coarse.*evaluate)(time0, f, a.get());
            (fine.*evaluate)(time0 + 1.0, f, b.get()); // one full time period
            const auto bounds=std::minmax_element(a.get(),a.get()+n*n*n);
            const double scale=std::max({1.0,std::abs(*bounds.first),std::abs(*bounds.second)});
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    for (int k = 0; k < n; ++k) {
                        double sum = 0;
                        for (int di = 0; di < 2; ++di)
                            for (int dj = 0; dj < 2; ++dj)
                                for (int dk = 0; dk < 2; ++dk)
                                    sum += b[((2*i+di)*m + 2*j+dj)*m + 2*k+dk];
                        const double coarse_value = a[(i*n+j)*n+k];
                        if (!(std::abs(coarse_value - sum/8) < 1e-11*scale)) {
                            throw std::runtime_error("Inconsistent cell average or time periodicity");
                        }
                    }
                }
            }
        }
    }
}

// Independent Euler flux in direction d, including the passive fields and
// pressure torque in the angular-momentum flux. Use the local cell-average
// state as a point value; the resulting truncation error vanishes with dx.
double reference_pressure(const state& u,const unitiger_mms::eos_parameters& eos) {
    const double rho=u[0], kinetic=(u[4]*u[4]+u[5]*u[5]+u[6]*u[6])/(2*rho);
    const double eint=u[1]-kinetic;
    if (eos.kind==unitiger_mms::material::wd) {
        const long double x=std::cbrt(static_cast<long double>(rho)/eos.cold_b);
        const long double pc=eos.cold_a*(x*(2*x*x-3)*std::sqrt(1+x*x)+3*std::asinh(x));
        const long double ec=8*eos.cold_a/eos.cold_b*rho*(std::sqrt(1+x*x)-1)-pc;
        return pc+0.4*(eint-ec);
    }
    if (eos.kind==unitiger_mms::material::ipr) {
        double gas=0;
        for (int s=0; s<5; ++s) gas+=eos.gas_constant*u[10+s]*eos.inverse_mu[s];
        double lo=0,hi=std::min(0.4*eint/gas,std::pow(eint/eos.radiation_constant,0.25));
        for (int i=0; i<50; ++i) {
            const double t=(lo+hi)*0.5, t2=t*t;
            if (gas*t/0.4+eos.radiation_constant*t2*t2>eint) hi=t;
            else lo=t;
        }
        const double t=(lo+hi)*0.5;
        return gas*t+eos.radiation_constant*std::pow(t,4)/3;
    }
    return 0.4*eint;
}

double flux(const state& u,double pressure,int d,int f,const std::array<double,3>& x,solver selected) {
    const double velocity = u[4+d]/u[0];
    double value = u[f]*velocity;
    if (f == 1) value += velocity*(pressure + (selected == solver::hllc ? u[3] : 0.0));
    if (f == 4+d) value += pressure;
    if (f >= 7 && f < 10) {
        const int axis = f-7, j = (axis+1)%3, k = (axis+2)%3;
        if (d == k) value += x[j]*pressure;
        if (d == j) value -= x[k]*pressure;
    }
    return value;
}

std::array<double,fields> residual(int n,solver selected,unitiger_mms::eos_parameters eos) {
    const int count = n*n*n;
    unitiger_mms::profile manufactured(n,selected,unitiger_riemann::energy_flux::gas_plus_potential,eos);
    std::unique_ptr<state[]> u(new state[count]);
#ifndef NDEBUG
    for (int i = 0; i < count; ++i) u[i].fill(std::numeric_limits<double>::signaling_NaN());
#endif
    auto a = buffer(count), b = buffer(count), source = buffer(count);
    for (int f = 0; f < fields; ++f) {
        manufactured.state(time0, f, a.get());
        for (int i = 0; i < count; ++i) u[i][f] = a[i];
    }
    auto pressure=buffer(count);
    for (int i = 0; i < count; ++i) {
        const auto& cell = u[i];
        pressure[i]=reference_pressure(cell,eos);
        const double internal = cell[1] - (cell[4]*cell[4] + cell[5]*cell[5] + cell[6]*cell[6]) / (2*cell[0]);
        if (!(cell[0] > 0 && internal > 0 && cell[2] > 0))
            throw std::runtime_error("Nonphysical manufactured thermodynamic state");
        double density = 0;
        for (int f = 10; f < fields; ++f) {
            if (!(cell[f] > 0)) throw std::runtime_error("Nonpositive species density");
            density += cell[f];
        }
        if (!(std::abs(density - cell[0]) < 1e-12))
            throw std::runtime_error("Species densities do not sum to density");
    }
    std::array<double, fields> rms;
    constexpr double dt = 1e-5;
    for (int f = 0; f < fields; ++f) {
        manufactured.state(time0-dt, f, a.get());
        manufactured.state(time0+dt, f, b.get());
        manufactured.source(time0, f, source.get());
        double error = 0, scale = 0;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                for (int k = 0; k < n; ++k) {
                    const int cell = (i*n+j)*n+k;
                    const std::array<int,3> ijk{i,j,k};
                    const std::array<double,3> x{(i+.5)/n-.5,(j+.5)/n-.5,(k+.5)/n-.5};
                    const double ut = (b[cell]-a[cell]) / (2*dt);
                    double divergence = 0;
                    for (int d = 0; d < 3; ++d) {
                        auto shifted_flux = [&](int offset) {
                            auto p = ijk;
                            p[d] = (p[d]+n+offset)%n;
                            // The pressure-torque lever arm is transverse to d.
                            const int idx=(p[0]*n+p[1])*n+p[2];
                            return flux(u[idx],pressure[idx],d,f,x,selected);
                        };
                        divergence += (n/12.0)*(8*(shifted_flux(1)-shifted_flux(-1))
                            - (shifted_flux(2)-shifted_flux(-2)));
                    }
                    const double diff = ut + divergence - source[cell];
                    error += diff*diff;
                    scale += source[cell]*source[cell] + ut*ut + divergence*divergence;
                }
            }
        }
        rms[f] = std::sqrt(error/scale);
    }
    return rms;
}

void check_maximum_norms() {
    // The max error and max reference occur in different cells. The ratio
    // of their maxima is independent of cell volume.
    unitiger_convergence::norm_sums sums;
    sums.add(-3.0, 2.0);
    sums.add(1.0, -8.0);
    sums.add(2.0, 1.0);
    for (double volume : {0.125, 1.0}) {
        const auto result = sums.finish(volume);
        if (result.linf != 3.0 || result.relative_linf != 3.0/8.0)
            throw std::runtime_error("Incorrect absolute or relative maximum norm");
    }
}

// A unit increment at stage j isolates column j of the Butcher tableau.
// Check the input to every RHS evaluation and the final weight independently.
void check_rk4_tableau() {
    constexpr auto method = unitiger_time::integrator::rk4;
    constexpr int times_in_sixths[] = {0,1,2,3,4,2,3,4,5,6};
    if (unitiger_time::stages(method) != 10)
        throw std::runtime_error("SSPRK(10,4) requires ten RHS evaluations");
    for (int j=0; j<10; ++j) {
        double u=0.0, saved=0.0;
        for (int i=0; i<10; ++i) {
            const double a = i<=j ? 0.0 : i>=5 && j<5 ? 1.0/15.0 : 1.0/6.0;
            const auto c = unitiger_time::coefficients(method, i);
            if (!(std::abs(u-a)<2e-15 && std::abs(c.time_fraction-times_in_sixths[i]/6.0)<2e-15))
                throw std::runtime_error("Incorrect SSPRK(10,4) tableau entry");
            u = c.update(saved, u + (i==j ? c.step_fraction : 0.0));
        }
        if (!(std::abs(u-0.1)<2e-15))
            throw std::runtime_error("Incorrect SSPRK(10,4) output weight");
    }
}

// A time-dependent source exercises the RK stage times as well as the weights.
// u' = u + t^2, u(0) = 1 has u(1) = 3e - 5.
void check_time_orders() {
    using unitiger_time::integrator;
    int order=0;
    for (auto method : {integrator::rk1,integrator::rk2,integrator::rk3,integrator::rk4}) {
        ++order;
        if (unitiger_time::stages(method)!=(order==4 ? 10 : order))
            throw std::runtime_error("Incorrect number of RK stages");
        const int ssp = order==4 ? 6 : 1;
        if (unitiger_time::ssp_coefficient(method) != ssp ||
                unitiger_time::full_step_cfl(method, 0.125) != ssp*0.125)
            throw std::runtime_error("Incorrect SSP coefficient or full-step CFL");
        auto error=[&](int steps) {
            const double dt=1.0/steps;
            double u=1.0;
            for (int i=0; i<steps; ++i) {
                double saved=u;
                for (int s=0; s<unitiger_time::stages(method); ++s) {
                    const auto c=unitiger_time::coefficients(method,s);
                    const double t=(i+c.time_fraction)*dt;
                    u=c.update(saved, u+dt*c.step_fraction*(u+t*t));
                }
            }
            return std::abs(u-(3*std::exp(1.0)-5.0));
        };
        const double rate=std::log2(error(32)/error(64));
        if (!(std::abs(rate-order)<0.1))
            throw std::runtime_error("Incorrect nonautonomous RK convergence order");
    }
}

} // namespace

int main() {
    check_amr_samples(16);
    check_amr_samples(10);
    check_maximum_norms();
    check_rk4_tableau();
    check_time_orders();
    using unitiger_mms::material;
    for (auto kind : {material::ideal,material::wd,material::ipr}) {
        unitiger_mms::eos_parameters eos;
        eos.kind=kind;
        for (auto selected : {solver::hllc, solver::legacy}) {
            if (kind!=material::ideal && selected==solver::legacy) continue;
            check_restriction(selected,eos);
            auto coarse = residual(16,selected,eos), fine = residual(32,selected,eos);
            for (int f = 0; f < fields; ++f) {
                std::printf("EOS %d %s field %2d relative equation residual: %.3e -> %.3e\n",
                    int(kind), unitiger_riemann::name(selected), f, coarse[f], fine[f]);
                if (!(fine[f] < 1e-3 && fine[f] < 0.5*coarse[f] + 1e-8)) return 1;
            }
        }
    }
}
