// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/carbuncle.hpp"
#include "octotiger/unitiger/unitiger.hpp"
#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/hydro_impl/advance.hpp"
#include "octotiger/unitiger/hydro_impl/output.hpp"
#include "octotiger/unitiger/reconstruction_flux.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace unitiger_carbuncle {
namespace {

using ph = physics<2>;
using geo = cell_geometry<2,grid_size>;
constexpr int fields = ph::spc_i+1;
constexpr double gamma_gas = 1.4;
// The upstream gas has unit density and sound speed. A stationary normal
// shock fixes the downstream state by the Rankine-Hugoniot relations.
constexpr double p1 = 1.0/gamma_gas;
constexpr double r2 = (gamma_gas+1)*mach*mach/((gamma_gas-1)*mach*mach+2);
constexpr double p2 = p1*(1+2*gamma_gas/(gamma_gas+1)*(mach*mach-1));
constexpr double v2 = mach/r2;

int index(int axis, int normal, int transverse) {
    return (normal+geo::H_BW)*geo::H_DN[axis] + (transverse+geo::H_BW)*geo::H_DN[1-axis];
}

void initialize(hydro::state_type& u, hydro::x_type& x, int axis, double seed) {
    for (auto& field : u) field.reserve(geo::H_N3);
    for (auto& coordinate : x) coordinate.reserve(geo::H_N3);
    constexpr double e1 = p1/(gamma_gas-1), e2 = p2/(gamma_gas-1);
    const double tau1 = std::pow(e1,1/gamma_gas), tau2 = std::pow(e2,1/gamma_gas);
    for (int i=0; i<geo::H_N3; ++i) {
        const auto position = [i](int d) { return i/geo::H_DN[d]%geo::H_NX - geo::H_BW; };
        for (int d=0; d<2; ++d) x[d].push_back((position(d)+0.5-grid_size/2)*dx);
        // A two-row displacement excites the odd/even mode. A weaker four-row
        // displacement breaks reflection symmetry so transverse velocity can grow.
        const int row = (position(1-axis)+grid_size)%grid_size;
        const double ripple = (row%2 ? -1.0 : 1.0) + (row%4==1 ? 0.25 : row%4==3 ? -0.25 : 0.0);
        // Grid-aligned shock stability depends on its subcell position. With
        // 70% downstream gas in the central column, both uncorrected CWENO
        // reconstructions amplify the seeded mode within three box crossings.
        const double fraction = std::clamp(position(axis)-grid_size/2+0.7+seed*ripple, 0.0, 1.0);
        const auto mix = [fraction](double a, double b) { return a+fraction*(b-a); };
        const double rho = mix(1,r2);
        u[ph::rho_i].push_back(rho);
        u[ph::egas_i].push_back(mix(e1+0.5*mach*mach, e2+0.5*mach*v2));
        u[ph::tau_i].push_back(mix(tau1,tau2));
        u[ph::pot_i].push_back(0);
        u[ph::sx_i+axis].push_back(mach);
        u[ph::sx_i+1-axis].push_back(0);
        u[ph::lx_i].push_back((axis==0 ? -1 : 1)*x[1-axis][i]*mach);
        u[ph::spc_i].push_back(rho);
    }
}

// Hydro advances only interior cells, so the normal ghost cells retain the
// two reservoir states. Translate the orbital part of angular momentum when
// filling transverse periodic ghosts at their physical positions.
void periodic(hydro::state_type& u, const hydro::x_type& x, int axis) {
    for (int i=0; i<grid_size; ++i) for (int k=0; k<geo::H_BW; ++k) {
        for (int j : {k-geo::H_BW, grid_size+k}) {
            const int dst=index(axis,i,j), src=index(axis,i,(j+grid_size)%grid_size);
            for (int f=0; f<fields; ++f) u[f][dst]=u[f][src];
            u[ph::lx_i][dst] += (axis==0 ? -1 : 1)*(x[1-axis][dst]-x[1-axis][src])*u[ph::sx_i+axis][src];
        }
    }
}

amplitudes measure(const hydro::state_type& u, int axis) {
    amplitudes result{0,0};
    for (int i=0; i<grid_size; ++i) {
        double alternating=0;
        for (int j=0; j<grid_size; ++j) {
            const int cell=index(axis,i,j);
            const double rho=u[ph::rho_i][cell], velocity=u[ph::sx_i+1-axis][cell]/rho;
            if (!(rho>0 && std::isfinite(rho) && std::isfinite(velocity)))
                throw std::runtime_error("Invalid state in Mach-8 shock diagnostics");
            alternating += (j%2 ? -rho : rho);
            result.transverse_speed=std::max(result.transverse_speed,std::abs(velocity)/mach);
        }
        result.density=std::max(result.density,std::abs(alternating)/(grid_size*(r2-1)));
    }
    return result;
}

} // namespace

amplitudes run(unitiger_reconstruction::scheme reconstruction, unitiger_riemann::solver riemann,
        unitiger_time::integrator integrator, double stop_time, int axis, double seed,
        bool write_output, bool create, bool compare) {
    if (axis!=0 && axis!=1) throw std::invalid_argument("Carbuncle shock axis must be 0 or 1");
    if (!(stop_time>0 && std::isfinite(stop_time) && std::isfinite(seed)))
        throw std::invalid_argument("Carbuncle stop time must be positive and finite, and seed must be finite");
    ph::set_n_species(1);
    ph::update_n_field();
    ph::set_fgamma(gamma_gas);
    hydro_computer<2,grid_size,ph> computer;
    hydro::state_type u(fields), saved;
    hydro::x_type x(2);
    initialize(u,x,axis,seed);
    std::array<std::array<std::array<double,geo::H_N3>,fields>,2> flux;
#ifndef NDEBUG
    for (auto& axis_flux : flux) for (auto& field : axis_flux)
        field.fill(std::numeric_limits<double>::signaling_NaN());
#endif
    const auto snapshot = [&](int num, double t, amplitudes a) {
        computer.output(u,x,num,t);
        std::printf("Mach-8 carbuncle %s %s %s axis %c seed %.8g dx %.8g t %.9g "
                    "alternating density %.9g max transverse speed %.9g\n",
            unitiger_reconstruction::name(reconstruction), unitiger_riemann::name(riemann),
            unitiger_time::name(integrator), axis==0 ? 'x' : 'y', seed, dx, t,
            a.density,a.transverse_speed);
    };
    if (write_output) snapshot(0,0.0,measure(u,axis));
    const int stages=unitiger_time::stages(integrator);
    const double cfl=unitiger_time::full_step_cfl(integrator,0.2);
    const bool packed=reconstruction!=unitiger_reconstruction::scheme::legacy;
    unitiger_reconstruction::stage_capture<2> captured;
    int step=0;
    for (double t=0; t<stop_time;) {
        if (stages>1) saved=u;
        double dt=0;
        for (int stage=0; stage<stages; ++stage) {
            auto* capture=(create || compare) && stage==stages-1 ? &captured : nullptr;
            const double speed=unitiger_reconstruction::stage_flux(
                reconstruction,riemann,computer,u,flux,x,0.0,nullptr,capture).a;
            if (!(speed>0 && std::isfinite(speed))) throw std::runtime_error("Invalid shock wave speed");
            if (stage==0) {
                dt=std::min(cfl*dx/speed,stop_time-t);
                if (!(t+dt>t)) throw std::runtime_error("Shock timestep does not advance time");
            }
            computer.advance(saved,u,flux,x,dx,dt,unitiger_time::coefficients(integrator,stage),0.0);
            periodic(u,x,axis);
        }
        computer.post_process(u,x,dx);
        periodic(u,x,axis);
        t+=dt;
        ++step;
        if (create || compare) {
            unitiger_io::stage_reference(computer,u,*captured.traces,flux,fields,step,"CARBUNCLE",packed,create);
            if (t>=stop_time)
                unitiger_io::stage_reference(computer,u,*captured.traces,flux,fields,-1,"CARBUNCLE",packed,create);
        }
    }
    const auto result=measure(u,axis);
    if (write_output) snapshot(1,stop_time,result);
    return result;
}

} // namespace unitiger_carbuncle
