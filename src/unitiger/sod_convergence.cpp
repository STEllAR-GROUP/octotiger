// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/unitiger/sod_convergence.hpp"
#include "octotiger/unitiger/nonideal_sod_reference.hpp"
#include "octotiger/unitiger/convergence_report.hpp"
#include "octotiger/unitiger/unitiger.hpp"
#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/hydro_impl/advance.hpp"
#include "octotiger/unitiger/reconstruction_flux.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <future>
#include <functional>
#include <optional>
#include <iomanip>
#include <limits>
#include <ostream>
#include <stdexcept>

namespace unitiger_sod {
namespace {

using phys = physics<1>;
using unitiger_convergence::study;
using error_row = std::array<unitiger_convergence::error_norms, 3>;
constexpr int fields = phys::spc_i + 5;
using unitiger_convergence::final_time;
constexpr double gamma = 1.4;

struct grid_result {
    int cells, steps;
    double time, seconds;
    error_row errors;
    double max_pressure_error, max_velocity_error;
    unitiger_riemann::fallback_counts fallbacks;
};

std::array<double, fields> initial_fields(const state& s) {
    std::array<double, fields> values{};
    values[phys::rho_i] = values[phys::spc_i] = s.density;
    values[phys::sx_i] = s.momentum;
    values[phys::egas_i] = s.energy;
    const double internal = s.energy - (0.5*s.momentum)*(s.momentum/s.density);
    const double cold=phys::A_!=0. ? unitiger_eos::cold_curve<phys>(s.density).e : 0.;
    if (phys::IPR_RC_!=0.) {
        const double share=s.density/(fields-phys::spc_i);
        for (int f=phys::spc_i; f<fields-1; ++f) values[f]=share;
        values.back()=s.density-(fields-phys::spc_i-1)*share;
        values[phys::tau_i]=unitiger_eos::cell_temperature<1,phys>([&](int f){return values[f];});
    } else values[phys::tau_i]=std::pow(std::max(0.,internal-cold),1./gamma);
    return values;
}

template<int N>
void fill_boundaries(hydro::state_type& u, bool periodic) {
    constexpr int b = cell_geometry<1,N>::H_BW;
    if (periodic) {
        for (auto& field : u) {
            std::copy_n(field.begin()+N, b, field.begin());
            std::copy_n(field.begin()+b, b, field.begin()+b+N);
        }
    } else {
        for (auto& field : u) {
            std::fill_n(field.begin(), b, field[b]);
            std::fill_n(field.begin()+b+N, b, field[b+N-1]);
        }
    }
}

using reference_function = std::function<state(double,double,double)>;

template<int N>
grid_result evolve(study experiment, const reference_function& exact_average,
        unitiger_riemann::solver selected, unitiger_reconstruction::scheme reconstruction,
        unitiger_time::integrator integrator) {
    using geo = cell_geometry<1, N>;
    using clock = std::chrono::steady_clock;
    constexpr int b = geo::H_BW;
    const bool periodic = experiment == study::contact_wave;
    const double length = periodic ? 1.0 : 5.0;
    const double left = -0.5*length;
    const double dx = length/N;
    static_assert(N % 2 == 0, "The diaphragm must coincide with an interface");
    hydro_computer<1, N, phys> computer;
    if (computer.get_nf() != fields) throw std::runtime_error("1D convergence studies require the Unitiger five-species state");
    if (phys::IPR_RC_==0.) {
        computer.use_disc_detect(phys::rho_i);
        for (int f=phys::spc_i; f<fields; ++f) computer.use_disc_detect(f);
    }

    hydro::state_type u(fields), initial;
    for (auto& field : u) field.reserve(geo::H_NX);
    hydro::x_type x(1);
    x.front().reserve(geo::H_NX);
    for (int i = 0; i < geo::H_NX; ++i) {
        const double lo = left + (i-b)*dx;
        x[0].push_back(lo+0.5*dx);
        const int cell = periodic ? (i-b+N)%N : std::clamp(i-b, 0, N-1);
        const double interior_lo = left + cell*dx;
        const auto value = initial_fields(exact_average(interior_lo, interior_lo+dx, 0.0));
        for (int f = 0; f < fields; ++f) u[f].push_back(value[f]);
    }

    std::array<std::array<std::array<double, geo::H_NX>, fields>, 1> flux;
#ifndef NDEBUG
    for (auto& field : flux[0]) field.fill(std::numeric_limits<double>::signaling_NaN());
#endif
    int steps = 0;
    double t = 0.0;
    unitiger_riemann::fallback_counts fallbacks;
    const double cfl = unitiger_time::full_step_cfl(integrator, unitiger_convergence::rk3_cfl);
    const int stages = unitiger_time::stages(integrator);
    const auto start = clock::now();
    while (t < final_time) {
        if (stages > 1) initial = u;
        double dt = 0.0;
        for (int stage = 0; stage < stages; ++stage) {
            const double speed = unitiger_reconstruction::stage_flux(
                reconstruction, selected, computer, u, flux, x, 0.0, &fallbacks).a;
            if (!(speed > 0.0 && std::isfinite(speed))) throw std::runtime_error("Invalid 1D hydro wave speed");
            if (stage == 0) {
                dt = std::min(cfl*dx/speed, final_time-t);
                if (!(t+dt > t)) throw std::runtime_error("1D hydro timestep failed to advance time");
            }
            computer.advance(initial, u, flux, x, dx, dt, unitiger_time::coefficients(integrator, stage), 0.0);
            if (phys::IPR_RC_!=0.)
                for (int cell=b; cell<b+N; ++cell) u[phys::tau_i][cell]=
                    unitiger_eos::cell_temperature<1,phys>([&](int f){return u[f][cell];});
            fill_boundaries<N>(u, periodic);
        }
        computer.post_process(u, x, dx);
        fill_boundaries<N>(u, periodic);
        t += dt;
        ++steps;
    }
    const double seconds = std::chrono::duration<double>(clock::now()-start).count();
    if (!(seconds > 0.0 && t == final_time)) throw std::runtime_error("Incomplete 1D hydro evolution");

    std::array<unitiger_convergence::norm_sums, 3> sums;
    double max_dp = 0.0, max_du = 0.0;
    for (int i = 0; i < N; ++i) {
        const double lo = left + i*dx;
        const state exact = exact_average(lo, lo+dx, t);
        sums[0].add(u[phys::rho_i][i+b]-exact.density, exact.density);
        sums[1].add(u[phys::sx_i][i+b]-exact.momentum, exact.momentum);
        sums[2].add(u[phys::egas_i][i+b]-exact.energy, exact.energy);
        if (experiment != study::sod) {
            const double m = u[phys::sx_i][i+b];
            const double velocity = m/u[phys::rho_i][i+b];
            const double energy=u[phys::egas_i][i+b], internal=energy-0.5*m*velocity;
            double pressure=(gamma-1.)*internal;
            if (phys::A_!=0. || phys::IPR_RC_!=0.) {
                double q=0.;
                if (phys::IPR_RC_!=0.) {
                    for (int f=phys::spc_i; f<fields; ++f) q+=u[f][i+b]/phys::mu_[f-phys::spc_i];
                    q*=phys::IPR_IC_;
                }
                pressure=unitiger_eos::recover<phys>(u[phys::rho_i][i+b],internal,energy,
                    u[phys::tau_i][i+b],q).p;
                if (!std::isfinite(pressure)) throw std::domain_error("Invalid evolved contact pressure");
            }
            max_du = std::max(max_du, std::abs(velocity-unitiger_contact::velocity));
            max_dp = std::max(max_dp, std::abs(pressure-unitiger_contact::pressure));
        }
    }
    return {N, steps, t, seconds, {sums[0].finish(dx), sums[1].finish(dx), sums[2].finish(dx)}, max_dp, max_du, fallbacks};
}

} // namespace

void run_study(study experiment, unitiger_riemann::solver selected, unitiger_reconstruction::scheme reconstruction,
        unitiger_time::integrator integrator, std::ostream& out,unitiger_mms::material eos) {
    using unitiger_mms::material;
    phys::set_fgamma(gamma);
    unitiger_mms::eos_parameters params;
    phys::set_degenerate_eos(eos==material::wd ? 0.25 : 0.,1.);
    phys::set_ideal_plus_rad_eos(params.gas_constant,eos==material::ipr ? params.radiation_constant : 0.,
        1.e-14,50,false,0.);
    double gas_per_mass=0.;
    if (eos==material::ipr) {
        phys::mu_.resize(params.inverse_mu.size());
        for (std::size_t s=0; s<params.inverse_mu.size(); ++s) {
            phys::mu_[s]=1./params.inverse_mu[s];
            gas_per_mass+=params.gas_constant*params.inverse_mu[s]/params.inverse_mu.size();
        }
    }
    std::optional<nonideal_sod_reference<phys>> sod;
    std::optional<nonideal_contact_reference<phys>> contact;
    if (eos!=material::ideal) {
        if (experiment==study::sod) sod.emplace(gas_per_mass);
        else contact.emplace(gas_per_mass);
    }
    reference_function exact_average;
    const bool periodic = experiment == study::contact_wave;
    switch (experiment) {
    case study::sod:
        if (sod) exact_average=[&](double a,double b,double t){return sod->average(a,b,t);};
        else exact_average=cell_average;
        out << "Planar Sod shock tube on [-2.5,2.5], diaphragm at x=0.\n"
            << "Left (rho,u,p)=(1,0,1), right (0.125,0,0.1).\n";
        break;
    case study::contact_discontinuity:
        if (contact) exact_average=[&](double a,double b,double t){return contact->jump(a,b,t);};
        else exact_average=unitiger_contact::discontinuity_average;
        out << "Moving contact discontinuity on [-2.5,2.5], initially at x=0.\n"
            << "Velocity 0.5, pressure 1. Left density 1, right density 0.5.\n";
        break;
    case study::contact_wave:
        if (contact) exact_average=[&](double a,double b,double t){return contact->wave(a,b,t);};
        else exact_average=unitiger_contact::wave_average;
        out << "Smooth periodic contact wave on [-0.5,0.5].\n"
            << "Velocity 0.5, pressure 1. Density is 1 + 0.1*sin(2*pi*(x-0.5*t)).\n";
        break;
    default:
        throw std::invalid_argument("Expected a one-dimensional convergence problem");
    }
    if (eos==material::wd) out << "Cold WD plus gamma=1.4 thermal gas, A=0.25 and B=1 in code units.\n";
    else if (eos==material::ipr) out << "IPR, gamma=1.4, five fixed equal mass fractions; R="
        << params.gas_constant << ", a=" << params.radiation_constant << " in code units.\n";
    else out << "Ideal gas gamma=1.4.\n";
    if (sod) out << "General-EOS shock Hugoniot and isentropic rarefaction; exact FV integrals from x U - t F at both edges.\n";
    if (contact && periodic) out << "EOS energy integrated by 10-point Gauss-Legendre quadrature over the analytic density wave.\n";
    if (contact) out << "Contact pressure diagnostic evaluates the EOS at the cell-averaged conserved state.\n";
    out << (periodic ? "Periodic" : "Transmissive") << " boundaries, "
        << unitiger_time::description(integrator) << ", final time " << final_time << ".\n"
        << (experiment == study::sod ? "Cell averages of the analytic Riemann solution supply the reference.\n"
                                    : "Exact conserved cell averages of the advected profile supply the reference.\n")
        << "Evolution measures single-thread wall time, excluding initialization and reference evaluation.\n";
    constexpr const char* labels[] = {"density", "momentum x", "total gas energy"};
    const auto grids = std::array{&evolve<16>, &evolve<32>, &evolve<64>, &evolve<128>, &evolve<256>, &evolve<512>};
    error_row previous;
    for (const auto grid : grids) {
        // Reconstruction scratch is thread-local and specialized by grid size.
        // Finish one worker before allocating the next grid's workspace.
        const auto row = std::async(std::launch::async, grid, experiment, std::cref(exact_average), selected, reconstruction, integrator).get();
        out << "\nGrid " << row.cells << " cells, " << row.steps << " steps, final time "
            << std::defaultfloat << std::setprecision(17) << row.time << "\n"
            << "Evolution " << std::fixed << std::setprecision(6) << row.seconds << " s, "
            << std::setprecision(0) << row.cells*row.steps/row.seconds << " cell-steps/s\n";
        if (selected != unitiger_riemann::solver::legacy) {
            out << "Fallbacks at face quadrature points: HLL " << row.fallbacks.hll
                << ", exact " << row.fallbacks.exact << "\n";
        }
        if (experiment != study::sod) {
            out << std::scientific << std::setprecision(5)
                << "Contact equilibrium: max |p-1| " << row.max_pressure_error
                << ", max |u-0.5| " << row.max_velocity_error << '\n';
        }
        unitiger_convergence::write_error_table(out, labels, row.errors.data(),
            grid == grids.front() ? nullptr : previous.data(), row.errors.size());
        out.flush();
        previous = row.errors;
    }
}

} // namespace unitiger_sod
