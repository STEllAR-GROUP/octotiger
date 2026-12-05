// Adapted from Dominic C. Marcello's MathLib HLLC and HLL solvers:
// https://github.com/dmarce1/mathlib/tree/4bbad342cd6c5d8a223c4f17c4b950663de1f50b/include/mathlib/riemann
#pragma once

#include "octotiger/unitiger/eos_thermo.hpp"
#include "octotiger/unitiger/riemann_solver.hpp"

#include <cmath>
#include <limits>

namespace unitiger_riemann {
namespace detail {

template<class State>
struct side_state {
    const State& u;
    double rho;
    double velocity; // normal velocity relative to the face
    double pressure;
    double sound;
    double transverse_kinetic; // energy density in the transverse momenta

    UNITIGER_HD explicit side_state(const State& state, double density) : u(state), rho(density) {
#ifndef NDEBUG
        velocity = pressure = sound = transverse_kinetic = std::numeric_limits<double>::signaling_NaN();
#endif
    }
};

template<typename Real, int D, class Phys, class State>
UNITIGER_HD bool ideal_primitive(const State& u, int dim, double face_speed, side_state<State>& a) {
    const Real inv_rho = Real(1) / static_cast<Real>(a.rho);
    if (!std::isfinite(inv_rho)) return false;
    const Real normal = static_cast<Real>(u[Phys::sx_i+dim])*inv_rho;
    Real transverse = 0;
    for (int d = 0; d < D; ++d) {
        if (d == dim) continue;
        const Real m = u[Phys::sx_i+d];
        transverse += (Real(0.5)*m)*(m*inv_rho);
    }
    const Real kinetic = (Real(0.5)*u[Phys::sx_i+dim])*normal + transverse;
    if (!std::isfinite(kinetic)) return false;
    Real internal = static_cast<Real>(u[Phys::egas_i]) - kinetic;
    if (internal <= Phys::de_switch_1 * static_cast<Real>(u[Phys::egas_i])) {
        internal = std::pow(static_cast<Real>(u[Phys::tau_i]), static_cast<Real>(Phys::fgamma_));
    }
    const Real pressure = (Phys::fgamma_-Real(1))*internal;
    a.pressure = static_cast<double>(pressure);
    a.sound = static_cast<double>(std::sqrt(Phys::fgamma_*(pressure*inv_rho)));
    a.velocity = static_cast<double>(normal-face_speed);
    a.transverse_kinetic = static_cast<double>(transverse);
    return a.pressure > 0.0 && std::isfinite(a.pressure) && a.sound > 0.0 && std::isfinite(a.sound)
        && std::isfinite(a.velocity) && std::isfinite(a.transverse_kinetic);
}

template<int D, class Phys, class State>
UNITIGER_HD bool nonideal_primitive(const State& u, int nf, int dim, double face_speed, side_state<State>& a) {
    const double rho = a.rho;
    const double normal = u[Phys::sx_i+dim]/rho;
    a.velocity = normal-face_speed;
    a.transverse_kinetic = 0.0;
    for (int d = 0; d < D; ++d) {
        if (d == dim) continue;
        const double m = u[Phys::sx_i+d];
        a.transverse_kinetic += (0.5*m)*(m/rho);
    }
    const double internal = u[Phys::egas_i] - ((0.5*u[Phys::sx_i+dim])*normal + a.transverse_kinetic);
    const auto q = unitiger_eos::gas_coefficient<Phys>(u, nf);
    const auto thermo = unitiger_eos::recover<Phys>(rho, internal, u[Phys::egas_i], u[Phys::tau_i], q);
    a.pressure = thermo.p;
    a.sound = std::sqrt(thermo.sound2);
    return a.pressure > 0.0 && std::isfinite(a.pressure) && a.sound > 0.0 && std::isfinite(a.sound)
        && std::isfinite(a.velocity) && std::isfinite(a.transverse_kinetic);
}

template<int D>
struct euler_flux {
    double mass, energy;
    double momentum[D];
#ifndef NDEBUG
    UNITIGER_HD euler_flux() {
        mass=energy=std::numeric_limits<double>::signaling_NaN();
        for (double& value : momentum) value=mass;
    }
#endif
};

struct star_state {
#ifdef NDEBUG
    double density, energy, pressure;
#else
    static constexpr double poison=std::numeric_limits<double>::signaling_NaN();
    double density=poison, energy=poison, pressure=poison;
#endif
};

template<class Phys, class State>
UNITIGER_HD bool star(const side_state<State>& a, double face_speed, double wave,
          double contact, double q, star_state& result) {
    const double delta = contact - a.velocity;
    const double p = a.pressure + q * delta;
    if (!(p > 0.0 && std::isfinite(p))) return false;
    const double rho = q / (wave - contact);
    const double normal = contact + face_speed;
    // Rankine-Hugoniot energy in the lab frame; only the wave speeds and
    // advecting velocity are measured relative to the moving face.
    const double energy = ((wave-a.velocity) * a.u[Phys::egas_i]
        - a.pressure * (a.velocity+face_speed) + p*normal) / (wave-contact);
    const double internal_energy = energy - (0.5*rho*normal)*normal - (rho/a.rho)*a.transverse_kinetic;
    if (!(rho > 0.0 && std::isfinite(rho) && unitiger_eos::admissible_internal<Phys>(rho, internal_energy, energy))) return false;
    result = {rho, energy, p};
    return true;
}

template<int D, class Phys, class State>
UNITIGER_HD void physical_flux(const side_state<State>& a, int dim, double face_speed, euler_flux<D>& f) {
    f.mass = a.velocity * a.rho;
    for (int d = 0; d < D; ++d) f.momentum[d] = a.velocity * a.u[Phys::sx_i+d];
    f.momentum[dim] += a.pressure;
    f.energy = a.velocity * a.u[Phys::egas_i] + (a.velocity + face_speed)*a.pressure;
}

template<int D, class Phys, class State>
UNITIGER_HD bool hllc(const side_state<State>& l, const side_state<State>& r, int dim, double face_speed,
          double sl, double sr, euler_flux<D>& f) {
    const double ql = l.rho * (sl-l.velocity);
    const double qr = r.rho * (sr-r.velocity);
    const double denominator = ql - qr;
    if (!(std::isfinite(denominator) && denominator != 0.0)) return false;
    const double contact = (r.pressure-l.pressure + ql*l.velocity - qr*r.velocity) / denominator;
    if (!(sl < contact && contact < sr)) return false;

    star_state left_star, right_star;
    if (!star<Phys>(l, face_speed, sl, contact, ql, left_star) ||
        !star<Phys>(r, face_speed, sr, contact, qr, right_star)) return false;
    const auto& s = contact >= 0.0 ? left_star : right_star;
    const auto& a = contact >= 0.0 ? l : r;
    f.mass = s.density * contact;
    const double transport = f.mass / a.rho;
    for (int d = 0; d < D; ++d) f.momentum[d] = transport * a.u[Phys::sx_i+d];
    const double normal = contact + face_speed;
    f.momentum[dim] = f.mass * normal + s.pressure;
    f.energy = contact * s.energy + normal * s.pressure;
    return true;
}

template<int D, class Phys, class State>
UNITIGER_HD bool hll(const side_state<State>& l, const side_state<State>& r, int dim, double face_speed,
         double sl, double sr, euler_flux<D>& f) {
    if (!(sl < 0.0 && sr > 0.0 && std::isfinite(sr-sl))) return false;
    // The HLL intermediate state must have positive density and internal
    // energy. The same weights also give the two-wave numerical flux.
    const double inv_width = 1.0 / (sr-sl);
    const double wl = (l.velocity-sl)*inv_width;
    const double wr = (sr-r.velocity)*inv_width;
    const double rho = wl*l.rho + wr*r.rho;
    if (!(rho > 0.0 && std::isfinite(rho))) return false;

    const double pl = l.pressure * (l.velocity+face_speed);
    const double pr = r.pressure * (r.velocity+face_speed);
    const double intermediate_energy = wl*l.u[Phys::egas_i] + wr*r.u[Phys::egas_i] + (pl-pr)*inv_width;
    const double fl = sr*wl, fr = sl*wr;
    f.mass = fl*l.rho + fr*r.rho;
    f.energy = fl*l.u[Phys::egas_i] + fr*r.u[Phys::egas_i] + (sr*inv_width)*pl - (sl*inv_width)*pr;
    double kinetic = 0.0;
    for (int d = 0; d < D; ++d) {
        const auto ml = l.u[Phys::sx_i+d], mr = r.u[Phys::sx_i+d];
        double m = wl*ml + wr*mr;
        if (d == dim) m += (l.pressure-r.pressure)*inv_width;
        kinetic += (0.5*m)*(m/rho);
        f.momentum[d] = fl*ml + fr*mr;
    }
    f.momentum[dim] += (sr*inv_width)*l.pressure - (sl*inv_width)*r.pressure;
    return unitiger_eos::admissible_internal<Phys>(rho, intermediate_energy-kinetic, intermediate_energy);
}

// Keep the usual HLLC/HLL path in double. The final exact fallback also
// widens concentration and torque products before rounding to stored fluxes.
template<typename Real, int D, class Phys, class State, class Point, class Output>
UNITIGER_HD bool store(const side_state<State>& l, const side_state<State>& r, const Point& x,
           const euler_flux<D>& f, Output& flux, int nf, energy_flux energy) {
    const auto& donor = f.mass >= 0.0 ? l : r;
    const Real inv_l = Real(1)/l.rho, inv_r = Real(1)/r.rho;
    const Real species_transport = static_cast<Real>(f.mass) / donor.rho;
    bool finite = true;
    const auto write = [&](int field, double value) {
        finite &= std::isfinite(value);
        flux[field] = value;
    };
    double species_mass = 0.0;
    for (int s = Phys::spc_i; s < nf; ++s) {
        const double value = species_transport * donor.u[s];
        write(s, value);
        species_mass += value;
    }
    const double mass = energy == energy_flux::gas_only && nf > Phys::spc_i ? species_mass : f.mass;
    const Real transport = mass == f.mass ? species_transport : static_cast<Real>(mass)/donor.rho;
    write(Phys::rho_i, mass);
    write(Phys::tau_i, transport * donor.u[Phys::tau_i]);
    const double potential = mass * face_potential(Real(l.u[Phys::pot_i]), inv_l, Real(r.u[Phys::pot_i]), inv_r);
    write(Phys::pot_i, potential);
    write(Phys::egas_i, energy == energy_flux::gas_only ? f.energy : f.energy+potential);
    Real stress[D];
#ifndef NDEBUG
    for (Real& value : stress) value=std::numeric_limits<Real>::signaling_NaN();
#endif
    for (int d = 0; d < D; ++d) {
        write(Phys::sx_i+d, f.momentum[d]);
        stress[d] = f.momentum[d] - transport * donor.u[Phys::sx_i+d];
    }
    // L contains intrinsic angular momentum and x cross momentum. Advect
    // its intrinsic part with mass and use the numerical momentum flux for
    // the orbital part, including the pressure torque at the face position.
    if constexpr (D == 2) {
        write(Phys::lx_i, transport*donor.u[Phys::lx_i] + x[0]*stress[1] - x[1]*stress[0]);
    } else if constexpr (D == 3) {
        for (int d = 0; d < D; ++d) {
            const int j = (d+1)%3, k = (d+2)%3;
            write(Phys::lx_i+d, transport*donor.u[Phys::lx_i+d] + x[j]*stress[k] - x[k]*stress[j]);
        }
    }
    return finite;
}

// The host handles method::exact, including replay after a failed quadrature write.
template<int D, class Phys, bool replay_failed_store = false, class State, class Point, class Output>
UNITIGER_HD method checked_flux(const side_state<State>& l, const side_state<State>& r,
        int nf, int dim, const Point& x, double face_speed, double sl, double sr,
        method preferred, Output& flux, energy_flux energy) {
    euler_flux<D> f;
    if (sl < sr) {
        if (sl >= 0.0 || sr <= 0.0) {
            physical_flux<D,Phys>(sl >= 0.0 ? l : r, dim, face_speed, f);
            if (store<double,D,Phys>(l, r, x, f, flux, nf, energy)) return preferred;
        } else {
            if (preferred == method::hllc && hllc<D,Phys>(l, r, dim, face_speed, sl, sr, f)) {
                if (store<double,D,Phys>(l, r, x, f, flux, nf, energy)) return method::hllc;
                // A quadrature accumulator may already contain partial writes.
                // Its host replay can safely retry HLL in a fresh flux vector.
                if constexpr (replay_failed_store) return method::exact;
            }
            if (hll<D,Phys>(l, r, dim, face_speed, sl, sr, f)
                    && store<double,D,Phys>(l, r, x, f, flux, nf, energy)) return method::hll;
        }
    }
    return method::exact;
}

} // namespace detail

namespace cuda {

// A thread owns one pair of traces and writes through its caller's field view.
// A failed double-precision solve requests replay with the host's widened
// primitive conversion and exact solver. Outputs are valid only on success.
template<class Phys, bool replay_failed_store = false, class State, class Point, class Output>
UNITIGER_HD bool point_flux(const State& left, const State& right, int nf, int dim,
        const Point& x, double face_speed, bool prefer_hll, energy_flux energy, Output& flux, double& speed) {
    detail::side_state<State> l(left, left[Phys::rho_i]), r(right, right[Phys::rho_i]);
    if (!(l.rho > 0.0 && std::isfinite(l.rho) && r.rho > 0.0 && std::isfinite(r.rho))) return false;
    if (Phys::A_ == 0.0 && Phys::IPR_RC_ == 0.0) {
        if (!detail::ideal_primitive<double,3,Phys>(left, dim, face_speed, l)
                || !detail::ideal_primitive<double,3,Phys>(right, dim, face_speed, r)) return false;
    } else {
        if (!detail::nonideal_primitive<3,Phys>(left, nf, dim, face_speed, l)
                || !detail::nonideal_primitive<3,Phys>(right, nf, dim, face_speed, r)) return false;
    }
    const double sl = std::fmin(l.velocity-l.sound, r.velocity-r.sound);
    const double sr = std::fmax(l.velocity+l.sound, r.velocity+r.sound);
    if (!(std::isfinite(sl) && std::isfinite(sr))) return false;
    speed = std::fmax(-sl, sr);
    return detail::checked_flux<3,Phys,replay_failed_store>(l, r, nf, dim, x, face_speed, sl, sr,
        prefer_hll ? method::hll : method::hllc, flux, energy) != method::exact;
}

} // namespace cuda
} // namespace unitiger_riemann
