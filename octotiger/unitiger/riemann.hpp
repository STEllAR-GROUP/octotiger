// Adapted from Dominic C. Marcello's MathLib HLLC and HLL solvers:
// https://github.com/dmarce1/mathlib/tree/4bbad342cd6c5d8a223c4f17c4b950663de1f50b/include/mathlib/riemann
#pragma once

#include "octotiger/unitiger/eos_thermo.hpp"
#include "octotiger/unitiger/riemann_exact.hpp"
#include "octotiger/unitiger/riemann_exact_eos.hpp"
#include "octotiger/unitiger/riemann_solver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace unitiger_riemann {

enum class method { hllc, hll, exact };

namespace detail {

struct side {
    const std::vector<double>& u;
    double rho;
    double velocity; // normal velocity relative to the face
    double pressure;
    double sound;
    double transverse_kinetic; // energy density in the transverse momenta
};

template<typename Real, int D, class Phys>
bool ideal_primitive(const std::vector<double>& u, int dim, double face_speed, side& a) {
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

template<int D, class Phys>
side primitive(const std::vector<double>& u, int dim, double face_speed) {
    const double rho = u[Phys::rho_i];
    if (!(rho > 0.0 && std::isfinite(rho))) {
        throw std::domain_error("Unitiger Riemann solver requires positive finite density");
    }
    side a{u, rho};
    if (Phys::A_ == 0.0 && Phys::IPR_RC_ == 0.0) {
        // Use Unitiger's dual-energy switch and avoid squaring a momentum
        // before dividing by density. Retry wider only after an invalid result.
        if (ideal_primitive<double,D,Phys>(u, dim, face_speed, a)
            || ideal_primitive<long double,D,Phys>(u, dim, face_speed, a)) return a;
    } else {
        const double normal = u[Phys::sx_i+dim]/rho;
        a.velocity = normal-face_speed;
        a.transverse_kinetic = 0.0;
        for (int d = 0; d < D; ++d) {
            if (d == dim) continue;
            const double m = u[Phys::sx_i+d];
            a.transverse_kinetic += (0.5*m)*(m/rho);
        }
        const double internal = u[Phys::egas_i] - ((0.5*u[Phys::sx_i+dim])*normal + a.transverse_kinetic);
        const auto q = unitiger_eos::gas_coefficient<Phys>(u, u.size());
        const auto thermo = unitiger_eos::recover<Phys>(rho, internal, u[Phys::egas_i], u[Phys::tau_i], q);
        a.pressure = thermo.p;
        a.sound = std::sqrt(thermo.sound2);
        if (a.pressure > 0.0 && std::isfinite(a.pressure) && a.sound > 0.0 && std::isfinite(a.sound)
            && std::isfinite(a.velocity) && std::isfinite(a.transverse_kinetic)) return a;
    }
    throw std::domain_error("Unitiger Riemann solver requires physical face states");
}

template<int D>
struct euler_flux {
    double mass, energy;
    std::array<double, D> momentum;
};

struct star_state {
    double density, energy, pressure;
};

template<class Phys>
bool star(const side& a, double face_speed, double wave,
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

template<int D, class Phys>
void physical_flux(const side& a, int dim, double face_speed, euler_flux<D>& f) {
    f.mass = a.velocity * a.rho;
    for (int d = 0; d < D; ++d) f.momentum[d] = a.velocity * a.u[Phys::sx_i+d];
    f.momentum[dim] += a.pressure;
    f.energy = a.velocity * a.u[Phys::egas_i] + (a.velocity + face_speed)*a.pressure;
}

template<int D, class Phys>
bool hllc(const side& l, const side& r, int dim, double face_speed,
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

template<int D, class Phys>
bool hll(const side& l, const side& r, int dim, double face_speed,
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

template<int D, class Phys>
void exact(const side& l, const side& r, int dim, double face_speed, euler_flux<D>& f) {
    exact_sample s;
    long double internal;
    if (Phys::A_ == 0.0 && Phys::IPR_RC_ == 0.0) {
        s = sample_exact(l.rho, l.velocity, l.pressure, r.rho, r.velocity, r.pressure, Phys::fgamma_);
        internal = s.pressure/(Phys::fgamma_-1.0L);
    } else {
        const auto state = sample_exact_nonideal<Phys>(l.rho,l.velocity,l.pressure,l.u,
                                                       r.rho,r.velocity,r.pressure,r.u);
        s = {state.rho, state.velocity, state.pressure, state.left};
        internal = state.internal;
    }
    const auto& a = s.left ? l : r;
    const long double normal = s.velocity + face_speed;
    const long double mass = s.rho*s.velocity;
    long double speed_squared = 0.0L;
    for (int d = 0; d < D; ++d) {
        const long double v = d == dim ? normal : static_cast<long double>(a.u[Phys::sx_i+d])/a.rho;
        speed_squared += v*v;
        f.momentum[d] = static_cast<double>(mass*v + (d == dim ? s.pressure : 0.0L));
    }
    f.mass = static_cast<double>(mass);
    f.energy = static_cast<double>(s.velocity * (internal + 0.5L*s.rho*speed_squared)
                                   + normal*s.pressure);
}

// Keep the usual HLLC/HLL path in double. The final exact fallback also
// widens concentration and torque products before rounding to stored fluxes.
template<typename Real, int D, class Phys, class Output>
bool store(const side& l, const side& r, const std::array<double,D>& x,
           const euler_flux<D>& f, Output& flux, energy_flux energy) {
    const auto& donor = f.mass >= 0.0 ? l : r;
    const Real inv_l = Real(1)/l.rho, inv_r = Real(1)/r.rho;
    const Real species_transport = static_cast<Real>(f.mass) / donor.rho;
    double species_mass = 0.0;
    for (std::size_t s = Phys::spc_i; s < flux.size(); ++s) {
        flux[s] = species_transport * donor.u[s];
        species_mass += flux[s];
    }
    const double mass = energy == energy_flux::gas_only && flux.size() > Phys::spc_i ? species_mass : f.mass;
    const Real transport = mass == f.mass ? species_transport : static_cast<Real>(mass)/donor.rho;
    flux[Phys::rho_i] = mass;
    flux[Phys::tau_i] = transport * donor.u[Phys::tau_i];
    flux[Phys::pot_i] = mass * face_potential(Real(l.u[Phys::pot_i]), inv_l, Real(r.u[Phys::pot_i]), inv_r);
    flux[Phys::egas_i] = energy == energy_flux::gas_only ? f.energy : f.energy + flux[Phys::pot_i];
    std::array<Real,D> stress;
    for (int d = 0; d < D; ++d) {
        flux[Phys::sx_i+d] = f.momentum[d];
        stress[d] = f.momentum[d] - transport * donor.u[Phys::sx_i+d];
    }
    // L contains intrinsic angular momentum and x cross momentum. Advect
    // its intrinsic part with mass and use the numerical momentum flux for
    // the orbital part, including the pressure torque at the face position.
    if constexpr (D == 2) {
        flux[Phys::lx_i] = transport*donor.u[Phys::lx_i] + x[0]*stress[1] - x[1]*stress[0];
    } else if constexpr (D == 3) {
        for (int d = 0; d < D; ++d) {
            const int j = (d+1)%3, k = (d+2)%3;
            flux[Phys::lx_i+d] = transport*donor.u[Phys::lx_i+d] + x[j]*stress[k] - x[k]*stress[j];
        }
    }
    for (std::size_t field = 0; field < flux.size(); ++field) {
        if (!std::isfinite(flux[field])) return false;
    }
    return true;
}

} // namespace detail

template<int D, class Phys, class Output, method preferred = method::hllc>
method face_flux(const std::vector<double>& ul, const std::vector<double>& ur, int dim,
                 const std::array<double,D>& x, double face_speed, Output& flux,
                 double& sl, double& sr, energy_flux energy = energy_flux::gas_plus_potential) {
    static_assert(D >= 1 && D <= 3);
    static_assert(preferred == method::hllc || preferred == method::hll);
    if (dim < 0 || dim >= D) throw std::out_of_range("Unitiger Riemann axis is out of range");
    const auto l = detail::primitive<D,Phys>(ul, dim, face_speed);
    const auto r = detail::primitive<D,Phys>(ur, dim, face_speed);
    sl = std::min(l.velocity-l.sound, r.velocity-r.sound);
    sr = std::max(l.velocity+l.sound, r.velocity+r.sound);
    if (!(std::isfinite(sl) && std::isfinite(sr))) {
        throw std::runtime_error("Full Davis wave speeds are not representable");
    }
    detail::euler_flux<D> f;
    if (sl < sr) {
        if (sl >= 0.0 || sr <= 0.0) {
            detail::physical_flux<D,Phys>(sl >= 0.0 ? l : r, dim, face_speed, f);
            if (detail::store<double,D,Phys>(l, r, x, f, flux, energy)) return preferred;
        } else {
            if constexpr (preferred == method::hllc) {
                if (detail::hllc<D,Phys>(l, r, dim, face_speed, sl, sr, f)
                    && detail::store<double,D,Phys>(l, r, x, f, flux, energy)) return method::hllc;
            }
            if (detail::hll<D,Phys>(l, r, dim, face_speed, sl, sr, f)
                && detail::store<double,D,Phys>(l, r, x, f, flux, energy)) return method::hll;
        }
    }
    detail::exact<D,Phys>(l, r, dim, face_speed, f);
    if (!detail::store<long double,D,Phys>(l, r, x, f, flux, energy)) {
        throw std::runtime_error("Exact Unitiger Riemann flux is not representable");
    }
    return method::exact;
}

} // namespace unitiger_riemann
