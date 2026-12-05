// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/riemann_hllc_cuda.hpp"

#include <algorithm>
#include <cmath>

namespace octotiger::ppm4 {

// Each primitive vector has nf+1 entries. The ordinary fields are rho, p,
// and the remaining conserved quantities per unit mass. The final component
// carries the specific material-energy difference hidden by dual-energy
// recovery or an IPR floor. This makes a uniform donor invertible even when
// pressure and conserved energy are thermodynamically independent.
template<class Physics, class In, class Out>
UNITIGER_HD inline bool to_primitive(const In& u, Out&& w, int nf) {
    const double rho = u[Physics::rho_i];
    if (!(rho > 0.0 && std::isfinite(rho)) || !(u[Physics::tau_i] >= 0.0)) return false;
    const double inv_rho = 1.0/rho;
    w[Physics::rho_i] = rho;
    for (int f = Physics::tau_i; f < nf; ++f) {
        w[f] = u[f]*inv_rho;
        if (!std::isfinite(w[f]) || (f >= Physics::spc_i && w[f] < 0.0)) return false;
    }
    double kinetic = 0.0;
    for (int d = 0; d < 3; ++d)
        kinetic += (0.5*u[Physics::sx_i+d])*w[Physics::sx_i+d];
    const double energy = u[Physics::egas_i];
    const double internal = energy-kinetic;
    if (!std::isfinite(internal)) return false;
    const double gm1 = Physics::fgamma_-1.0;
    w[nf] = 0.0;
    if (Physics::IPR_RC_ != 0.0) {
        const double gas = unitiger_eos::gas_coefficient<Physics>(u, nf);
        if (!(gas > 0.0)) return false;
        const auto state = unitiger_eos::recover<Physics>(rho, internal, energy, u[Physics::tau_i], gas);
        w[Physics::egas_i] = state.p;
        if (internal < Physics::IPR_eint_floor)
            w[nf] = (internal-Physics::IPR_eint_floor)*inv_rho;
    } else {
        const auto cold = Physics::A_ != 0.0 ? unitiger_eos::cold_curve<Physics>(rho)
            : unitiger_eos::cold_state<double>{0.0, 0.0, 0.0, 0.0};
        double thermal = internal-cold.e;
        if (thermal <= Physics::de_switch_1*energy) {
            const double recovered = std::pow(u[Physics::tau_i], Physics::fgamma_);
            w[nf] = (thermal-recovered)*inv_rho;
            thermal = recovered;
        }
        w[Physics::egas_i] = cold.p+gm1*thermal;
    }
    return w[Physics::egas_i] > 0.0 && std::isfinite(w[Physics::egas_i]) && std::isfinite(w[nf]);
}

template<class Physics, class In, class Out>
UNITIGER_HD inline bool to_conserved(const In& w, Out&& u, int nf, int dim=0) {
    const double rho = w[Physics::rho_i], pressure = w[Physics::egas_i];
    if (!(rho > 0.0 && pressure > 0.0 && std::isfinite(rho) && std::isfinite(pressure))
            || !(w[Physics::tau_i] >= 0.0)) return false;
    u[Physics::rho_i] = rho;
    double mass = 0.0;
    for (int f = Physics::tau_i; f < nf; ++f) {
        u[f] = rho*w[f];
        if (!std::isfinite(u[f])) return false;
        if (f >= Physics::spc_i) {
            if (u[f] < 0.0) return false;
            mass += u[f];
        }
    }
    // Limiting each mass fraction separately can disturb their unit sum.
    if (mass > 0.0 && mass != rho) {
        const double scale = rho/mass;
        for (int f = Physics::spc_i; f < nf; ++f) u[f] *= scale;
    }
    const bool ideal = Physics::A_ == 0.0 && Physics::IPR_RC_ == 0.0;
    const double inv_rho = 1.0/rho;
    // Match the receiving Riemann solver's summation order at the dual switch.
    const auto kinetic_component = [&](int d) {
        const double m = u[Physics::sx_i+d];
        return (0.5*m)*(ideal ? m*inv_rho : m/rho);
    };
    double transverse = 0.0;
    for (int d = 0; d < 3; ++d)
        if (d != dim) transverse += kinetic_component(d);
    const double kinetic = kinetic_component(dim)+transverse;
    const double gm1 = Physics::fgamma_-1.0;
    double internal, gas = 0.0;
    if (ideal) {
        internal = pressure/gm1;
    } else {
        gas = unitiger_eos::gas_coefficient<Physics>(u, nf);
        if (Physics::IPR_RC_ != 0.0 && !(gas > 0.0)) return false;
        double sound2;
        if (!unitiger_eos::from_pressure<Physics>(rho, pressure, gas, internal, sound2)
                || !(sound2 > 0.0)) return false;
    }
    const double energy = kinetic+(internal+rho*w[nf]);
    u[Physics::egas_i] = energy;
    if (!std::isfinite(energy)) return false;
    // Applying a reconstructed energy residual can switch the Riemann
    // solver onto tau. Check the resulting state before accepting the trace.
    const double material = energy-kinetic;
    if (ideal) {
        const double heat = material <= Physics::de_switch_1*energy
            ? std::pow(u[Physics::tau_i], Physics::fgamma_) : material;
        const double sound2 = Physics::fgamma_*((gm1*heat)*inv_rho);
        return sound2 > 0.0 && std::isfinite(sound2);
    }
    const auto actual = unitiger_eos::recover<Physics>(rho, material, energy, u[Physics::tau_i], gas);
    return actual.p > 0.0 && actual.sound2 > 0.0 && std::isfinite(actual.sound2);
}

// Felker & Stone's compact uniform Cartesian variant of Colella et al.
// (2011), section 4.3. Cell curvature checks are needed only at extrema.
UNITIGER_HD inline double face(double a, double b, double c, double d) {
    const double mid = 0.5*(b+c);
    const double high = mid+((b-a)-(d-c))/12.0;
    if ((high-b)*(c-high) >= 0.) return high;
    const double curvature = 6.0*(mid-high);
    const double bl = (a-b)+(c-b), cr = (b-c)+(d-c);
    if (curvature*bl <= 0. || curvature*cr <= 0.) return mid;
    const double bound = 1.25*std::fmin(std::abs(bl),std::abs(cr));
    return mid-std::copysign(std::fmin(std::abs(curvature),bound)/6.0,curvature);
}

UNITIGER_HD inline void limit(double a, double b, double c, double d, double e,
        double& left, double& right) {
    const double lm = c-left, rp = right-c;
    const double dc_l = c-b, dc_r = d-c;
    const double dl_mag = std::abs(dc_l), dr_mag = std::abs(dc_r);
    const bool extremum = lm*rp <= 0. || dc_l*dc_r <= 0.
        || std::fmin(dl_mag,dr_mag) <= 1.e-6*std::fmax(dl_mag,dr_mag);
    if (!extremum) {
        if (std::abs(lm) >= 2.0*std::abs(rp)) left = c-2.0*rp;
        if (std::abs(rp) >= 2.0*std::abs(lm)) right = c+2.0*lm;
        return;
    }
    const double curvature = 6.0*((left-c)+(right-c));
    const double cl = (a-b)+(c-b), cc = dc_r-dc_l, cr = (c-d)+(e-d);
    const double magnitude = std::fmax(std::fmax(std::abs(a),std::abs(b)),
        std::fmax(std::abs(c),std::fmax(std::abs(d),std::abs(e))));
    double scale = 0.;
    if (curvature*cl>0. && curvature*cc>0. && curvature*cr>0.
            && std::abs(curvature)>1.e-12*magnitude) {
        const double bound = 1.25*std::fmin(std::abs(cl),std::fmin(std::abs(cc),std::abs(cr)));
        if (bound >= (1.-1.e-12)*std::abs(curvature)) return;
        scale = bound/std::abs(curvature);
    }
    left = c-scale*lm;
    right = c+scale*rp;
}

UNITIGER_HD inline void faces(double a, double b, double c, double d, double e,
        double& left, double& right) {
    left = face(a,b,c,d);
    right = face(b,c,d,e);
    limit(a,b,c,d,e,left,right);
}

template<class Physics, class State, class Point, class Out>
UNITIGER_HD inline bool point_flux(const State& left, const State& right, int nf, int dim,
        const Point& xyz, double face_speed, Out&& flux, double& speed) {
    return unitiger_riemann::cuda::point_flux<Physics>(left,right,nf,dim,xyz,face_speed,false,
        unitiger_riemann::energy_flux::gas_only,flux,speed);
}

} // namespace octotiger::ppm4
