// Distributed under the Boost Software License, Version 1.0.
#pragma once

// Four independent parallel faces share each SIMD solve. Exceptional lanes
// use the same checked scalar HLLC/HLL path as the native accelerator.
#include "octotiger/unitiger/ppm4_numerics.hpp"
#include "octotiger/unitiger/eos_thermo_simd.hpp"
#include <array>

namespace octotiger::ppm4::simd {
using unitiger_math::isfinite;
using unitiger_math::max;
using unitiger_math::min;
using unitiger_math::sqrt;
using pack4 = std::experimental::fixed_size_simd<double,4>;
inline pack4 load(const double* p) {return pack4(p,std::experimental::element_aligned);}
inline pack4 load_field(const double* p,int f) {return load(p+4*f);}
template<class Pack>
struct side {
    Pack rho, inv_rho, energy, velocity, pressure, sound, transverse;
    typename unitiger_eos::lanes<Pack>::mask valid;
};

template<bool ideal, class Phys>
side<pack4> primitive(const double* u, int nf, int dim, const pack4& face_speed) {
    using pack = pack4;
    using mask = typename unitiger_eos::lanes<pack>::mask;
    const pack rho = load_field(u,Phys::rho_i);
    const pack inv = 1.0 / rho;
    const pack m = load_field(u,Phys::sx_i+dim);
    const pack normal = m*inv;
    pack transverse(0.0);
    for (int d = 0; d < 3; ++d) {
        if (d == dim) continue;
        const pack mt = load_field(u,Phys::sx_i+d);
        transverse += (0.5*mt)*(mt*inv);
    }
    const pack kinetic = (0.5*m)*normal + transverse;
    const pack energy = load_field(u,Phys::egas_i);
    pack internal = energy - kinetic;
    pack pressure, sound;
    if constexpr (ideal) {
        const mask entropy = internal <= Phys::de_switch_1*energy;
        if (std::experimental::any_of(entropy)) {
            for (std::size_t q = 0; q < 4; ++q) {
                if (!entropy[q]) continue;
                internal[q] = std::pow(u[4*Phys::tau_i+q], Phys::fgamma_);
            }
        }
        pressure = (Phys::fgamma_-1.0)*internal;
        sound = sqrt(Phys::fgamma_*(pressure*inv));
    } else {
        pack q(0.0);
        if (Phys::IPR_RC_ != 0.0) {
            for (int f = Phys::spc_i; f < nf; ++f)
                q += load_field(u,f) / Phys::mu_[f-Phys::spc_i];
            q *= Phys::IPR_IC_;
        }
        const auto thermo = unitiger_eos::recover<Phys>(rho, internal, energy,
            load_field(u,Phys::tau_i), q);
        pressure = thermo.p;
        sound = sqrt(thermo.sound2);
    }
    const pack velocity = normal - face_speed;
    return {rho, inv, energy, velocity, pressure, sound, transverse,
        (rho > 0.0) & isfinite(rho) & isfinite(inv) & isfinite(kinetic)
        & (pressure > 0.0) & isfinite(pressure) & (sound > 0.0)
        & isfinite(sound) & isfinite(velocity)};
}

template<class Pack>
struct star_state {
    Pack rho, energy, pressure;
    typename unitiger_eos::lanes<Pack>::mask valid;
};

template<bool ideal, class Phys, class Pack>
inline star_state<Pack> star(const side<Pack>& a, const Pack& face_speed, const Pack& wave,
        const Pack& contact, const Pack& q, const typename unitiger_eos::lanes<Pack>::mask& upwind) {
    const Pack p = a.pressure + q*(contact-a.velocity);
    // A zero bounding wave samples the upstream state directly. Mask its
    // unused denominator even when that lane sits exactly on the contact.
    const Pack denominator = unitiger_eos::lanes<Pack>::choose(upwind, Pack(1.0), wave-contact);
    const Pack rho = q/denominator;
    const Pack normal = contact + face_speed;
    const Pack energy = ((wave-a.velocity)*a.energy - a.pressure*(a.velocity+face_speed)
                         + p*normal) / denominator;
    const Pack internal = energy - (0.5*rho*normal)*normal - (rho/a.rho)*a.transverse;
    auto valid = (p > 0.0) & isfinite(p) & (rho > 0.0) & isfinite(rho);
    if constexpr (ideal) valid &= (internal > 0.0) & isfinite(internal);
    else {
        // Supersonic lanes sample upstream. Keep their unused trial density
        // inside the cold curve's domain during masked evaluation.
        valid &= unitiger_eos::admissible_internal<Phys>(unitiger_eos::lanes<Pack>::choose(valid, rho, a.rho), internal, energy);
    }
    return {rho, energy, p, valid};
}

template<bool ideal, class Phys>
unsigned hllc_chunk(const double* left, const double* right, int nf, int dim,
        const std::array<std::array<double,4>,3>& point, const std::array<double,4>& face_speed,
        double* flux, std::array<double,4>& speed) {
    using pack = pack4;
    using mask = typename unitiger_eos::lanes<pack>::mask;
    constexpr auto choose = unitiger_eos::lanes<pack>::choose;
    const pack w = load(face_speed.data());
    const auto l = primitive<ideal,Phys>(left,nf,dim,w);
    const auto r = primitive<ideal,Phys>(right,nf,dim,w);
    const pack davis_l = min(l.velocity-l.sound, r.velocity-r.sound);
    const pack davis_r = max(l.velocity+l.sound, r.velocity+r.sound);
    mask valid = l.valid & r.valid & isfinite(davis_l) & isfinite(davis_r)
                       & (davis_l < davis_r);
    const pack sl = min(pack(0.0), davis_l);
    const pack sr = max(pack(0.0), davis_r);
    max(-sl,sr).copy_to(speed.data(),std::experimental::element_aligned);
    const mask upwind = (sl == 0.0) | (sr == 0.0);
    const pack ql = l.rho*(sl-l.velocity);
    const pack qr = r.rho*(sr-r.velocity);
    const pack denominator = ql-qr;
    const pack contact = (r.pressure-l.pressure + ql*l.velocity - qr*r.velocity)
                         / choose(upwind, pack(1.0), denominator);
    const auto ls = star<ideal,Phys>(l, w, sl, contact, ql, upwind);
    const auto rs = star<ideal,Phys>(r, w, sr, contact, qr, upwind);
    valid &= upwind | (isfinite(denominator) & (denominator != 0.0)
            & (sl < contact) & (contact < sr) & ls.valid & rs.valid);

    // One left/right selection covers all four HLLC regions. A clipped
    // outer wave contributes zero star correction, so use the upstream
    // state on that lane, including its original energy and pressure.
    const mask from_left = (sl == 0.0) | ((sr > 0.0) & (contact >= 0.0));
    const pack rho = choose(from_left, l.rho, r.rho);
    const pack velocity = choose(upwind, choose(from_left, l.velocity, r.velocity), contact);
    const pack mass = velocity*choose(upwind, rho, choose(from_left, ls.rho, rs.rho));
    const pack advect = choose(upwind, velocity, mass/rho);
    const pack pressure = choose(upwind, choose(from_left, l.pressure, r.pressure),
                                choose(from_left, ls.pressure, rs.pressure));
    const pack energy = choose(upwind, choose(from_left, l.energy, r.energy),
                              choose(from_left, ls.energy, rs.energy));
    const pack normal = velocity+w;
    const pack gas_flux = velocity*energy + normal*pressure;

    const mask donor = mass >= 0.0;
    pack transport = mass/choose(donor, l.rho, r.rho);
    const auto advected = [&](int f) {
        return transport*choose(donor, load_field(left,f), load_field(right,f));
    };
    const auto store = [&](int f, const pack& v) {
        valid &= isfinite(v);
        v.copy_to(flux+4*f,std::experimental::element_aligned);
    };
    pack density_flux = mass;
    if (nf > Phys::spc_i) {
        density_flux = pack(0.0);
        for (int f = Phys::spc_i; f < nf; ++f) {
            const pack species = advected(f);
            store(f, species);
            density_flux += species;
        }
        transport = density_flux/choose(donor, l.rho, r.rho);
    } else {
        for (int f = Phys::spc_i; f < nf; ++f) store(f, advected(f));
    }
    store(Phys::rho_i, density_flux);
    store(Phys::tau_i, advected(Phys::tau_i));
    const pack phi = unitiger_riemann::face_potential(load_field(left,Phys::pot_i), l.inv_rho,
                                    load_field(right,Phys::pot_i), r.inv_rho);
    const pack potential = density_flux*phi;
    store(Phys::pot_i, potential);
    store(Phys::egas_i, gas_flux);
    std::array<pack,3> stress;
#ifndef NDEBUG
    stress.fill(pack(std::numeric_limits<double>::signaling_NaN()));
#endif
    for (int d = 0; d < 3; ++d) {
        const int f = Phys::sx_i+d;
        const pack ml = load_field(left,f), mr = load_field(right,f);
        pack momentum = advect*choose(from_left, ml, mr);
        if (d == dim) momentum = choose(upwind, momentum, mass*normal) + pressure;
        store(f, momentum);
        stress[d] = momentum - transport*choose(donor, ml, mr);
    }
    for (int d = 0; d < 3; ++d) {
        const int j = (d+1)%3, k = (d+2)%3;
        store(Phys::lx_i+d, advected(Phys::lx_i+d)
              + load(point[j].data())*stress[k] - load(point[k].data())*stress[j]);
    }
    if (unitiger_eos::lanes<pack>::all(valid)) return 0;
    unsigned failed = 0;
    for (std::size_t lane = 0; lane < 4; ++lane)
        if (!valid[lane]) failed |= 1u << lane;
    return failed;
}

} // namespace octotiger::ppm4::simd
