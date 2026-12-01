// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/riemann_hllc_simd.hpp"
#include "octotiger/unitiger/unitiger.hpp"
#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/physics.hpp"
#include "octotiger/unitiger/physics_impl.hpp"
#include "octotiger/unitiger/riemann.hpp"

#if __has_include(<experimental/simd>)
#include <experimental/simd>
#endif

namespace unitiger_riemann {
namespace {
using Phys = physics<3>;
using lanes = std::array<double, 4>;

struct lane_flux {
    double* data;
    std::size_t fields;
    std::size_t size() const { return fields; }
    double& operator[](std::size_t field) const { return data[4*field]; }
};

// The scalar path owns the widened primitive retry, HLL and exact tests.
// Most faces finish in SIMD and never allocate these temporary vectors.
void recover(unsigned failed, const double* left, const double* right, int nf, int dim,
        const std::array<lanes,3>& point, const lanes& face_speed, double* flux,
        lanes& speed, fallback_counts* counts) {
    std::vector<double> ul, ur;
    ul.reserve(nf);
    ur.reserve(nf);
    for (int q = 0; q < 4; ++q) {
        if (!(failed & (1u << q))) continue;
        ul.clear();
        ur.clear();
        for (int f = 0; f < nf; ++f) {
            ul.push_back(left[4*f+q]);
            ur.push_back(right[4*f+q]);
        }
        const std::array<double,3> x{point[0][q], point[1][q], point[2][q]};
        double sl, sr;
        lane_flux result{flux+q, static_cast<std::size_t>(nf)};
        const auto used = face_flux<3,Phys>(ul, ur, dim, x, face_speed[q], result, sl, sr);
        speed[q] = std::max(-sl, sr);
        if (counts && used != method::hllc) {
            if (used == method::hll) ++counts->hll;
            else ++counts->exact;
        }
    }
}

#if __has_include(<experimental/simd>)

namespace sx = std::experimental;
using pack = sx::fixed_size_simd<double, 4>;
using mask = pack::mask_type;

inline pack load(const double* values) {
    return pack(values, sx::element_aligned);
}

inline pack select(const mask& condition, const pack& yes, pack no) {
    sx::where(condition, no) = yes;
    return no;
}

struct side4 {
    pack rho, energy, velocity, pressure, sound, transverse;
    mask valid;
};

side4 primitive(const double* u, int dim, const pack& face_speed) {
    const pack rho = load(u+4*Phys::rho_i);
    const pack inv = 1.0 / rho;
    const pack m = load(u+4*(Phys::sx_i+dim));
    const pack normal = m*inv;
    pack transverse(0.0);
    for (int d = 0; d < 3; ++d) {
        if (d == dim) continue;
        const pack mt = load(u+4*(Phys::sx_i+d));
        transverse += (0.5*mt)*(mt*inv);
    }
    const pack kinetic = (0.5*m)*normal + transverse;
    const pack energy = load(u+4*Phys::egas_i);
    pack internal = energy - kinetic;
    const mask entropy = internal <= Phys::de_switch_1*energy;
    if (sx::any_of(entropy)) {
        // Only the dual-energy lanes need the fractional power.
        for (int q = 0; q < 4; ++q)
            if (entropy[q]) internal[q] = std::pow(u[4*Phys::tau_i+q], Phys::fgamma_);
    }
    const pack pressure = (Phys::fgamma_-1.0)*internal;
    const pack sound = sx::sqrt(Phys::fgamma_*(pressure*inv));
    const pack velocity = normal - face_speed;
    return {rho, energy, velocity, pressure, sound, transverse,
        (rho > 0.0) & sx::isfinite(rho) & sx::isfinite(inv) & sx::isfinite(kinetic)
        & (pressure > 0.0) & sx::isfinite(pressure) & (sound > 0.0)
        & sx::isfinite(sound) & sx::isfinite(velocity)};
}

struct star4 {
    pack rho, energy, pressure;
    mask valid;
};

inline star4 star(const side4& a, const pack& face_speed, const pack& wave,
                  const pack& contact, const pack& q, const mask& upwind) {
    const pack p = a.pressure + q*(contact-a.velocity);
    // A zero bounding wave samples the upstream state directly. Mask its
    // unused denominator even when that lane sits exactly on the contact.
    const pack denominator = select(upwind, 1.0, wave-contact);
    const pack rho = q/denominator;
    const pack normal = contact + face_speed;
    const pack energy = ((wave-a.velocity)*a.energy - a.pressure*(a.velocity+face_speed)
                         + p*normal) / denominator;
    const pack internal = energy - (0.5*rho*normal)*normal - (rho/a.rho)*a.transverse;
    return {rho, energy, p, (p > 0.0) & sx::isfinite(p) & (rho > 0.0) & sx::isfinite(rho)
        & (internal > 0.0) & sx::isfinite(internal)};
}

#endif
} // namespace

// One 3-D face, field-major traces and fluxes. Each pack is the four
// quadrature points in their original order. No quadrature weighting here.
void hllc_face4(const double* left, const double* right, int nf, int dim,
        const std::array<std::array<double,4>,3>& point,
        const std::array<double,4>& face_speed, double* flux,
        std::array<double,4>& speed, fallback_counts* counts) {
    if (dim < 0 || dim >= 3) throw std::out_of_range("Unitiger Riemann axis is out of range");
#if __has_include(<experimental/simd>)
    if (Phys::A_ != 0.0 || Phys::IPR_RC_ != 0.0) {
        recover(0xf, left, right, nf, dim, point, face_speed, flux, speed, counts);
        return;
    }
    const pack w = load(face_speed.data());
    const auto l = primitive(left, dim, w);
    const auto r = primitive(right, dim, w);
    const pack davis_l = sx::min(l.velocity-l.sound, r.velocity-r.sound);
    const pack davis_r = sx::max(l.velocity+l.sound, r.velocity+r.sound);
    mask valid = l.valid & r.valid & sx::isfinite(davis_l) & sx::isfinite(davis_r)
                       & (davis_l < davis_r);
    const pack sl = sx::min(pack(0.0), davis_l);
    const pack sr = sx::max(pack(0.0), davis_r);
    sx::max(-sl, sr).copy_to(speed.data(), sx::element_aligned);
    const mask upwind = (sl == 0.0) | (sr == 0.0);
    const pack ql = l.rho*(sl-l.velocity);
    const pack qr = r.rho*(sr-r.velocity);
    const pack denominator = ql-qr;
    const pack contact = (r.pressure-l.pressure + ql*l.velocity - qr*r.velocity)
                         / select(upwind, 1.0, denominator);
    const auto ls = star(l, w, sl, contact, ql, upwind);
    const auto rs = star(r, w, sr, contact, qr, upwind);
    valid &= upwind | (sx::isfinite(denominator) & (denominator != 0.0)
            & (sl < contact) & (contact < sr) & ls.valid & rs.valid);

    // One left/right selection covers all four HLLC regions. A clipped
    // outer wave contributes zero star correction, so use the upstream
    // state on that lane, including its original energy and pressure.
    const mask from_left = (sl == 0.0) | ((sr > 0.0) & (contact >= 0.0));
    const pack rho = select(from_left, l.rho, r.rho);
    const pack velocity = select(upwind, select(from_left, l.velocity, r.velocity), contact);
    const pack mass = velocity*select(upwind, rho, select(from_left, ls.rho, rs.rho));
    const pack advect = select(upwind, velocity, mass/rho);
    const pack pressure = select(upwind, select(from_left, l.pressure, r.pressure),
                                select(from_left, ls.pressure, rs.pressure));
    const pack energy = select(upwind, select(from_left, l.energy, r.energy),
                              select(from_left, ls.energy, rs.energy));
    const pack normal = velocity+w;
    const pack gas_flux = velocity*energy + normal*pressure;

    const mask donor = mass >= 0.0;
    const pack transport = mass/select(donor, l.rho, r.rho);
    const auto advected = [&](int f) {
        return transport*select(donor, load(left+4*f), load(right+4*f));
    };
    const auto store = [&](int f, const pack& v) {
        valid &= sx::isfinite(v);
        v.copy_to(flux+4*f, sx::element_aligned);
    };
    store(Phys::rho_i, mass);
    store(Phys::tau_i, advected(Phys::tau_i));
    const pack potential = advected(Phys::pot_i);
    store(Phys::pot_i, potential);
    store(Phys::egas_i, gas_flux + potential);
    for (int f = Phys::spc_i; f < nf; ++f) store(f, advected(f));
    std::array<pack,3> stress;
    for (int d = 0; d < 3; ++d) {
        const int f = Phys::sx_i+d;
        const pack ml = load(left+4*f), mr = load(right+4*f);
        pack momentum = advect*select(from_left, ml, mr);
        if (d == dim) momentum = select(upwind, momentum, mass*normal) + pressure;
        store(f, momentum);
        stress[d] = momentum - transport*select(donor, ml, mr);
    }
    for (int d = 0; d < 3; ++d) {
        const int j = (d+1)%3, k = (d+2)%3;
        store(Phys::lx_i+d, advected(Phys::lx_i+d)
              + load(point[j].data())*stress[k] - load(point[k].data())*stress[j]);
    }
    if (sx::all_of(valid)) return;
    unsigned failed = 0;
    for (int q = 0; q < 4; ++q)
        if (!valid[q]) failed |= 1u << q;
#else
    constexpr unsigned failed = 0xf;
#endif
    recover(failed, left, right, nf, dim, point, face_speed, flux, speed, counts);
}

} // namespace unitiger_riemann
