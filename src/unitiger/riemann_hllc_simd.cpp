// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/riemann_hllc_simd.hpp"
#include "octotiger/unitiger/unitiger.hpp"
#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/physics.hpp"
#include "octotiger/unitiger/physics_impl.hpp"
#include "octotiger/unitiger/riemann.hpp"

#if __has_include(<experimental/simd>)
#include <experimental/simd>
#include "octotiger/unitiger/eos_thermo_simd.hpp"
#endif

namespace unitiger_riemann {
namespace {
using Phys = physics<3>;
template<std::size_t faces>
using lanes = std::array<double, 4*faces>;

struct lane_flux {
    double* data;
    std::size_t fields;
    std::size_t size() const { return fields; }
    double& operator[](std::size_t field) const { return data[4*field]; }
};

// The scalar path owns the widened primitive retry, HLL and exact tests.
// Most faces finish in SIMD and never allocate these temporary vectors.
template<method preferred = method::hllc, std::size_t faces>
void recover(unsigned failed, const std::array<const double*,faces>& left,
        const std::array<const double*,faces>& right, int nf, int dim,
        const std::array<lanes<faces>,3>& point, const lanes<faces>& face_speed,
        const std::array<double*,faces>& flux, lanes<faces>& speed, fallback_counts* counts, energy_flux energy_form) {
    std::vector<double> ul, ur;
    ul.reserve(nf);
    ur.reserve(nf);
    for (std::size_t q = 0; q < 4*faces; ++q) {
        if (!(failed & (1u << q))) continue;
        ul.clear();
        ur.clear();
        for (int f = 0; f < nf; ++f) {
            ul.push_back(left[q/4][4*f+q%4]);
            ur.push_back(right[q/4][4*f+q%4]);
        }
        const std::array<double,3> x{point[0][q], point[1][q], point[2][q]};
        double sl, sr;
        lane_flux result{flux[q/4]+q%4, static_cast<std::size_t>(nf)};
        const auto used = face_flux<3,Phys,lane_flux,preferred>(ul, ur, dim, x, face_speed[q], result, sl, sr, energy_form);
        speed[q] = std::max(-sl, sr);
        if (counts && used != preferred) {
            if (used == method::hll) ++counts->hll;
            else ++counts->exact;
        }
    }
}

#if __has_include(<experimental/simd>)

namespace sx = std::experimental;
using face_pack = sx::fixed_size_simd<double,4>;
// A face always owns four adjacent quadrature values for each field.
// Native packs wider than a face gather two sequences; narrow packs load
// contiguous segments of one face.
template<class Pack, std::size_t faces>
inline Pack load_field(const std::array<const double*,faces>& u, int f, std::size_t first) {
    if constexpr (Pack::size() <= 4) {
        return Pack(u[first/4]+4*f+first%4, sx::element_aligned);
    } else {
        static_assert(Pack::size() == 8 && faces == 2);
        const face_pack a(u[0]+4*f, sx::element_aligned);
        const face_pack b(u[1]+4*f, sx::element_aligned);
        return sx::static_simd_cast<Pack>(sx::concat(a,b));
    }
}

template<class Pack, std::size_t faces>
inline void store_field(const std::array<double*,faces>& flux, int f, std::size_t first, const Pack& v) {
    if constexpr (Pack::size() <= 4) {
        v.copy_to(flux[first/4]+4*f+first%4, sx::element_aligned);
    } else {
        const auto halves = sx::split<face_pack>(v);
        for (std::size_t i = 0; i < faces; ++i) halves[i].copy_to(flux[i]+4*f, sx::element_aligned);
    }
}

template<class Pack>
inline Pack select(const typename Pack::mask_type& condition, const Pack& yes, Pack no) {
    sx::where(condition, no) = yes;
    return no;
}

template<class Pack>
struct side {
    Pack rho, inv_rho, energy, velocity, pressure, sound, transverse;
    typename Pack::mask_type valid;
};

template<bool ideal, class pack, std::size_t faces>
side<pack> primitive(const std::array<const double*,faces>& u, int nf, int dim,
        const pack& face_speed, std::size_t first) {
    using mask = typename pack::mask_type;
    const pack rho = load_field<pack>(u,Phys::rho_i,first);
    const pack inv = 1.0 / rho;
    const pack m = load_field<pack>(u,Phys::sx_i+dim,first);
    const pack normal = m*inv;
    pack transverse(0.0);
    for (int d = 0; d < 3; ++d) {
        if (d == dim) continue;
        const pack mt = load_field<pack>(u,Phys::sx_i+d,first);
        transverse += (0.5*mt)*(mt*inv);
    }
    const pack kinetic = (0.5*m)*normal + transverse;
    const pack energy = load_field<pack>(u,Phys::egas_i,first);
    pack internal = energy - kinetic;
    pack pressure, sound;
    if constexpr (ideal) {
        const mask entropy = internal <= Phys::de_switch_1*energy;
        if (sx::any_of(entropy)) {
            for (std::size_t q = 0; q < pack::size(); ++q)
                if (entropy[q]) internal[q] = std::pow(u[(first+q)/4][4*Phys::tau_i+(first+q)%4], Phys::fgamma_);
        }
        pressure = (Phys::fgamma_-1.0)*internal;
        sound = sx::sqrt(Phys::fgamma_*(pressure*inv));
    } else {
        pack q(0.0);
        if (Phys::IPR_RC_ != 0.0) {
            for (int f = Phys::spc_i; f < nf; ++f)
                q += load_field<pack>(u,f,first) / Phys::mu_[f-Phys::spc_i];
            q *= Phys::IPR_IC_;
        }
        const auto thermo = unitiger_eos::recover<Phys>(rho, internal, energy,
            load_field<pack>(u,Phys::tau_i,first), q);
        pressure = thermo.p;
        sound = sx::sqrt(thermo.sound2);
    }
    const pack velocity = normal - face_speed;
    return {rho, inv, energy, velocity, pressure, sound, transverse,
        (rho > 0.0) & sx::isfinite(rho) & sx::isfinite(inv) & sx::isfinite(kinetic)
        & (pressure > 0.0) & sx::isfinite(pressure) & (sound > 0.0)
        & sx::isfinite(sound) & sx::isfinite(velocity)};
}

template<class Pack>
struct star_state {
    Pack rho, energy, pressure;
    typename Pack::mask_type valid;
};

template<bool ideal, class Pack>
inline star_state<Pack> star(const side<Pack>& a, const Pack& face_speed, const Pack& wave,
        const Pack& contact, const Pack& q, const typename Pack::mask_type& upwind) {
    const Pack p = a.pressure + q*(contact-a.velocity);
    // A zero bounding wave samples the upstream state directly. Mask its
    // unused denominator even when that lane sits exactly on the contact.
    const Pack denominator = select(upwind, Pack(1.0), wave-contact);
    const Pack rho = q/denominator;
    const Pack normal = contact + face_speed;
    const Pack energy = ((wave-a.velocity)*a.energy - a.pressure*(a.velocity+face_speed)
                         + p*normal) / denominator;
    const Pack internal = energy - (0.5*rho*normal)*normal - (rho/a.rho)*a.transverse;
    auto valid = (p > 0.0) & sx::isfinite(p) & (rho > 0.0) & sx::isfinite(rho);
    if constexpr (ideal) valid &= (internal > 0.0) & sx::isfinite(internal);
    else {
        // Supersonic lanes sample upstream. Keep their unused trial density
        // inside the cold curve's domain during masked evaluation.
        valid &= unitiger_eos::admissible_internal<Phys>(select(valid, rho, a.rho), internal, energy);
    }
    return {rho, energy, p, valid};
}

template<bool ideal, class pack, std::size_t faces>
unsigned hllc_chunk(const std::array<const double*,faces>& left, const std::array<const double*,faces>& right,
        int nf, int dim, const std::array<lanes<faces>,3>& point, const lanes<faces>& face_speed,
        const std::array<double*,faces>& flux, lanes<faces>& speed, std::size_t first, energy_flux energy_form) {
    using mask = typename pack::mask_type;
    const pack w(face_speed.data()+first, sx::element_aligned);
    const auto l = primitive<ideal>(left,nf,dim,w,first);
    const auto r = primitive<ideal>(right,nf,dim,w,first);
    const pack davis_l = sx::min(l.velocity-l.sound, r.velocity-r.sound);
    const pack davis_r = sx::max(l.velocity+l.sound, r.velocity+r.sound);
    mask valid = l.valid & r.valid & sx::isfinite(davis_l) & sx::isfinite(davis_r)
                       & (davis_l < davis_r);
    const pack sl = sx::min(pack(0.0), davis_l);
    const pack sr = sx::max(pack(0.0), davis_r);
    sx::max(-sl, sr).copy_to(speed.data()+first, sx::element_aligned);
    const mask upwind = (sl == 0.0) | (sr == 0.0);
    const pack ql = l.rho*(sl-l.velocity);
    const pack qr = r.rho*(sr-r.velocity);
    const pack denominator = ql-qr;
    const pack contact = (r.pressure-l.pressure + ql*l.velocity - qr*r.velocity)
                         / select(upwind, pack(1.0), denominator);
    const auto ls = star<ideal>(l, w, sl, contact, ql, upwind);
    const auto rs = star<ideal>(r, w, sr, contact, qr, upwind);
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
    pack transport = mass/select(donor, l.rho, r.rho);
    const auto advected = [&](int f) {
        return transport*select(donor, load_field<pack>(left,f,first), load_field<pack>(right,f,first));
    };
    const auto store = [&](int f, const pack& v) {
        valid &= sx::isfinite(v);
        store_field(flux, f, first, v);
    };
    pack density_flux = mass;
    if (energy_form == energy_flux::gas_only && nf > Phys::spc_i) {
        density_flux = pack(0.0);
        for (int f = Phys::spc_i; f < nf; ++f) {
            const pack species = advected(f);
            store(f, species);
            density_flux += species;
        }
        transport = density_flux/select(donor, l.rho, r.rho);
    } else {
        for (int f = Phys::spc_i; f < nf; ++f) store(f, advected(f));
    }
    store(Phys::rho_i, density_flux);
    store(Phys::tau_i, advected(Phys::tau_i));
    const pack phi = face_potential(load_field<pack>(left,Phys::pot_i,first), l.inv_rho,
                                    load_field<pack>(right,Phys::pot_i,first), r.inv_rho);
    const pack potential = density_flux*phi;
    store(Phys::pot_i, potential);
    store(Phys::egas_i, energy_form == energy_flux::gas_only ? gas_flux : gas_flux + potential);
    std::array<pack,3> stress;
#ifndef NDEBUG
    stress.fill(pack(std::numeric_limits<double>::signaling_NaN()));
#endif
    for (int d = 0; d < 3; ++d) {
        const int f = Phys::sx_i+d;
        const pack ml = load_field<pack>(left,f,first), mr = load_field<pack>(right,f,first);
        pack momentum = advect*select(from_left, ml, mr);
        if (d == dim) momentum = select(upwind, momentum, mass*normal) + pressure;
        store(f, momentum);
        stress[d] = momentum - transport*select(donor, ml, mr);
    }
    for (int d = 0; d < 3; ++d) {
        const int j = (d+1)%3, k = (d+2)%3;
        store(Phys::lx_i+d, advected(Phys::lx_i+d)
              + pack(point[j].data()+first,sx::element_aligned)*stress[k] - pack(point[k].data()+first,sx::element_aligned)*stress[j]);
    }
    if (sx::all_of(valid)) return 0;
    unsigned failed = 0;
    for (std::size_t lane = 0; lane < pack::size(); ++lane)
        if (!valid[lane]) failed |= 1u << (first+lane);
    return failed;
}
#endif

template<std::size_t faces>
void hllc_faces(const std::array<const double*,faces>& left, const std::array<const double*,faces>& right,
        int nf, int dim, const std::array<lanes<faces>,3>& point, const lanes<faces>& face_speed,
        const std::array<double*,faces>& flux, lanes<faces>& speed, fallback_counts* counts, energy_flux energy_form) {
    static_assert(faces == 1 || faces == 2);
    constexpr std::size_t points = 4*faces;
    if (dim < 0 || dim >= 3) throw std::out_of_range("Unitiger Riemann axis is out of range");
    unsigned failed = (1u << points) - 1;
#if __has_include(<experimental/simd>)
    using native = sx::native_simd<double>;
    // A boundary or an odd tail can supply just one four-point face.
    using pack = std::conditional_t<(native::size() <= points), native, sx::fixed_size_simd<double,points>>;
    static_assert(points % pack::size() == 0);
    failed = 0;
    const bool ideal = Phys::A_ == 0.0 && Phys::IPR_RC_ == 0.0;
    for (std::size_t first = 0; first < points; first += pack::size()) {
        failed |= ideal
            ? hllc_chunk<true,pack>(left, right, nf, dim, point, face_speed, flux, speed, first, energy_form)
            : hllc_chunk<false,pack>(left, right, nf, dim, point, face_speed, flux, speed, first, energy_form);
    }
    if (failed == 0) return;
#endif
    recover(failed, left, right, nf, dim, point, face_speed, flux, speed, counts, energy_form);
}

} // namespace

void hllc_face4(const double* left, const double* right, int nf, int dim,
        const std::array<std::array<double,4>,3>& point, const std::array<double,4>& face_speed,
        double* flux, std::array<double,4>& speed, fallback_counts* counts, energy_flux energy_form) {
    hllc_faces<1>({left}, {right}, nf, dim, point, face_speed, {flux}, speed, counts, energy_form);
}

void hll_face4(const double* left, const double* right, int nf, int dim,
        const std::array<std::array<double,4>,3>& point, const std::array<double,4>& face_speed,
        double* flux, std::array<double,4>& speed, fallback_counts* counts, energy_flux energy_form) {
    recover<method::hll,1>(0xfu, {left}, {right}, nf, dim, point, face_speed, {flux}, speed, counts, energy_form);
}

void hllc_face8(const std::array<const double*,2>& left, const std::array<const double*,2>& right,
        int nf, int dim, const std::array<std::array<double,8>,3>& point,
        const std::array<double,8>& face_speed, const std::array<double*,2>& flux,
        std::array<double,8>& speed, fallback_counts* counts, energy_flux energy_form) {
    hllc_faces<2>(left, right, nf, dim, point, face_speed, flux, speed, counts, energy_form);
}

} // namespace unitiger_riemann
