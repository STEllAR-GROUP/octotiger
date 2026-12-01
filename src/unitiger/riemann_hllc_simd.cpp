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
template<std::size_t faces>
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
        const auto used = face_flux<3,Phys>(ul, ur, dim, x, face_speed[q], result, sl, sr, energy_form);
        speed[q] = std::max(-sl, sr);
        if (counts && used != method::hllc) {
            if (used == method::hll) ++counts->hll;
            else ++counts->exact;
        }
    }
}

#if __has_include(<experimental/simd>)

namespace sx = std::experimental;
using face_pack = sx::fixed_size_simd<double,4>;
template<std::size_t faces>
using point_pack = sx::fixed_size_simd<double,4*faces>;

// Neighboring faces need not have adjacent backing buffers. Join only the
// current field's two four-point sequences and split the result on store.
template<std::size_t faces>
inline point_pack<faces> load_field(const std::array<const double*,faces>& u, int f) {
    const face_pack a(u[0]+4*f, sx::element_aligned);
    if constexpr (faces == 1) return a;
    else {
        const face_pack b(u[1]+4*f, sx::element_aligned);
        return sx::static_simd_cast<point_pack<faces>>(sx::concat(a,b));
    }
}

template<std::size_t faces>
inline void store_field(const std::array<double*,faces>& flux, int f, const point_pack<faces>& v) {
    if constexpr (faces == 1) v.copy_to(flux[0]+4*f, sx::element_aligned);
    else {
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
    Pack rho, energy, velocity, pressure, sound, transverse;
    typename Pack::mask_type valid;
};

template<std::size_t faces>
side<point_pack<faces>> primitive(const std::array<const double*,faces>& u, int dim,
        const point_pack<faces>& face_speed) {
    using pack = point_pack<faces>;
    using mask = typename pack::mask_type;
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
    const mask entropy = internal <= Phys::de_switch_1*energy;
    if (sx::any_of(entropy)) {
        // Only the dual-energy lanes need the fractional power.
        for (std::size_t q = 0; q < 4*faces; ++q)
            if (entropy[q]) internal[q] = std::pow(u[q/4][4*Phys::tau_i+q%4], Phys::fgamma_);
    }
    const pack pressure = (Phys::fgamma_-1.0)*internal;
    const pack sound = sx::sqrt(Phys::fgamma_*(pressure*inv));
    const pack velocity = normal - face_speed;
    return {rho, energy, velocity, pressure, sound, transverse,
        (rho > 0.0) & sx::isfinite(rho) & sx::isfinite(inv) & sx::isfinite(kinetic)
        & (pressure > 0.0) & sx::isfinite(pressure) & (sound > 0.0)
        & sx::isfinite(sound) & sx::isfinite(velocity)};
}

template<class Pack>
struct star_state {
    Pack rho, energy, pressure;
    typename Pack::mask_type valid;
};

template<class Pack>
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
    return {rho, energy, p, (p > 0.0) & sx::isfinite(p) & (rho > 0.0) & sx::isfinite(rho)
        & (internal > 0.0) & sx::isfinite(internal)};
}

// Select a four-point face from either half of an eight-lane state.
template<int half>
inline face_pack side_half(const point_pack<2>& values) {
    return sx::split<face_pack>(values)[half];
}
template<int half>
inline face_pack::mask_type side_half(const point_pack<2>::mask_type& values) {
    return sx::split<face_pack::mask_type>(values)[half];
}
template<int half>
inline side<face_pack> side_half(const side<point_pack<2>>& v) {
    return {side_half<half>(v.rho), side_half<half>(v.energy), side_half<half>(v.velocity),
        side_half<half>(v.pressure), side_half<half>(v.sound), side_half<half>(v.transverse),
        side_half<half>(v.valid)};
}
inline point_pack<2> join_sides(const face_pack& left, const face_pack& right) {
    return sx::static_simd_cast<point_pack<2>>(sx::concat(left,right));
}
#endif

template<std::size_t faces, bool side_lanes=false>
void hllc_faces(const std::array<const double*,faces>& left, const std::array<const double*,faces>& right,
        int nf, int dim, const std::array<lanes<faces>,3>& point, const lanes<faces>& face_speed,
        const std::array<double*,faces>& flux, lanes<faces>& speed, fallback_counts* counts, energy_flux energy_form) {
    static_assert(faces == 1 || faces == 2);
    constexpr unsigned all_lanes = (1u << (4*faces)) - 1;
    if (dim < 0 || dim >= 3) throw std::out_of_range("Unitiger Riemann axis is out of range");
#if __has_include(<experimental/simd>)
    using pack = point_pack<faces>;
    using mask = typename pack::mask_type;
    if (Phys::A_ != 0.0 || Phys::IPR_RC_ != 0.0) {
        recover(all_lanes, left, right, nf, dim, point, face_speed, flux, speed, counts, energy_form);
        return;
    }
    const pack w(face_speed.data(), sx::element_aligned);
    // Four independent left traces occupy lanes 0-3, the four matching
    // right traces lanes 4-7. Each pair shares one physical face velocity.
    const auto primitives = [&] {
        if constexpr (side_lanes) {
            static_assert(faces == 1);
            return primitive<2>({left[0],right[0]}, dim, join_sides(w,w));
        } else return std::array{primitive(left,dim,w), primitive(right,dim,w)};
    }();
    const auto l = [&] {
        if constexpr (side_lanes) return side_half<0>(primitives);
        else return primitives[0];
    }();
    const auto r = [&] {
        if constexpr (side_lanes) return side_half<1>(primitives);
        else return primitives[1];
    }();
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
                         / select(upwind, pack(1.0), denominator);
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
        return transport*select(donor, load_field(left,f), load_field(right,f));
    };
    const auto store = [&](int f, const pack& v) {
        valid &= sx::isfinite(v);
        store_field(flux, f, v);
    };
    store(Phys::rho_i, mass);
    store(Phys::tau_i, advected(Phys::tau_i));
    const pack potential = advected(Phys::pot_i);
    store(Phys::pot_i, potential);
    store(Phys::egas_i, energy_form == energy_flux::gas_only ? gas_flux : gas_flux + potential);
    for (int f = Phys::spc_i; f < nf; ++f) store(f, advected(f));
    std::array<pack,3> stress;
#ifndef NDEBUG
    stress.fill(pack(std::numeric_limits<double>::signaling_NaN()));
#endif
    for (int d = 0; d < 3; ++d) {
        const int f = Phys::sx_i+d;
        const pack ml = load_field(left,f), mr = load_field(right,f);
        pack momentum = advect*select(from_left, ml, mr);
        if (d == dim) momentum = select(upwind, momentum, mass*normal) + pressure;
        store(f, momentum);
        stress[d] = momentum - transport*select(donor, ml, mr);
    }
    for (int d = 0; d < 3; ++d) {
        const int j = (d+1)%3, k = (d+2)%3;
        store(Phys::lx_i+d, advected(Phys::lx_i+d)
              + pack(point[j].data(),sx::element_aligned)*stress[k] - pack(point[k].data(),sx::element_aligned)*stress[j]);
    }
    if (sx::all_of(valid)) return;
    unsigned failed = 0;
    for (std::size_t q = 0; q < 4*faces; ++q)
        if (!valid[q]) failed |= 1u << q;
#else
    constexpr unsigned failed = all_lanes;
#endif
    recover(failed, left, right, nf, dim, point, face_speed, flux, speed, counts, energy_form);
}

} // namespace

void hllc_face4(const double* left, const double* right, int nf, int dim,
        const std::array<std::array<double,4>,3>& point, const std::array<double,4>& face_speed,
        double* flux, std::array<double,4>& speed, fallback_counts* counts, energy_flux energy_form) {
    hllc_faces<1>({left}, {right}, nf, dim, point, face_speed, {flux}, speed, counts, energy_form);
}

void hllc_face4_sides8(const double* left, const double* right, int nf, int dim,
        const std::array<std::array<double,4>,3>& point, const std::array<double,4>& face_speed,
        double* flux, std::array<double,4>& speed, fallback_counts* counts, energy_flux energy_form) {
    hllc_faces<1,true>({left}, {right}, nf, dim, point, face_speed, {flux}, speed, counts, energy_form);
}

void hllc_face8(const std::array<const double*,2>& left, const std::array<const double*,2>& right,
        int nf, int dim, const std::array<std::array<double,8>,3>& point,
        const std::array<double,8>& face_speed, const std::array<double*,2>& flux,
        std::array<double,8>& speed, fallback_counts* counts, energy_flux energy_form) {
    hllc_faces<2>(left, right, nf, dim, point, face_speed, flux, speed, counts, energy_form);
}

} // namespace unitiger_riemann
