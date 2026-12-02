// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/unitiger.hpp"
#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/physics.hpp"
#include "octotiger/unitiger/physics_impl.hpp"
#include "octotiger/unitiger/cweno3.hpp"
#include "octotiger/unitiger/cweno_jacobian.hpp"

#include "octotiger/unitiger/eos_thermo_simd.hpp"
#include <optional>

namespace unitiger_weno::detail {

namespace sx = std::experimental;
template<class Pack>
inline Pack load_cells(const double* pointer) {
    return Pack(pointer, sx::element_aligned);
}

template<int Width>
struct batch_context {
    static_assert(Width == 2 || Width == 4 || Width == 8);
    using cell_pack = sx::fixed_size_simd<double,Width>;
    using Phys = physics<3>;
#ifdef OCTOTIGER_MAX_NUMBER_FIELDS
    static constexpr int max_fields = std::max(Phys::spc_i+5, OCTOTIGER_MAX_NUMBER_FIELDS);
#else
    static constexpr int max_fields = Phys::spc_i+5;
#endif
    static constexpr int nodes = 24;
    int nf;
    double* traces;
    scratch<cell_pack,max_fields> mean;
    scratch<cell_pack,3> velocity;
    cell_pack inv_rho, internal, specific_kinetic, velocity_scale, inv_internal;

    unitiger_eos::thermal_state<cell_pack> thermo;

    batch_context(int fields, double* output) : nf(fields), traces(output) {}

    // Resolve each donor thermodynamic branch independently across the pack.
    bool prepare(const hydro::state_type& u, int first) {
        if (nf < Phys::spc_i || nf > max_fields)
            return false;
        for (int f = 0; f < nf; ++f) mean[f] = load_cells<cell_pack>(u[f].data()+first);
        const cell_pack rho = mean[Phys::rho_i], energy = mean[Phys::egas_i];
        if (!sx::all_of((rho > 0.0) && sx::isfinite(rho))) return false;
        inv_rho = 1.0/rho;
        cell_pack kinetic(0.0);
        for (int d = 0; d < 3; ++d) {
            const cell_pack m = mean[Phys::sx_i+d];
            velocity[d] = m*inv_rho;
            kinetic += (0.5*m)*velocity[d];
        }
        internal = energy-kinetic;
        specific_kinetic = kinetic*inv_rho;
        if (Phys::A_!=0. || Phys::IPR_RC_!=0.) {
            cell_pack q(0.);
            if (Phys::IPR_RC_!=0.) {
                for (int f=Phys::spc_i; f<nf; ++f) q+=mean[f]/Phys::mu_[f-Phys::spc_i];
                q*=Phys::IPR_IC_;
            }
            thermo=unitiger_eos::recover<Phys>(rho,internal,energy,mean[Phys::tau_i],q);
            return sx::all_of((thermo.p>0.) && (thermo.sound2>0.) && sx::isfinite(thermo.sound2));
        }
        const double gm1 = Phys::fgamma_-1.0;
        const cell_pack pressure = gm1*internal;
        if (!sx::all_of((internal > Phys::de_switch_1*energy) && (pressure > 0.0)
                && sx::isfinite(pressure) && (mean[Phys::tau_i] >= 0.0))) return false;
        velocity_scale = inv_rho*(1.0/sx::sqrt(Phys::fgamma_*pressure*inv_rho));
        inv_internal = 1.0/(pressure/gm1);
        return true;
    }

    template<class Coefficients, class Accumulate>
    void scaled_components(const Coefficients& q, Accumulate&& add) const {
        if (Phys::A_!=0. || Phys::IPR_RC_!=0.) {
            project_eos_components<3,Phys>(mean,q,nf,velocity,inv_rho,specific_kinetic,thermo,add);
            return;
        }
        project_components<3,Phys>(mean, q, nf, velocity, inv_rho, specific_kinetic,
            velocity_scale, inv_internal, false, add);
    }

    template<class Rows>
    void finish(Rows& q, int offset,const hydro::state_type& u,int first,const std::array<int,3>& stride) const {
        const cell_pack rho = mean[Phys::rho_i], tau = mean[Phys::tau_i];
        typename cell_pack::mask_type valid(true);
        for (int p = offset; p < offset+nodes; ++p) {
            const cell_pack t = tau+q[Phys::tau_i][p];
            valid &= (rho+q[Phys::rho_i][p] > 0.0) && ((t > 0.0) || ((tau == 0.0) && (t == 0.0)));
        }
        for (int f = Phys::spc_i; f < nf; ++f)
            for (int p = offset; p < offset+nodes; ++p) valid &= mean[f]+q[f][p] >= 0.0;
        const bool project=Phys::A_!=0. && sx::any_of(thermo.dual);
        std::optional<cold_face_bounds<3,Phys,cell_pack>> bounds;
        if (project && sx::all_of(valid)) {
            bounds.emplace(stride,[&](int f,int off) {return load_cells<cell_pack>(u[f].data()+first+off);});
            for (int p=offset; p<offset+nodes; ++p)
                valid &= !thermo.dual || rho+q[Phys::rho_i][p]>=bounds->density_min;
        }
        if (sx::all_of(valid) && !(project && sx::all_of(thermo.dual))) {
            const bool nonideal=Phys::A_!=0. || Phys::IPR_RC_!=0.;
            const cell_pack deficit=nonideal ? unitiger_eos::specific_deficit<Phys>(rho,internal) : cell_pack(0.);
            cell_pack upper_floor(Phys::IPR_eint_floor);
            if (Phys::A_!=0.) {
                cell_pack max_rho=rho;
                for (int p=offset; p<offset+nodes; ++p) max_rho=sx::max(max_rho,rho+q[Phys::rho_i][p]);
                upper_floor=unitiger_eos::cold_curve<Phys>(max_rho).e;
            }
            for (int p = offset; p < offset+nodes; ++p) {
                const cell_pack r = rho+q[Phys::rho_i][p], e = mean[Phys::egas_i]+q[Phys::egas_i][p];
                cell_pack kinetic(0.0);
                for (int d = 0; d < 3; ++d) {
                    const cell_pack m = mean[Phys::sx_i+d]+q[Phys::sx_i+d][p];
                    kinetic += (0.5*m)*(m/r);
                }
                const cell_pack ei = e-kinetic;
                if (nonideal) {
                    auto admissible=unitiger_eos::admissible_trace<Phys>(r,ei,e,deficit,upper_floor);
                    if (project) admissible |= thermo.dual;
                    valid &= admissible;
                }
                else valid &= sx::isfinite(ei) && (ei > 0.0) && ((ei > Phys::de_switch_1*e) || (tau+q[Phys::tau_i][p] > 0.0));
            }
        }
        if (!sx::all_of(valid)) {
            // Reuse the fitted polynomials, including on the rare limited cells.
            for (int lane = 0; lane < Width; ++lane) {
                scratch<double,max_fields> lane_mean;
                for (int f = 0; f < nf; ++f) lane_mean[f] = mean[f][lane];
                store_admissible_points<3,Phys>(lane_mean,
                    [&](int p, int f) { return double(q[f][offset+p][lane]); }, nf, internal[lane],
                    [&](int axis, int side, int p, int f, double v) {
                        traces[(lane*nodes+4*(2*axis+side))*nf+4*f+p] = v;
                    },[&] {
                        return cold_face_bounds<3,Phys,double>(stride,[&](int f,int off) {return u[f][first+lane+off];});
                    });
            }
            return;
        }
        if (project) {
            const cell_pack cold=unitiger_eos::cold_curve<Phys>(rho).e;
            const auto dual_value=[&](cell_pack value) {
                return unitiger_eos::lanes<cell_pack>::choose(thermo.dual,value,cell_pack(0.));
            };
            const cell_pack mismatch=unitiger_eos::wd_trace_mismatch<Phys>(rho,dual_value(internal-cold),dual_value(tau));
            // Overwrite the fitted energy, tracer, potential and momentum rows
            // with absolute face values. Warm lanes retain their original traces.
            for (int p=offset; p<offset+nodes; ++p) {
                const cell_pack r=rho+q[Phys::rho_i][p];
                for (int f=Phys::tau_i; f<Phys::sx_i+3; ++f) {
                    const cell_pack raw=mean[f]+q[f][p];
                    q[f][p]=unitiger_eos::lanes<cell_pack>::choose(thermo.dual,bounds->bounded(f,r,raw),raw);
                }
                cell_pack kinetic(0.);
                for (int d=0; d<3; ++d) {
                    const cell_pack m=q[Phys::sx_i+d][p];
                    kinetic+=(0.5*m)*(m/r);
                }
                const cell_pack e=unitiger_eos::wd_trace_energy<Phys>(r,kinetic,dual_value(q[Phys::tau_i][p]),mismatch);
                q[Phys::egas_i][p]=unitiger_eos::lanes<cell_pack>::choose(thermo.dual,e,
                    mean[Phys::egas_i]+q[Phys::egas_i][p]);
            }
        }
        // Transpose the cell lanes into the four Gauss lanes consumed by HLLC.
        for (int face = 0; face < 6; ++face) {
            for (int f = 0; f < nf; ++f) {
                const int p = offset+4*face;
                const bool absolute=project && f>=Phys::egas_i && f<Phys::sx_i+3;
                const cell_pack base=absolute ? cell_pack(0.) : mean[f];
                const std::array<cell_pack,4> value = {base+q[f][p], base+q[f][p+1],
                    base+q[f][p+2], base+q[f][p+3]};
                for (int lane = 0; lane < Width; ++lane) {
                    sx::fixed_size_simd<double,4> gauss([&](auto point) { return double(value[point][lane]); });
                    gauss.copy_to(traces+(lane*nodes+4*face)*nf+4*f, sx::element_aligned);
                }
            }
        }
    }
};

} // namespace unitiger_weno::detail
