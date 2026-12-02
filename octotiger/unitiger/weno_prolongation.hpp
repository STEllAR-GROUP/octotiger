// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/reconstruction_flux.hpp"

namespace unitiger_reconstruction {

// Final, conserved child averages shared by regridding and RHS ghost fills.
// Child bits select the positive half on x, y and z, respectively.
template<class State>
void prolong_family(scheme method, const State& u, int center, const std::array<int,3>& stride,
        double h, const std::array<double,3>& position, double* out) {
    using phys = physics<3>;
    using unitiger_weno::detail::scratch;
    const int nf = static_cast<int>(u.size());
    auto store = [out](int, int, int child, int field, double value) { out[8*field+child] = value; };
    if (method == scheme::weno4) {
        unitiger_weno::reconstruct_cell4<3,phys,true>(u,center,stride,h,store);
    } else if (method == scheme::weno3) {
        unitiger_weno::reconstruct_cell<3,phys,true>(u,center,stride,h,store);
    } else if (method == scheme::weno1) {
        for (int f = 0; f < nf; ++f) std::fill_n(out+8*f,8,u[f][center]);
    } else {
        // The limiter acts on actual primitive differences. Apply the inverse
        // frozen Jacobian once per slope to obtain conservative departures.
        constexpr int usual_fields = phys::spc_i+5;
        scratch<double,5*usual_fields+3> local;
        std::unique_ptr<double[]> overflow;
        double* mean = local.data();
        if (nf>usual_fields) {
            overflow.reset(new double[5*nf+3]);
            mean=overflow.get();
#ifndef NDEBUG
            std::fill_n(mean,5*nf+3,std::numeric_limits<double>::signaling_NaN());
#endif
        }
        for (int f = 0; f < nf; ++f) mean[f] = u[f][center];
        double* slope = mean+nf;
        detail::cell_primitive mid{slope+nf,false}, lo{mid.q+nf+1,false}, hi{lo.q+nf+1,false};
        const bool ideal=phys::A_==0. && phys::IPR_RC_==0.;
        detail::read_primitive<3,phys>(mid,u,center,0,ideal);
        unitiger_eos::thermal_state<double> eos;
        if (!ideal)
            eos=unitiger_eos::recover<phys>(mean[phys::rho_i],mid.q[nf],mean[phys::egas_i],
                mean[phys::tau_i],unitiger_eos::gas_coefficient<phys>(mean,nf));
        int dominant = phys::spc_i;
        for (int f = dominant+1; f < nf; ++f) if (mean[f] > mean[dominant]) dominant = f;
        for (int axis = 0; axis < 3; ++axis) {
            detail::read_primitive<3,phys>(lo,u,center-stride[axis],0,ideal);
            detail::read_primitive<3,phys>(hi,u,center+stride[axis],0,ideal);
            const auto limited = [&](int f) { return minmod(mid.q[f]-lo.q[f],hi.q[f]-mid.q[f]); };
            const double rho = mean[phys::rho_i], dr = limited(phys::rho_i);
            const double dp = limited(phys::egas_i), gamma = phys::fgamma_;
            slope[phys::rho_i] = dr;
            for (int f = phys::tau_i; f < nf; ++f) slope[f] = rho*limited(f)+mid.q[f]*dr;
            // Componentwise minmod of X_i need not sum to zero. Close the
            // departure in the dominant species without creating a trace species.
            if (dominant < nf) {
                double remainder = dr;
                for (int f = phys::spc_i; f < nf; ++f) if (f != dominant) remainder -= slope[f];
                slope[dominant] = remainder;
            }
            double de;
            if (ideal) {
                if (mid.dual) slope[phys::tau_i]=mean[phys::tau_i]*dp/(gamma*mid.q[phys::egas_i]);
                de=mid.dual ? limited(nf) : dp/(gamma-1.);
            } else {
                const double dq=unitiger_eos::gas_coefficient<phys>(slope,nf);
                const double residual=dp-eos.dpdrho*dr-eos.dpdq*dq;
                de=eos.dpdu!=0. ? residual/eos.dpdu : limited(nf);
                // At exactly zero thermal energy dP/dtau vanishes. The
                // limited tracer slope is then the independent coordinate.
                if (mid.dual && eos.dpdtau>0.) slope[phys::tau_i]=residual/eos.dpdtau;
            }
            for (int d=0; d<3; ++d) {
                const int f=phys::sx_i+d;
                de+=mid.q[f]*(slope[f]-0.5*mid.q[f]*dr);
            }
            slope[phys::egas_i]=de;
            for (int f = 0; f < nf; ++f) for (int s = 0; s < 8; ++s) {
                const double delta = (s & (1<<axis) ? 0.25 : -0.25)*slope[f];
                if (axis == 0) out[8*f+s] = delta;
                else out[8*f+s] += delta;
            }
        }
        unitiger_weno::detail::store_admissible_points<3,phys,true>(
            mean,[&](int s,int f){return out[8*f+s];},nf,mid.q[nf],store);
    }

    // Preserve parent total L and give siblings the same intrinsic L.
    // Subtract the mean subcell orbital term before restoring each child's
    // orbital L. The wire format already contains this correction.
    for (int d = 0; d < 3; ++d) {
        const int a = (d+1)%3, b = (d+2)%3;
        scratch<double,8> orbital;
        double avg = 0;
        for (int s = 0; s < 8; ++s) {
            const double da = s & (1<<a) ? 0.25*h : -0.25*h;
            const double db = s & (1<<b) ? 0.25*h : -0.25*h;
            const double ma = out[8*(phys::sx_i+a)+s], mb = out[8*(phys::sx_i+b)+s];
            orbital[s] = da*mb-db*ma;
            avg += orbital[s]*0.125;
        }
        for (int s = 0; s < 8; ++s) {
            const double dma = out[8*(phys::sx_i+a)+s]-u[phys::sx_i+a][center];
            const double dmb = out[8*(phys::sx_i+b)+s]-u[phys::sx_i+b][center];
            out[8*(phys::lx_i+d)+s] = u[phys::lx_i+d][center]+(orbital[s]-avg)
                                    + (position[a]*dmb-position[b]*dma);
        }
    }
    if (phys::IPR_RC_!=0.) {
        for (int s=0; s<8; ++s)
            out[8*phys::tau_i+s]=unitiger_eos::cell_temperature<3,phys>(
                [&](int f){ return out[8*f+s]; });
    }

}

} // namespace unitiger_reconstruction
