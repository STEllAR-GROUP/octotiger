// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/unitiger.hpp"
#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/physics_impl.hpp"
#include "octotiger/unitiger/weno_face_packet.hpp"

#include <stdexcept>
#include <string>

namespace {
using phys=physics<3>;
using scheme=unitiger_reconstruction::scheme;
using solver=unitiger_riemann::solver;
using flux_type=std::array<hydro::state_type,3>;

void near(double actual,double expected) {
    if (!(std::abs(actual-expected)<=4.e-12*std::max(1.,std::abs(expected))))
        throw std::runtime_error("Peer trace flux or CFL mismatch: "+std::to_string(actual)+" vs "+std::to_string(expected));
}

template<int BW>
void check(scheme method,solver riemann,unitiger_reconstruction::simd_options simd,int mask) {
    constexpr int n=8;
    using geo=cell_geometry<3,n,BW>;
    constexpr std::array<int,3> stride{geo::H_DNX,geo::H_DNY,1};
    const bool center=method==scheme::weno1 || method==scheme::weno2;
    const int nf=phys::field_count();
    hydro::state_type u(nf);
    hydro::x_type x(3);
    for (auto& f:u) f.reserve(geo::H_N3);
    for (int i=0;i<geo::H_NX;++i) for (int j=0;j<geo::H_NX;++j) for (int k=0;k<geo::H_NX;++k) {
        const int pos[]={i,j,k};
        std::array<int,3> p;
        for (int d=0; d<3; ++d) {
            p[d]=(pos[d]-BW+n)%n;
            x[d].push_back((pos[d]-BW+.5)/n);
        }
        const double a=std::cos(2.*std::acos(-1.)*(p[0]+2*p[1]+3*p[2])/n);
        const bool dense=p[0]<n/2;
        const double rho=(dense ? 1.2 : .8)+.04*a;
        std::vector<double> state(nf,0.);
        state[phys::rho_i]=rho;
        state[phys::spc_i]=.2*rho;
        state[phys::spc_i+1]=.8*rho;
        state[phys::tau_i]=phys::IPR_RC_ ? 1. : .05*rho;
        state[phys::pot_i]=(.75+.04*a)*rho;
        double kinetic=0.;
        for (int d=0; d<3; ++d) {
            const double v=(d==0 ? (dense ? .3 : -.2) : .01*p[d])+.02*a;
            state[phys::sx_i+d]=rho*v;
            kinetic+=.5*rho*v*v;
        }
        if (phys::A_!=0. && dense) state[phys::egas_i]=kinetic+unitiger_eos::cold_curve<phys>(rho).e;
        else {
            double internal,sound2;
            const double gas=unitiger_eos::gas_coefficient<phys>(state,nf);
            if (!unitiger_eos::from_pressure<phys>(rho,dense ? 4. : 1.,gas,internal,sound2)) throw std::runtime_error("EOS fixture");
            state[phys::egas_i]=kinetic+internal;
        }
        for (int f=0; f<nf; ++f) u[f].push_back(state[f]);
    }

    flux_type baseline,exchanged;
    for (auto grid:{&baseline,&exchanged}) for (auto& axis:*grid) {
        axis.resize(nf);
        for (auto& field:axis) field.assign(geo::H_N3,std::numeric_limits<double>::signaling_NaN());
    }
    constexpr auto energy=unitiger_riemann::energy_flux::gas_only;
    const auto before=unitiger_reconstruction::weno_stage_flux<3,n,phys,BW>(
        method,riemann,u,baseline,x,.125,nullptr,nullptr,simd,energy,true);
    const unsigned outbound=((mask&0x15)<<1)|((mask&0x2a)>>1);
    auto send=unitiger_reconstruction::detail::owned_face_packets<phys>(
        method,riemann,simd,u,n,stride,BW,1./n,outbound,true);
    std::array<std::vector<double>,6> peer;
    const int face_values=n*n*nf*(center ? 1 : 4);
    for (int face=0;face<6;++face) {
        peer[face]=std::move(send[face^1]);
        const int expected=mask&(1<<face) ? face_values : 0;
        if (static_cast<int>(peer[face].size())!=expected) throw std::runtime_error("Face packet length");
    }

    // Independently enumerate the cell averages needed by the owned donors,
    // fallback exterior donors, and transverse shock sensor. Poison all others.
    std::vector<bool> used(geo::H_N3);
    const auto keep=[&](int c) {
        used.at(c)=true;
        if (method==scheme::weno1) return;
        const int radius=method==scheme::weno4 ? 2 : 1;
        for (int d=0;d<3;++d) for (int r=1;r<=radius;++r) for (int sign:{-1,1})
            used.at(c+sign*r*stride[d])=true;
        if (center) return;
        for (int a=-1;a<=1;++a) for (int b=-1;b<=1;++b) for (int e=-1;e<=1;++e)
            if (method==scheme::weno4 || (a && b && e)) used.at(c+a*stride[0]+b*stride[1]+e)=true;
    };
    for (int i=0;i<n;++i) for (int j=0;j<n;++j) for (int k=0;k<n;++k) {
        const int c=geo::to_index(i+BW,j+BW,k+BW),p[]={i,j,k};
        keep(c);
        for (int d=0;d<3;++d) for (int side=0;side<2;++side) {
            if (p[d]!=(side ? n-1 : 0)) continue;
            const int ghost=c+(side ? 1 : -1)*stride[d];
            if (peer[2*d+side].empty()) {
                if (method==scheme::weno2) {
                    used.at(ghost)=used.at(ghost-stride[d])=used.at(ghost+stride[d])=true;
                } else keep(ghost);
            }
            if (riemann==solver::hllc_shock) {
                used.at(ghost)=true;
                for (int t=0;t<3;++t) if (t!=d) used.at(ghost-stride[t])=used.at(ghost+stride[t])=true;
            }
        }
    }
    for (auto& field:u) for (int c=0;c<geo::H_N3;++c)
        if (!used[c]) field[c]=std::numeric_limits<double>::signaling_NaN();
    const auto after=unitiger_reconstruction::weno_stage_flux<3,n,phys,BW>(
        method,riemann,u,exchanged,x,.125,nullptr,nullptr,simd,energy,true,peer);
    near(after.a,before.a);
    for (int d=0;d<3;++d) for (int c:geo::midpoint_faces()[d])
        for (int f=0;f<nf;++f) near(exchanged[d][f][c],baseline[d][f][c]);
}
}

int main() {
    for (int eos=0;eos<3;++eos) {
        phys::set_degenerate_eos(eos==1 ? .15 : 0.,1.);
        phys::set_ideal_plus_rad_eos(eos==2 ? 1. : 0.,eos==2 ? .3 : 0.,1e-12,50,false,1e-20);
        phys::set_mu({1.,4.,12.,16.,20.},{1.,2.,6.,8.,10.});
        for (scheme method:{scheme::weno1,scheme::weno2,scheme::weno3,scheme::weno4})
            for (solver riemann:{solver::hllc,solver::hllc_shock,solver::legacy})
                for (int mask:{0x3f,0x19}) {
                    const auto check_width=[&](int width,unitiger_reconstruction::hllc_layout layout) {
                        const auto simd=unitiger_reconstruction::resolve_simd(method,width,layout);
                        try {
                            if (method==scheme::weno1) check<1>(method,riemann,simd,mask);
                            else if (method==scheme::weno4) check<3>(method,riemann,simd,mask);
                            else check<2>(method,riemann,simd,mask);
                        } catch (const std::exception& ex) {
                            throw std::runtime_error(std::string(unitiger_reconstruction::name(method))+" "+
                                unitiger_riemann::name(riemann)+" EOS "+std::to_string(eos)+" mask "+
                                std::to_string(mask)+" width "+std::to_string(width)+": "+ex.what());
                        }
                    };
                    using layout=unitiger_reconstruction::hllc_layout;
                    check_width(0,layout::automatic);
                    if ((method==scheme::weno3 || method==scheme::weno4) && riemann!=solver::legacy) {
                        check_width(4,layout::face4);
                        check_width(8,layout::faces);
                    }
                }
    }
}
