// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/grid.hpp"
#include "octotiger/unitiger/cweno3.hpp"
#include "octotiger/unitiger/riemann.hpp"
#include <hpx/hpx_init.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
constexpr double gamma_gas = 1.4, pressure = 0.7, rho = 1.25, omega = 0.8;
constexpr double dx = 0.125;
constexpr std::array<double,3> origin{-0.5, 0.25, -0.75}, velocity{0.45, -0.35, 0.1};

void near(double actual, double expected, const char* quantity) {
    if (!(std::abs(actual-expected) <= 2e-12*std::max(1.0,std::abs(expected))))
        throw std::runtime_error(std::string(quantity)+" mismatch: got "+std::to_string(actual)+
                                 ", expected "+std::to_string(expected));
}

double frame_speed(int dim, const std::array<double,3>& x) {
    return dim == 0 ? -omega*x[1] : dim == 1 ? omega*x[0] : 0.0;
}

void check_block(const std::string& scheme, bool shock) {
    constexpr int species = 3;
    auto& o = opts();
    o.n_species = species;
    o.n_fields = spc_i+species;
    o.gravity = true;
    o.radiation = false;
    o.eos = IDEAL;
    o.hydro_reconstruction = scheme;
    o.hydro_riemann = shock ? "hllc-shock" : "hllc";
    o.dual_energy_sw1 = 1e-3;
    o.dual_energy_sw2 = 1e-2;
    physics<3>::set_n_species(species);
    physics<3>::update_n_field();
    grid::set_fgamma(gamma_gas);
    grid::set_omega(omega,false);
    grid::static_init();

    // Constant conserved fields make the rotating-frame flux affine in x.
    // A 2 x 2 area average therefore equals its value at the coarse face center.
    grid block(dx,origin);
    double kinetic = 0;
    for (double v : velocity) kinetic += 0.5*rho*v*v;
    const std::array<double,spc_i+species> state{rho, pressure/(gamma_gas-1)+kinetic, 0.8, -1e100*rho,
        rho*velocity[0],rho*velocity[1],rho*velocity[2], 0.125,-0.25,0.375, 0.25,0.375,0.625};
    for (int f = 0; f < o.n_fields; ++f) {
        auto& values = block.get_field(f);
        std::fill(values.begin(),values.end(),state[f]);
    }
    const auto ts = block.compute_fluxes();
    const double sound = std::sqrt(gamma_gas*pressure/rho);
    const double inset = scheme == "weno1" || scheme == "weno2" ? 0.5 : 0.5-0.5/std::sqrt(3.0);
    double max_speed = 0;
    for (int dim = 0; dim < 3; ++dim) {
        for (double offset : {inset, INX-inset}) {
            const std::array<double,3> x{origin[0]+dx*offset,origin[1]+dx*offset,origin[2]+dx*offset};
            max_speed = std::max(max_speed,std::abs(velocity[dim]-frame_speed(dim,x))+sound);
        }
        for (int n = 0; n <= INX; ++n) {
            std::array<integer,3> lo{0,0,0}, hi{INX,INX,INX};
            lo[dim] = n;
            hi[dim] = n+1;
            const auto restricted = block.get_flux_restrict(lo,hi,geo::dimension(dim));
            // Production restriction stores a tangential plane for each field.
            const int coarse_faces = (INX/2)*(INX/2);
            int face = 0;
            for (int i = lo[0]; i < hi[0]; i += 2) for (int j = lo[1]; j < hi[1]; j += 2)
                for (int k = lo[2]; k < hi[2]; k += 2, ++face) {
                    const std::array<int,3> lower{i,j,k};
                    std::array<double,3> x;
                    for (int d = 0; d < 3; ++d) x[d] = origin[d]+dx*(lower[d]+(d != dim));
                    auto flux = state;
                    for (auto& v : flux) v *= velocity[dim]-frame_speed(dim,x);
                    flux[egas_i] += velocity[dim]*pressure;
                    flux[sx_i+dim] += pressure;
                    for (int d = 0; d < 3; ++d) {
                        const int a = (d+1)%3, b = (d+2)%3;
                        if (b == dim) flux[lx_i+d] += x[a]*pressure;
                        if (a == dim) flux[lx_i+d] -= x[b]*pressure;
                    }
                    for (int f = 0; f < o.n_fields; ++f)
                        near(restricted.at(f*coarse_faces+face),flux[f],"restricted flux");
                }
        }
    }
    near(ts.a,max_speed,"block CFL");
    const std::array<double,3> fastest{ts.x,ts.y,ts.z};
    near(ts.a,std::abs(velocity[ts.dim]-frame_speed(ts.dim,fastest))+sound,"CFL face");
    for (int f = 0; f < o.n_fields; ++f) {
        near(ts.ul.at(f),state[f],"CFL left trace");
        near(ts.ur.at(f),state[f],"CFL right trace");
    }
}

// Translating a planar flow changes its stored orbital angular momentum,
// r cross momentum. Its Euler flux must remain identical throughout each plane.
void check_planar_translation() {
    constexpr std::array<double,3> xmin{-0.5,-1.75,-0.75};
    constexpr double h = 0.375;
    grid::set_omega(0.0,false);
    grid block(h,xmin);
    for (int i = 0; i < H_NX; ++i) {
        const double profile = std::tanh((i-H_BW-INX/2+0.3)/0.85);
        const double density = 1.0-0.3*profile, mx = density*(0.6-0.25*profile*profile);
        for (int j = 0; j < H_NX; ++j) for (int k = 0; k < H_NX; ++k) {
            const int cell = hindex(i,j,k);
            const double y = xmin[1]+(j-H_BW+0.5)*h, z = xmin[2]+(k-H_BW+0.5)*h;
            const std::array<double,13> state{density,1.2-0.3*profile+0.5*mx*mx/density,1.0-0.2*profile,
                0.0,mx,0.0,0.0,0.0,z*mx,-y*mx,0.25*density,0.25*density,0.5*density};
            for (int f = 0; f < opts().n_fields; ++f) block.get_field(f)[cell] = state[f];
        }
    }
    block.compute_fluxes();
    const int n = INX/2;
    const auto flux = block.get_flux_restrict({n,0,0},{n+1,INX,INX},geo::dimension(0));
    const int faces = (INX/2)*(INX/2);
    for (int f : {rho_i,egas_i,tau_i,sx_i,sy_i,sz_i}) {
        const auto first = flux[f*faces];
        for (int i = 1; i < faces; ++i) near(flux[f*faces+i],first,"planar Euler flux");
    }
}

// Outside the lower x boundary both sides of a z compression lie in the
// halo. Only the x faces at k=0 touch that jump; their neighbors at k=1
// belong to the same coarse face and should still resolve the density contact.
void check_transverse_shock() {
    using ph = physics<3>;
    using unitiger_riemann::method;
    constexpr int nf = spc_i+3;
    constexpr double phi = -7.0;
    grid::set_omega(0.0,false);
    grid block(dx,origin);
    for (int i=0; i<H_NX; ++i) for (int j=0; j<H_NX; ++j) for (int k=0; k<H_NX; ++k) {
        const bool left = i < H_BW;
        const bool upper_pressure = left && k < H_BW;
        const double r = left ? 2.0 : 1.0, p = upper_pressure ? 4.0 : 1.0;
        const double vx = 0.25, vz = upper_pressure ? 0.75 : -0.25;
        const double a = left ? 0.25 : 0.375, b = left ? 0.5 : 0.125;
        const std::array<double,nf> state{r,p/(gamma_gas-1)+0.5*r*(vx*vx+vz*vz),r,r*phi,
            r*vx,0.0,r*vz,0.0,0.0,0.0,r*a,r*b,r*(1.0-a-b)};
        const int cell = hindex(i,j,k);
        for (int f=0; f<nf; ++f) block.get_field(f)[cell] = state[f];
    }
    block.compute_fluxes();

    // Rebuild both donor polynomials with the single-cell scalar implementation.
    // The known shock position picks a solver independently of production dispatch.
    std::array<const safe_real*,nf> fields;
    for (int f=0; f<nf; ++f) fields[f] = block.get_field(f).data();
    const std::array<int,3> strides{H_DNX,H_DNY,1};
    for (int first_k=0; first_k<INX; first_k+=2) {
        const auto restricted = block.get_flux_restrict({0,0,first_k},{1,2,first_k+2},geo::dimension(0));
        std::array<double,nf> expected{};
        for (int j=0; j<2; ++j) for (int k=first_k; k<first_k+2; ++k) {
            const int cell = hindex(H_BW,H_BW+j,H_BW+k);
            std::array<std::array<std::vector<double>,4>,2> traces;
            for (int donor=0; donor<2; ++donor) {
                for (auto& trace : traces[donor]) trace.reserve(nf);
                unitiger_weno::reconstruct_cell<3,ph>(fields,cell-(1-donor)*H_DNX,strides,dx,
                    [&](int axis, int side, int q, int, double v) {
                        if (axis==0 && side==1-donor) traces[donor][q].push_back(v);
                    });
            }
            for (int q=0; q<4; ++q) {
                const std::array<double,3> point{origin[0],
                    origin[1]+dx*(j+0.5+unitiger_weno::gauss_coordinate<3>(0,0,q,1)),
                    origin[2]+dx*(k+0.5+unitiger_weno::gauss_coordinate<3>(0,0,q,2))};
                std::array<double,nf> flux;
#ifndef NDEBUG
                flux.fill(std::numeric_limits<double>::signaling_NaN());
#endif
                double sl,sr;
                const auto used = k==0 ?
                    unitiger_riemann::face_flux<3,ph,decltype(flux),method::hll>(
                        traces[0][q],traces[1][q],0,point,0.0,flux,sl,sr) :
                    unitiger_riemann::face_flux<3,ph>(traces[0][q],traces[1][q],0,point,0.0,flux,sl,sr);
                if (used!=(k==0 ? method::hll : method::hllc))
                    throw std::runtime_error("Unexpected Riemann fallback in the AMR shock fixture");
                // Standalone Unitiger includes the potential flux; production
                // evolves it separately through reflux. The mass flux is nonzero.
                flux[egas_i] -= flux[pot_i];
                for (int f=0; f<nf; ++f) expected[f] += flux[f]/16;
            }
        }
        for (int f=0; f<nf; ++f) near(restricted.at(f),expected[f],"restricted shock flux");
        near(restricted[rho_i],restricted[spc_i]+restricted[spc_i+1]+restricted[spc_i+2],"species mass flux");
    }
}
} // namespace

int hpx_main(hpx::program_options::variables_map& args) {
    const bool shock = args.count("check-shock") != 0;
    check_block(shock ? "weno3" : args["scheme"].as<std::string>(),shock);
    if (shock) check_transverse_shock();
    else check_planar_translation();
    return hpx::finalize();
}

int main(int argc, char** argv) {
    hpx::program_options::options_description commands("AMR WENO block flux");
    commands.add_options()
        ("scheme",hpx::program_options::value<std::string>()->default_value("weno4"))
        ("check-shock","Check transverse HLL selection on a CWENO3 block boundary");
    hpx::init_params params;
    params.desc_cmdline = commands;
    params.cfg = {"hpx.os_threads=1"};
    return hpx::init(argc,argv,params);
}
