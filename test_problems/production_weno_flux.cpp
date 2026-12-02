// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/grid.hpp"
#include "octotiger/unitiger/time_integrator.hpp"
#include <cfenv>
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
    auto block_owner = grid::make(dx,origin);
    auto& block = *block_owner;
    const int width = block.ghost_width(), pitch = block.hydro_pitch();
    const int required = scheme == "weno1" ? 1 : scheme == "weno4" ? 3 : 2;
    if (width!=required || pitch!=INX+2*required ||
            block.get_field(rho_i).size()!=std::size_t(pitch)*pitch*pitch)
        throw std::runtime_error("WENO block allocated the wrong ghost width");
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
    // Both the specific potential and the rotating-frame mass flux vary
    // linearly in y across each x-face. Their product is quadratic.
    auto& potential = block.get_field(pot_i);
    constexpr double slope = 2.4, offset = -3.8;
    for (int i = 0; i < pitch; ++i) for (int j = 0; j < pitch; ++j) for (int k = 0; k < pitch; ++k) {
        const double y = origin[1]+dx*(j-width+0.5);
        potential[block.hydro_index(i,j,k)] = rho*(offset+slope*y);
    }
    block.compute_fluxes();
    const int n = INX/2;
    const auto face_flux = block.get_flux_restrict({n,0,0},{n+1,INX,INX},geo::dimension(0));
    const int faces = (INX/2)*(INX/2);
    // Restriction averages four fine faces. Their mean squared y-offset
    // is dx²/4, plus the within-face Gauss variance dx²/12 for CWENO.
    const bool gauss = scheme == "weno3" || scheme == "weno4";
    const double variance = dx*dx*(gauss ? 1.0/3.0 : 0.25);
    for (int j=0; j<INX; j+=2) for (int k=0; k<INX; k+=2) {
        const double y = origin[1]+dx*(j+1);
        const double expected = rho*((offset+slope*y)*(velocity[0]+omega*y)+slope*omega*variance);
        near(face_flux[pot_i*faces+(j/2)*(INX/2)+k/2],expected,"quadrature of mass times potential");
    }
}

// Translating a planar flow changes its stored orbital angular momentum,
// r cross momentum. Its Euler flux must remain identical throughout each plane.
void check_planar_translation() {
    constexpr std::array<double,3> xmin{-0.5,-1.75,-0.75};
    constexpr double h = 0.375;
    grid::set_omega(0.0,false);
    auto block_owner = grid::make(h,xmin);
    auto& block = *block_owner;
    const int width = block.ghost_width(), pitch = block.hydro_pitch();
    for (int i = 0; i < pitch; ++i) {
        const double profile = std::tanh((i-width-INX/2+0.3)/0.85);
        const double density = 1.0-0.3*profile, mx = density*(0.6-0.25*profile*profile);
        for (int j = 0; j < pitch; ++j) for (int k = 0; k < pitch; ++k) {
            const int cell = block.hydro_index(i,j,k);
            const double y = xmin[1]+(j-width+0.5)*h, z = xmin[2]+(k-width+0.5)*h;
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

// The production transfer sends final conserved child averages. Verify a
// complete regrid/restrict cycle and a partial request for the same donor.
void check_prolongation(const std::string& scheme) {
    const int nf = opts().n_fields;
    auto coarse_owner = grid::make(dx,origin), fine_owner = grid::make(0.5*dx,origin);
    auto& coarse = *coarse_owner;
    auto& fine = *fine_owner;
    const int width = coarse.ghost_width(), pitch = coarse.hydro_pitch();
    for (int i = 0; i < pitch; ++i) for (int j = 0; j < pitch; ++j) for (int k = 0; k < pitch; ++k) {
        const int cell = coarse.hydro_index(i,j,k);
        const double x = (i-width)*dx,y = (j-width)*dx,z = (k-width)*dx;
        const double density = 1.5 + 0.1*x-0.05*y+0.08*z;
        const double u = 0.125, v = -0.25, w = 0.5;
        const std::array<double,13> q{density,2.1+0.5*density*(u*u+v*v+w*w),
            0.9,0.03*density,density*u,density*v,density*w,
            0.2+(y*w-z*v)*density,0.1+(z*u-x*w)*density,0.3+(x*v-y*u)*density,
            0.375*density,0.125*density,0.5*density};
        for (int f = 0; f < nf; ++f) coarse.get_field(f)[cell] = q[f];
    }
    const std::array<integer,3> lo{2*width,2*width,2*width}, hi{lo[0]+INX,lo[1]+INX,lo[2]+INX};
    const auto octant = coarse.get_prolong(lo,hi);
    fine.set_prolong(octant,std::vector<real>(nf,0.0));
    const auto restricted = fine.get_restrict();
    const int cn = INX/2, nc = cn*cn*cn;
    for (int i = 0; i < cn; ++i) for (int j = 0; j < cn; ++j) for (int k = 0; k < cn; ++k) {
        const int cell = coarse.hydro_index(i+width,j+width,k+width);
        for (int f = 0; f < nf; ++f) near(restricted[f*nc+(i*cn+j)*cn+k],
            coarse.get_field(f)[cell],"restricted prolonged child family");
    }
    for (int i = 0; i < INX; ++i) for (int j = 0; j < INX; ++j) for (int k = 0; k < INX; ++k) {
        const int child = coarse.hydro_index(width+i,width+j,width+k), p = coarse.hydro_index(width+i/2,width+j/2,width+k/2);
        const double rho = fine.get_field(rho_i)[child];
        double m2 = 0, species = 0;
        for (int d = 0; d < 3; ++d) m2 += std::pow(fine.get_field(sx_i+d)[child],2);
        for (int f = spc_i; f < nf; ++f) species += fine.get_field(f)[child];
        if (!(rho > 0 && fine.get_field(egas_i)[child]-0.5*m2/rho > 0))
            throw std::runtime_error("inadmissible child");
        near(species,rho,"child species sum");
        const double departure = scheme == "weno1" ? 0.0 :
            dx*0.25*(0.1*(2*(i%2)-1)-0.05*(2*(j%2)-1)+0.08*(2*(k%2)-1));
        near(rho,coarse.get_field(rho_i)[p]+departure,"affine child density");
    }
    const std::array<integer,3> l{lo[0]+1,lo[1]+2,lo[2]+1}, h{l[0]+1,l[1]+1,l[2]+1};
    const auto one = coarse.get_prolong(l,h);
    for (int f = 0; f < nf; ++f) near(one.at(f),fine.get_field(f)[fine.hydro_index(width+1,width+2,width+1)],"partial sibling");
}

// The face and child slopes must both select the smaller of the two
// one-sided primitive differences, even when their magnitudes differ.
void check_minmod_contact() {
    grid::set_omega(0.0,false);
    auto block = grid::make(dx,origin);
    const int width = block->ghost_width(), pitch = block->hydro_pitch();
    for (int i=0; i<pitch; ++i) for (int j=0; j<pitch; ++j) for (int k=0; k<pitch; ++k) {
        const double density = i<width+2 ? 1.0 : i==width+2 ? 2.0 : 4.0;
        const int cell = block->hydro_index(i,j,k);
        const std::array<double,13> state{density,1.0/(gamma_gas-1.0)+density/8,1.0,0.0,
            density/2,0.0,0.0,0.0,0.0,0.0,density,0.0,0.0};
        for (int f=0; f<opts().n_fields; ++f) block->get_field(f)[cell] = state[f];
    }
    block->compute_fluxes();
    const auto flux = block->get_flux_restrict({3,0,0},{4,2,2},geo::dimension(0));
    near(flux[rho_i],1.25,"two-argument minmod face density flux");
    std::array<double,8*13> children;
    block->get_weno_family(block->hydro_index(width+2,width,width),children.data());
    for (int s=0; s<8; ++s) near(children[8*rho_i+s],(s&1) ? 2.25 : 1.75,"two-argument minmod child density");
}

void check_reflecting_wall() {
    grid::set_omega(omega,false);
    opts().reflect_bc = true;
    opts().problem = SOD;
    auto block_owner = grid::make(dx,origin);
    auto& block = *block_owner;
    const int width = block.ghost_width(), pitch = block.hydro_pitch();
    for (auto face : geo::face::full_set()) {
        const int normal = face.get_dimension();
        const bool high = face.get_side() == geo::PLUS;
        // Inspect the outermost allocated layer on each orientation.
        std::array<int,3> in{width+2,width+2,width+2}, out=in;
        in[normal] = high ? INX : 2*width-1;
        out[normal] = high ? pitch-1 : 0;
        const int src=block.hydro_index(in[0],in[1],in[2]), dst=block.hydro_index(out[0],out[1],out[2]);
        std::array<double,3> x0,x;
        for (int d=0;d<3;++d) {
            x0[d]=origin[d]+(in[d]-width+0.5)*dx;
            x[d]=origin[d]+(out[d]-width+0.5)*dx;
        }
        auto m=velocity;
        double ke=0;
        for (int d=0;d<3;++d) { m[d]*=rho; ke+=0.5*m[d]*m[d]/rho; }
        for (int f=0;f<opts().n_fields;++f)
            std::fill(block.get_field(f).begin(),block.get_field(f).end(),0.0);
        std::fill(block.get_field(rho_i).begin(),block.get_field(rho_i).end(),rho);
        block.get_field(egas_i)[src]=pressure/(gamma_gas-1)+ke;
        for (int d=0;d<3;++d) {
            const int a=(d+1)%3,b=(d+2)%3;
            block.get_field(sx_i+d)[src]=m[d];
            block.get_field(lx_i+d)[src]=0.25*(d+1)+x0[a]*m[b]-x0[b]*m[a];
        }
        block.set_physical_boundaries(face,0.25);
        m[normal]=2*rho*frame_speed(normal,x)-m[normal];
        ke=0;
        for (int d=0;d<3;++d) {
            const int a=(d+1)%3,b=(d+2)%3;
            ke+=0.5*m[d]*m[d]/rho;
            near(block.get_field(sx_i+d)[dst],m[d],"moving-wall momentum");
            near(block.get_field(lx_i+d)[dst]-x[a]*m[b]+x[b]*m[a],
                 (d==normal ? 1 : -1)*0.25*(d+1),"reflecting intrinsic angular parity");
        }
        near((gamma_gas-1)*(block.get_field(egas_i)[dst]-ke),pressure,"moving-wall pressure");
    }
}

// Poison the full halo of a single block with six physical faces. Edges
// and corners must read the preceding face extension, never an unfilled slot.
void check_physical_intersections(const std::string& scheme) {
    grid::set_omega(0.0,false);
    opts().reflect_bc = true;
    opts().problem = SOD;
    auto block = grid::make(dx,origin);
    const int width=block->ghost_width(), pitch=block->hydro_pitch();
    const int nf=opts().n_fields;
    for (int f=0; f<nf; ++f)
        std::fill(block->get_field(f).begin(),block->get_field(f).end(),std::numeric_limits<double>::quiet_NaN());
    for (int i=width; i<width+INX; ++i) for (int j=width; j<width+INX; ++j) for (int k=width; k<width+INX; ++k) {
        const int cell=block->hydro_index(i,j,k);
        const std::array<int,3> c{i,j,k};
        const double density=1.0+0.01*i+0.02*j+0.03*k;
        std::array<double,3> x;
        double kinetic=0;
        for (int d=0; d<3; ++d) {
            x[d]=origin[d]+(c[d]-width+0.5)*dx;
            kinetic+=0.5*density*velocity[d]*velocity[d];
            block->get_field(sx_i+d)[cell]=density*velocity[d];
        }
        block->get_field(rho_i)[cell]=density;
        block->get_field(egas_i)[cell]=pressure/(gamma_gas-1.0)+kinetic;
        block->get_field(tau_i)[cell]=1.0;
        block->get_field(pot_i)[cell]=0.0;
        for (int f=spc_i; f<nf; ++f) block->get_field(f)[cell]=density/(nf-spc_i);
        for (int d=0; d<3; ++d) {
            const int a=(d+1)%3,b=(d+2)%3;
            block->get_field(lx_i+d)[cell]=(d+1)+density*(x[a]*velocity[b]-x[b]*velocity[a]);
        }
    }
    for (const auto face : geo::face::full_set()) block->set_physical_boundaries(face,0.0,63);
    for (int i=0; i<pitch; ++i) for (int j=0; j<pitch; ++j) for (int k=0; k<pitch; ++k) {
        const std::array<int,3> c{i,j,k};
        std::array<int,3> parity,source;
        std::array<double,3> x;
        int outside=0,depth=0;
        for (int d=0; d<3; ++d) {
            const int distance=std::max({0,width-c[d],c[d]-(width+INX-1)});
            parity[d]=distance ? -1 : 1;
            outside+=distance!=0;
            depth+=distance;
            source[d]=c[d]<width ? 2*width-1-c[d] : c[d]>=width+INX ? 2*(width+INX)-1-c[d] : c[d];
            x[d]=origin[d]+(c[d]-width+0.5)*dx;
        }
        if (!outside) continue;
        const int cell=block->hydro_index(i,j,k);
        const bool gauss=scheme=="weno3" || scheme=="weno4";
        const bool shock=opts().hydro_riemann=="hllc-shock" && outside==2 && depth==2;
        if (outside>1 && !shock && (!gauss || depth>outside+1)) {
            if (!std::isnan(block->get_field(rho_i)[cell])) throw std::runtime_error("Unused physical ghost was overwritten");
            continue;
        }
        const double density=1.0+0.01*source[0]+0.02*source[1]+0.03*source[2];
        near(block->get_field(rho_i)[cell],density,"mirrored donor");
        const int determinant=parity[0]*parity[1]*parity[2];
        for (int d=0; d<3; ++d) {
            const int a=(d+1)%3,b=(d+2)%3;
            near(block->get_field(sx_i+d)[cell],density*velocity[d]*parity[d],"intersection momentum");
            const double orbital=density*(x[a]*velocity[b]*parity[b]-x[b]*velocity[a]*parity[a]);
            near(block->get_field(lx_i+d)[cell]-orbital,(d+1)*determinant*parity[d],"intersection intrinsic angular momentum");
        }
    }
}

void check_legacy_unexchanged_ring() {
    opts().hydro_reconstruction="legacy";
    const auto analytic=[](real,real,real,real) {
        std::vector<real> state(opts().n_fields,0.0);
        state[rho_i]=state[spc_i]=state[egas_i]=state[tau_i]=1.0;
        for (int d=0; d<3; ++d) state[lx_i+d]=d+1.0;
        return state;
    };
    auto blank=grid::make(dx,origin), initialized=grid::make(analytic,dx,origin);
    const int n=blank->hydro_pitch();
    for (int i=0; i<n; ++i) for (int j=0; j<n; ++j) for (int k=0; k<n; ++k) {
        if (i!=0 && j!=0 && k!=0 && i!=n-1 && j!=n-1 && k!=n-1) continue;
        const int cell=blank->hydro_index(i,j,k);
        for (int d=0; d<3; ++d) {
            near(blank->get_field(lx_i+d)[cell],0.0,"legacy unexchanged angular ring");
            near(initialized->get_field(lx_i+d)[cell],d+1.0,"legacy analytic angular ring");
        }
    }
    const int bw=initialized->ghost_width();
    for (int i=0; i<n; ++i) for (int j=0; j<n; ++j) for (int k=0; k<n; ++k) {
        if (i>=bw && i<n-bw && j>=bw && j<n-bw && k>=bw && k<n-bw) continue;
        for (int f=0; f<opts().n_fields; ++f)
            initialized->get_field(f)[initialized->hydro_index(i,j,k)]=std::numeric_limits<double>::signaling_NaN();
    }
    opts().problem=SOD;
    opts().reflect_bc=false;
    opts().inflow_bc=false;
    std::feclearexcept(FE_INVALID);
    for (auto face : geo::face::full_set()) initialized->set_physical_boundaries(face,0.0,63);
    if (std::fetestexcept(FE_INVALID)) throw std::runtime_error("Legacy wall read an unfilled physical ghost");
    for (const auto rho : initialized->get_field(rho_i)) near(rho,1.0,"legacy physical intersection");
}

void check_time_dependent_inflow() {
    using namespace unitiger_time;
    opts().reflect_bc=false;
    opts().inflow_bc=true;
    opts().problem=AMR_ADVECTION;
    constexpr double h=0.01, dt=0.08, begin=0.01;
    const std::array<double,3> xmin{-0.435,-0.015,-0.045};
    auto block=grid::make(h,xmin);
    const int width=block->ghost_width(), cell=block->hydro_index(width-1,width+3,width+3);
    const std::array<double,3> point{xmin[0]-0.5*h,xmin[1]+3.5*h,xmin[2]+3.5*h};
    // Five Gauss points integrate the degree-eight bump and its first moment
    // exactly. The selected cell stays wholly inside the support at every stage.
    constexpr double g[]{-0.906179845938664,-0.538469310105683,0,0.538469310105683,0.906179845938664};
    constexpr double weight[]{0.236926885056189,0.478628670499366,0.568888888888889,0.478628670499366,0.236926885056189};
    constexpr double abscissas[][10]={{0},{0,1},{0,1,0.5},{0,1./6,2./6,3./6,4./6,2./6,3./6,4./6,5./6,1}};
    for (auto method : {integrator::rk1,integrator::rk2,integrator::rk3,integrator::rk4}) {
        for (int stage=0; stage<stages(method); ++stage) {
            const double t=begin+dt*abscissas[static_cast<int>(method)-1][stage];
            block->set_physical_boundaries(geo::face(geo::FXM),begin+dt*coefficients(method,stage).time_fraction,1u);
            double density=0,ly=0,lz=0;
            const auto bump=[](double s){return std::pow(1.0-16.0*s*s,4);};
            for (int i=0;i<5;++i) for (int j=0;j<5;++j) for (int k=0;k<5;++k) {
                const double x=point[0]+0.5*h*g[i],y=point[1]+0.5*h*g[j],z=point[2]+0.5*h*g[k];
                const double rho=1.0+0.2*bump(x+0.4-t)*bump(y)*bump(z);
                const double share=0.125*weight[i]*weight[j]*weight[k]*rho;
                density+=share; ly+=z*share; lz-=y*share;
            }
            near(block->get_field(rho_i)[cell],density,"stage-time inflow density");
            near(block->get_field(sx_i)[cell],density,"stage-time inflow momentum");
            near(block->get_field(ly_i)[cell],ly,"stage-time inflow angular momentum y");
            near(block->get_field(lz_i)[cell],lz,"stage-time inflow angular momentum z");
            const double energy=0.01/(grid::get_fgamma()-1.0)+0.5*density;
            near(block->get_field(egas_i)[cell],energy,"stage-time inflow energy");
            near(amr_advection_inflow_energy(point[0],point[1],point[2],t,h),energy,"stage-time scalar energy");
        }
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
    auto block_owner = grid::make(dx,origin);
    auto& block = *block_owner;
    const int width = block.ghost_width(), pitch = block.hydro_pitch();
    for (int i=0; i<pitch; ++i) for (int j=0; j<pitch; ++j) for (int k=0; k<pitch; ++k) {
        const bool left = i < width;
        const bool upper_pressure = left && k < width;
        const double r = left ? 2.0 : 1.0, p = upper_pressure ? 4.0 : 1.0;
        const double vx = 0.25, vz = upper_pressure ? 0.75 : -0.25;
        const double a = left ? 0.25 : 0.375, b = left ? 0.5 : 0.125;
        const std::array<double,nf> state{r,p/(gamma_gas-1)+0.5*r*(vx*vx+vz*vz),r,r*phi,
            r*vx,0.0,r*vz,0.0,0.0,0.0,r*a,r*b,r*(1.0-a-b)};
        const int cell = block.hydro_index(i,j,k);
        for (int f=0; f<nf; ++f) block.get_field(f)[cell] = state[f];
    }
    block.compute_fluxes();

    // Rebuild both donor polynomials with the single-cell scalar implementation.
    // The known shock position picks a solver independently of production dispatch.
    std::array<const safe_real*,nf> fields;
    for (int f=0; f<nf; ++f) fields[f] = block.get_field(f).data();
    const auto& strides = block.hydro_strides();
    for (int first_k=0; first_k<INX; first_k+=2) {
        const auto restricted = block.get_flux_restrict({0,0,first_k},{1,2,first_k+2},geo::dimension(0));
        std::array<double,nf> expected{};
        for (int j=0; j<2; ++j) for (int k=first_k; k<first_k+2; ++k) {
            const int cell = block.hydro_index(width,width+j,width+k);
            std::array<std::array<std::vector<double>,4>,2> traces;
            for (int donor=0; donor<2; ++donor) {
                for (auto& trace : traces[donor]) trace.reserve(nf);
                unitiger_weno::reconstruct_cell<3,ph>(fields,cell-(1-donor)*strides[0],strides,dx,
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

void check_ipr_floor_source_step() {
    auto& o = opts();
    o.problem = STAR;
    o.eos = IPR;
    o.gravity = false;
    o.driving_rate = o.entropy_driving_rate = 0.;
    o.ipr_eint_floor = 1.;
    o.dt_max = 0.25;
    grid::set_omega(1.,false);
    auto block = grid::make(dx,origin);
    for (int f=0; f<o.n_fields; ++f) {
        auto& v=block->get_field(f);
        std::fill(v.begin(),v.end(),(f==rho_i || f==sx_i) ? 1. : 0.);
    }
    // Unit rotation with unit x momentum gives d(s_y)/dt=-1 and
    // e_internal(h)=e_internal(0)-h²/2 for the forward-Euler source step.
    auto& energy=block->get_field(egas_i);
    for (double total : {1.5,std::nextafter(1.5,2.)}) {
        std::fill(energy.begin(),energy.end(),total);
        block->compute_sources(0.,0.);
        near(block->source_fe_limit(),std::sqrt(2.*o.dt_max*(total-0.5)),
            "IPR source timestep at the atmosphere floor");
    }
}
} // namespace

void check_weno_halo(const std::string& name);

int hpx_main(hpx::program_options::variables_map& args) {
    const bool shock = args.count("check-shock") != 0;
    const auto scheme = shock && args["scheme"].defaulted() ? "weno3" : args["scheme"].as<std::string>();
    check_block(scheme,shock);
    check_weno_halo(scheme);
    if (shock && scheme == "weno3") check_transverse_shock();
    else {
        check_planar_translation();
        check_prolongation(scheme);
        if (scheme == "weno2") check_minmod_contact();
        check_reflecting_wall();
        check_physical_intersections(scheme);
        check_time_dependent_inflow();
        if (scheme=="weno1" && !shock) check_legacy_unexchanged_ring();
        if (scheme=="weno3" && !shock) check_ipr_floor_source_step();
    }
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
