// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/unitiger/unitiger.hpp"
#include "octotiger/unitiger/hydro.hpp"
#include "octotiger/unitiger/physics_impl.hpp"
#include "octotiger/unitiger/reconstruction_flux.hpp"
#include "octotiger/unitiger/cweno4.hpp"
#include "octotiger/unitiger/weno_prolongation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {

using phys = physics<3>;
using state = std::array<double, phys::spc_i + 5>;
using point = std::array<double, 3>;
constexpr std::array<int, 3> stride{9, 3, 1};

void near(const char* label, double value, double reference, double tolerance) {
    if (!(std::abs(value-reference) <= tolerance)) {
        std::fprintf(stderr, "%s: got %.17g, expected %.17g (tol %.3g)\n", label, value, reference, tolerance);
        throw std::runtime_error(label);
    }
}

point face_point(int axis, int side, int point_index) {
    point x;
    int tangential = 0;
    for (int d = 0; d < 3; ++d) {
        if (d == axis) x[d] = side ? 0.5 : -0.5;
        else x[d] = ((point_index >> tangential++) & 1 ? 1 : -1)/(2*std::sqrt(3.0));
    }
    return x;
}

// Poison every off-stencil cell so an accidental extra read reaches the oracle.
template<int Order = 3, class Field>
hydro::state_type stencil(Field field) {
    constexpr int radius = Order == 4 ? 2 : 1;
    constexpr int n = 2*radius + 1;
    hydro::state_type u(phys::field_count());
    for (auto& v : u) v.reserve(n*n*n);
    for (int x=-radius; x<=radius; ++x)
        for (int y=-radius; y<=radius; ++y)
            for (int z=-radius; z<=radius; ++z) {
                const int axes = (x!=0) + (y!=0) + (z!=0);
                const int distance = std::max({std::abs(x), std::abs(y), std::abs(z)});
                const bool used = Order == 3 ? axes != 2 : distance <= 1 || axes == 1;
                state v;
                if (used) v = field(point{double(x), double(y), double(z)});
                else v.fill(std::numeric_limits<double>::quiet_NaN());
                for (std::size_t f=0; f<v.size(); ++f) u[f].push_back(v[f]);
            }
    return u;
}

template<int Order, class Store>
void reconstruct(const hydro::state_type& u, double h, Store store) {
    if constexpr (Order == 4)
        unitiger_weno::reconstruct_cell4<3,phys>(u, 62, std::array<int,3>{25,5,1}, h, store);
    else
        unitiger_weno::reconstruct_cell<3,phys>(u, 13, stride, h, store);
}

state density_only(double rho) {
    state s{};
    s[phys::rho_i] = s[phys::spc_i] = s[phys::tau_i] = rho;
    s[phys::egas_i] = 2.5;
    return s;
}

template<int Order>
double exponential_error(double h, const point& k, bool stationary = false) {
    double center_average = 1.0;
    for (double kd : k) {
        const double half = 0.5*kd*h;
        center_average *= std::sinh(half)/half;
    }
    // A uniform shift sets the target density scale to exactly one without
    // changing differences, nonlinear weights, or errors of the scalar test.
    const double shift = 1.0-center_average;
    auto u = stencil<Order>([&](point r) {
        double exponent = 0.0;
        for (int d=0; d<3; ++d) exponent += k[d]*h*r[d];
        return density_only(center_average*std::exp(exponent) + shift - (stationary ? exponent : 0.0));
    });
    double error = 0.0;
    int count = 0;
    reconstruct<Order>(u, h,
        [&](int axis, int side, int n, int f, double value) {
            if (f != phys::rho_i) return;
            point x = face_point(axis, side, n);
            double exponent = 0.0;
            for (int d=0; d<3; ++d) exponent += k[d]*h*x[d];
            if (!std::isfinite(value)) throw std::runtime_error("Nonfinite exponential reconstruction");
            error = std::max(error, std::abs(value-(std::exp(exponent)+shift-(stationary ? exponent : 0.0))));
            ++count;
        });
    if (count != 24) throw std::runtime_error("Expected 24 face Gauss points");
    return error;
}

void check_handoff_table() {
    // Constant velocity, pressure and concentrations reduce the hydro smoothness
    // indicator to density alone.
    constexpr point k{0.7, -0.4, 1.1};
    constexpr point rotated{-1.1, 0.7, -0.4};
    const double expected[] = {6.076e-8, 7.692e-9, 9.676e-10};
    for (int i=0; i<3; ++i) {
        const double h = 1.0/(128 << i);
        const double e = exponential_error<3>(h, k);
        near("15-cell CWENO3 exponential max error", e, expected[i], expected[i]*1e-3);
        near("exponential axis permutation/reflection", exponential_error<3>(h, rotated), e, 3e-15);
    }
    // The 33-cell handoff also gives a scalar profile with zero gradient
    // at the target center, making the smoothness weights particularly sensitive.
    constexpr double fourth[2][3] = {{3.0922e-8, 1.9746e-9, 1.2475e-10},
                                     {6.1180e-9, 4.0217e-10, 2.5751e-11}};
    for (int stationary=0; stationary<=1; ++stationary) for (int i=0; i<3; ++i) {
        const double h = 1.0/(64 << i);
        const double e = exponential_error<4>(h, k, stationary);
        near("33-cell CWENO4 exponential max error", e, fourth[stationary][i],
            fourth[stationary][i]*1e-4 + 5e-16);
        near("CWENO4 exponential axis permutation/reflection", exponential_error<4>(h, rotated, stationary), e, 3e-15);
    }
}

// Independent face states for an asymmetric, non-polynomial 33-cell stencil.
// For this fixture solve the 32-by-19 cell-average least-squares system with
// monomial rows i^a*j^b*k^c, interpolate each octant through its eight corners,
// then evaluate the handoff's nine weighted polynomials directly at each node.
void check_fourth_order_stencil() {
    const auto u = stencil<4>([](point r) {
        const int i = 62 + 25*int(r[0]) + 5*int(r[1]) + int(r[2]);
        const int shape = ((13*i+3)*(i*i+7)) % 31;
        return density_only(1.0 + 0.01*(shape-21));
    });
    constexpr double expected[6][4] = {
        {0.9950340349340089, 0.9944756337948590, 0.9805570296688365, 0.9939315463036839},
        {1.0095954337834723, 1.0081757643372122, 0.9966540646569884, 1.0071326290599327},
        {1.0007443845289705, 1.0144675477571121, 0.9727335501269749, 0.9877732925997146},
        {0.9950361008330028, 1.0078979957540342, 0.9904130419081038, 1.0025568321489404},
        {1.0115331695437859, 1.0158338785302112, 1.0016046621420109, 1.0058380969460305},
        {0.9768612952741146, 0.9826976403992285, 0.9903205633494362, 0.9940549503673516}
    };
    reconstruct<4>(u, 1.0/16, [&](int axis, int side, int q, int f, double value) {
        if (f == phys::rho_i) near("CWENO4 least-squares stencil", value, expected[2*axis+side][q], 2e-14);
    });
}

state affine(point x) {
    const double a=0.04*x[0]+0.05*x[1]-0.06*x[2];
    const double b=-0.03*x[0]+0.07*x[1]+0.09*x[2];
    state s;
    s[phys::rho_i]=1.5+a;
    s[phys::egas_i]=3.0-b;
    s[phys::tau_i]=1.2-0.2*b;
    s[phys::pot_i]=a-b;
    for (int d=0; d<3; ++d) {
        s[phys::sx_i+d]=0.1+d*0.2+x[d]*0.05;
        s[phys::lx_i+d]=-0.1+d*0.3-x[d]*0.04;
    }
    for (int j=0; j<5; ++j) s[phys::spc_i+j]=s[phys::rho_i]/5+(j-2)*b*0.08;
    return s;
}

template<int Order>
void check_frozen_jacobian() {
    // All conserved fields are affine, but velocities, pressure, and tracer
    // concentrations are nonlinear. Freezing the same Jacobian and inverse
    // must recover every affine conserved field exactly at every face point.
    const auto u = stencil<Order>(affine);
    int count=0;
    reconstruct<Order>(u, 0.1,
        [&](int axis, int side, int n, int f, double value) {
            near("frozen-J affine conserved field", value, affine(face_point(axis,side,n))[f], 5e-14);
            ++count;
        });
    if (count != 24*phys::field_count()) throw std::runtime_error("Incomplete face states");
}

// Independently integrate the tensor basis over each child using two-point
// Gauss quadrature. A single polynomial exercises all pure and mixed modes.
void check_child_moments() {
    namespace detail = unitiger_weno::detail;
    using L = detail::cubic_layout<3>;
    std::array<double,L::modes> q;
    for (int k=0;k<L::modes;++k) q[k]=(k%2 ? -1.0 : 1.0)*(k+1)/17;
    detail::polynomial<3> quadratic;
    for (int k=0;k<6;++k) quadratic[k]=q[k];
    for (int a=0;a<3;++a) for (int b=a+1;b<3;++b)
        quadratic[detail::mixed<3>(a,b)] = q[L::pair(a,b)];
    const auto integral = [&](int child,bool cubic) {
        double sum = 0;
        for (int g=0;g<8;++g) {
            std::array<double,3> x;
            for (int d=0;d<3;++d) x[d]=((child>>d)&1 ? 0.25 : -0.25)
                    + ((g>>d)&1 ? 1 : -1)/(4*std::sqrt(3.0));
            double value=0;
            for (int d=0;d<3;++d) {
                value+=q[d]*x[d]+q[3+d]*(x[d]*x[d]-1.0/12);
                if (cubic) value+=q[6+d]*x[d]*(x[d]*x[d]-0.25);
                for (int e=d+1;e<3;++e) value+=q[L::pair(d,e)]*x[d]*x[e];
                if (cubic) for (int e=0;e<3;++e) if (e!=d)
                    value+=q[L::square_linear(d,e)]*(x[d]*x[d]-1.0/12)*x[e];
            }
            if (cubic) value+=q[L::modes-1]*x[0]*x[1]*x[2];
            sum+=value/8;
        }
        return sum;
    };
    detail::quadratic_child_differences<3>(quadratic, {1.0,{0.0,0.0,0.0}},
        [&](int s,double value){near("quadratic child integral",value,integral(s,false),2e-15);});
    detail::cubic_child_differences<3>(q,
        [&](int s,double value){near("cubic child integral",value,integral(s,true),2e-15);});
}

void check_smooth_child_convergence() {
    using namespace unitiger_reconstruction;
    constexpr std::array<double,3> wave{1,0.7,-0.4};
    const auto average = [&](double h, const std::array<double,3>& center) {
        double value=1;
        for (int d=0;d<3;++d) {
            const double z=0.5*h*wave[d];
            value*=std::exp(wave[d]*center[d])*std::sinh(z)/z;
        }
        return value;
    };
    for (auto scheme : {scheme::weno1,scheme::weno2,scheme::weno3,scheme::weno4}) {
        const int order = name(scheme)[4]-'0';
        double prior=0, rate=0;
        for (double h : {0.2,0.1,0.05,0.025}) {
            hydro::state_type u(phys::spc_i+5,hydro::field_type(125,0.0));
            for (int i=0;i<5;++i) for (int j=0;j<5;++j) for (int k=0;k<5;++k) {
                const int p=i*25+j*5+k;
                const double rho=average(h,{(i-2)*h,(j-2)*h,(k-2)*h});
                u[phys::rho_i][p]=rho; u[phys::egas_i][p]=2.5; u[phys::tau_i][p]=1;
                u[phys::spc_i][p]=0.75*rho; u[phys::spc_i+1][p]=0.25*rho;
            }
            std::array<double,(phys::spc_i+5)*8> out;
            prolong_family(scheme,u,62,{25,5,1},h,{0.0,0.0,0.0},out.data());
            double error=0, mean=0;
            for (int s=0;s<8;++s) {
                std::array<double,3> center;
                for (int d=0;d<3;++d) center[d]=s&(1<<d) ? h/4 : -h/4;
                error=std::max(error,std::abs(out[s]-average(0.5*h,center)));
                mean+=out[s]/8;
                if (phys::IPR_RC_!=0.) {
                    const auto value=[&](int f){ return out[8*f+s]; };
                    const double t=value(phys::tau_i);
                    double gas=0.;
                    for (int f=phys::spc_i; f<phys::field_count(); ++f)
                        gas+=phys::IPR_IC_*value(f)/phys::mu_[f-phys::spc_i];
                    const double rebuilt=gas*t/(phys::fgamma_-1.)+phys::IPR_RC_*t*t*t*t;
                    near("IPR child temperature",rebuilt,value(phys::egas_i),1.e-13);
                }
            }
            near("parent mean",mean,u[phys::rho_i][62],3e-15);
            if (prior) rate=std::log2(prior/error);
            prior=error;
        }
        if (!(rate>order-0.2)) throw std::runtime_error(std::string(name(scheme))+
            " smooth child-average order "+std::to_string(rate));
    }
}

void check_zero_mean_quadratic() {
    constexpr double a=0.07, h=0.2;
    const auto u = stencil([&](point r) {
        return density_only(1+a*(r[0]*r[0] + r[1]*r[1] + r[2]*r[2]));
    });
    // Q_c = 2a sum(xi_d^2-1/12). The symmetry-related octant planes
    // cancel and each Gauss point has sum(xi_d^2-1/12) = 1/6.
    const double central = 0.5/std::pow(h+52*a*a, 2);
    const double planes = 0.5/std::pow(h+3*a*a, 2);
    const double expected = 1+a*central/(3*(central+planes));
    unitiger_weno::reconstruct_cell<3,phys>(u, 13, stride, h,
        [&](int, int, int, int f, double value) {
            if (f==phys::rho_i) near("zero target mean and quadratic indicator", value, expected, 2e-14);
        });
}

void check_sharp_shear() {
    constexpr double thermal=1e-8;
    const auto u = stencil([&](point r) {
        state s{};
        s[phys::rho_i] = s[phys::spc_i] = 1.0;
        s[phys::sx_i] = r[0];
        s[phys::egas_i] = thermal+0.5*r[0]*r[0];
        s[phys::tau_i] = std::pow(thermal,1.0/phys::fgamma_);
        return s;
    });
    std::array<state,24> traces;
    for (auto& q : traces) q.fill(std::numeric_limits<double>::quiet_NaN());
    unitiger_weno::reconstruct_cell<3,phys>(u, 13, stride, 0.1,
        [&](int axis, int side, int q, int f, double value) {
            traces[(axis*2+side)*4+q][f]=value;
        });
    for (const state& q : traces) {
        const double rho=q[phys::rho_i];
        double kinetic=0.0, species=0.0;
        for (int d=0; d<3; ++d) kinetic+=0.5*q[phys::sx_i+d]*q[phys::sx_i+d]/rho;
        if (!(rho>0.0 && q[phys::egas_i]>kinetic && q[phys::tau_i]>=0.0))
            throw std::runtime_error("Nonphysical sharp-shear Gauss state");
        for (std::size_t f=phys::spc_i; f<q.size(); ++f) {
            if (!(q[f]>=0.0)) throw std::runtime_error("Negative sharp-shear species");
            species+=q[f];
        }
        near("sum of reconstructed species", species, rho, 1e-14);
    }
}

// Compare eight donors to two four-cell batches and independent single cells. The two-cell halo in every direction covers the CWENO4 stencil.
void check_packed_donors() {
    using unitiger_reconstruction::scheme;
    constexpr int nf=phys::spc_i+5;
    constexpr int trace_size=6*nf*4;
    constexpr std::array<int,3> strides{60,12,1};
    constexpr int first=2*strides[0]+2*strides[1]+2;
    enum class fixture { smooth, dual_low, dual_high, positivity, cold_gradient, cold_mixed, cold_surface };
    for (auto kind : {fixture::smooth, fixture::dual_low, fixture::dual_high, fixture::positivity,
            fixture::cold_gradient, fixture::cold_mixed, fixture::cold_surface}) {
        const bool cold_profile=kind==fixture::cold_gradient || kind==fixture::cold_mixed || kind==fixture::cold_surface;
        if (cold_profile && phys::A_==0.) continue;
        hydro::state_type u(nf);
        for (auto& field : u) field.reserve(5*5*12);
        for (int x=-2; x<=2; ++x) for (int y=-2; y<=2; ++y) for (int z=-2; z<=9; ++z) {
            // Nonlinear, asymmetric data distinguishes lanes, axes and all Gauss signs.
            state v=affine({0.3*x+0.04*y*z, 0.22*y+0.031*z*z, 0.3*z+0.06*x*y});
            if (x==0 && y==0 && ((kind==fixture::dual_low && z==1) || (kind==fixture::dual_high && z==6))) {
                // Exercise a single entropy-pressure donor in either four-lane half.
                const double rho=v[phys::rho_i];
                v[phys::sx_i]=128*rho;
                v[phys::sx_i+1]=v[phys::sx_i+2]=0.0;
                v[phys::egas_i]=0.5*128*128*rho+0.3;
            }
            if (kind==fixture::positivity) {
                // The target-cell thermal energy is tiny compared to the shear
                // in its neighbours. The second species vanishes in some lanes.
                constexpr double thermal=1e-8;
                const double velocity=x*(1.0+0.07*z);
                v=density_only(1.0);
                v[phys::sx_i]=velocity;
                const double cold=phys::A_!=0. ? unitiger_eos::cold_curve<phys>(1.).e : 0.;
                v[phys::egas_i]=0.5*velocity*velocity+cold+thermal;
                v[phys::tau_i]=std::pow(thermal,1.0/phys::fgamma_);
                v[phys::spc_i+1]=0.07*std::max(0,z-1);
                v[phys::spc_i]-=v[phys::spc_i+1];
            }
            if (cold_profile) {
                const double rho=1.+.02*x+.03*y+.04*z;
                v=density_only(rho);
                v[phys::tau_i]=0.;
                v[phys::sx_i]=.125*rho;
                v[phys::egas_i]=unitiger_eos::cold_curve<phys>(rho).e+.5*.125*.125*rho;
                if (kind==fixture::cold_mixed) {
                    if ((z&1)!=0) v[phys::egas_i]+=.2;
                    // A one-sided positive species jump touches the zero
                    // species in donor 4, so its polynomial must be limited.
                    v[phys::spc_i+1]=z>4 ? .1 : 0.;
                    v[phys::spc_i]-=v[phys::spc_i+1];
                }
            }
            if (kind==fixture::cold_surface) {
                const double rho=std::max(1.e-10,.02*(4.-z-.4*x-.3*y));
                v=density_only(rho);
                v[phys::pot_i]=rho*(2.+.025*x-.01*y+.03*z);
                v[phys::tau_i]=rho*(.008+.0004*z);
                v[phys::egas_i]=unitiger_eos::cold_curve<phys>(rho).e;
                for (int d=0; d<3; ++d) {
                    const double vel=.01*d+.002*(x+d*y+z);
                    v[phys::sx_i+d]=rho*vel;
                    v[phys::egas_i]+=.5*rho*vel*vel;
                }
            }
            for (int f=0; f<nf; ++f) u[f].push_back(v[f]);
        }
        for (auto method : {scheme::weno3,scheme::weno4}) {
            std::array<double,8*trace_size> wide;
            std::array<double,4*trace_size> half;
            std::array<double,2*trace_size> pair;
            std::array<double,trace_size> scalar;
#ifndef NDEBUG
            wide.fill(std::numeric_limits<double>::signaling_NaN());
            half.fill(std::numeric_limits<double>::signaling_NaN());
            pair.fill(std::numeric_limits<double>::signaling_NaN());
            scalar.fill(std::numeric_limits<double>::signaling_NaN());
#endif
            unitiger_reconstruction::reconstruct_eight_cells(method,u,first,strides,0.1,wide.data());
            for (int lane=0; lane<8; ++lane) {
                if (lane%2==0)
                    unitiger_reconstruction::reconstruct_two_cells(method,u,first+lane,strides,0.1,pair.data());
                if (lane%4==0)
                    unitiger_reconstruction::reconstruct_four_cells(method,u,first+lane,strides,0.1,half.data());
                unitiger_reconstruction::reconstruct_face4(method,u,first+lane,strides,0.1,scalar.data());
                for (int i=0; i<trace_size; ++i) {
                    const double tolerance=2e-14*std::max(1.0,std::abs(scalar[i]));
                    near("two donor face states",pair[(lane%2)*trace_size+i],scalar[i],tolerance);
                    near("four donor face states",half[(lane%4)*trace_size+i],scalar[i],tolerance);
                    near("eight donor face states",wide[lane*trace_size+i],scalar[i],tolerance);
                }
                if (kind==fixture::cold_surface) {
                    const auto bounds=unitiger_weno::detail::cold_face_bounds<3,phys,double>(strides,
                        [&](int f,int off){return u[f][first+lane+off];});
                    for (int face=0; face<6; ++face) for (int q=0; q<4; ++q) {
                        const auto v=[&](int f){return wide[lane*trace_size+4*(face*nf+f)+q];};
                        const double rho=v(phys::rho_i);
                        if (rho<bounds.density_min*(1.-1.e-12)) throw std::runtime_error("Subatmospheric WD trace");
                        for (int f=phys::tau_i; f<phys::sx_i+3; ++f)
                            near("WD surface specific state",v(f)/rho,bounds.bounded(f,rho,v(f))/rho,1.e-13);
                    }
                }
                if (kind==fixture::cold_mixed && lane==4) {
                    for (int face=0; face<6; ++face) for (int q=0; q<4; ++q) {
                        const auto v=[&](int f) {return wide[lane*trace_size+4*(face*nf+f)+q];};
                        near("linearly limited cold mixed-pack donor",v(phys::rho_i),u[phys::rho_i][first+lane],3.e-14);
                        near("zero species at mixed-pack interface",v(phys::spc_i+1),0.,3.e-14);
                    }
                }
                if (kind==fixture::cold_gradient) {
                    for (int face=0; face<6; ++face) for (int q=0; q<4; ++q) {
                        const auto r=face_point(face/2,face%2,q);
                        const double rho=1.+.02*r[0]+.03*r[1]+.04*(lane+r[2]);
                        const auto v=[&](int f) {return wide[lane*trace_size+4*(face*nf+f)+q];};
                        near("cold Gauss density",v(phys::rho_i),rho,2.e-14);
                        near("cold Gauss material energy",v(phys::egas_i),
                            unitiger_eos::cold_curve<phys>(rho).e+.5*.125*.125*rho,3.e-14);
                    }
                }
                if (kind!=fixture::positivity) continue;
                for (int face=0; face<6; ++face) for (int q=0; q<4; ++q) {
                    const auto v=[&](int f) {return wide[lane*trace_size+4*(face*nf+f)+q];};
                    const double rho=v(phys::rho_i);
                    double kinetic=0.0;
                    for (int d=0; d<3; ++d) kinetic+=0.5*v(phys::sx_i+d)*v(phys::sx_i+d)/rho;
                    if (!(unitiger_eos::admissible_internal<phys>(rho,v(phys::egas_i)-kinetic,
                            v(phys::egas_i)) && v(phys::spc_i+1)>=0.0))
                        throw std::runtime_error("Inadmissible packed face state");
                }
            }
        }
    }
}

// With constant density/energy and affine momentum, the normal momentum
// flux is quadratic even though each conserved reconstruction is exact.
// Its analytic face integral tests tangential quadrature, matching of both
// traces at one physical point, and indexing of every shared and boundary face.
template<int D>
void check_face_quadrature(unitiger_reconstruction::scheme scheme, int width=4) {
    constexpr int n=D==3 ? 9 : 4; // Each packed width leaves a tail in the 3D row.
    using g=cell_geometry<D,n>;
    using ph=physics<D>;
    constexpr double h=1.0/n, energy=4.0;
    constexpr double grad[3][3]={{0.08,-0.42,0.25},{0.21,0.19,-0.27},{-0.18,0.31,0.14}};
    const int nf=ph::field_count();
    hydro::x_type x(D);
    hydro::state_type u(nf);
    for (auto& field : u) field.reserve(g::H_N3);
    for (auto& axis : x) axis.reserve(g::H_N3);
    for (int i=0; i<g::H_N3; ++i) {
        for (int d=0; d<D; ++d)
            x[d].push_back(((i/g::H_DN[d])%g::H_NX - g::H_BW + 0.5)*h);
        for (int f=0; f<nf; ++f) {
            double value=0.0;
            if (f==ph::rho_i || f==ph::tau_i || f==ph::spc_i) value=1.0;
            if (f==ph::egas_i) value=energy;
            if (f>=ph::sx_i && f<ph::sx_i+D) {
                value=0.1;
                for (int d=0; d<D; ++d) value+=grad[f-ph::sx_i][d]*x[d][i];
            }
            u[f].push_back(value);
        }
    }
    hydro_computer<D,n,ph> computer;
    std::array<std::array<std::array<double,g::H_N3>,ph::spc_i+5>,D> f;
#ifndef NDEBUG
    for (auto& axis : f) for (auto& field : axis)
        field.fill(std::numeric_limits<double>::signaling_NaN());
#endif
    for (auto solver : {unitiger_riemann::solver::hllc, unitiger_riemann::solver::legacy}) {
        unitiger_reconstruction::stage_flux<D,n,ph>(scheme,
            solver, computer, u, f, x, 0.0, nullptr, nullptr, width);
        for (int axis=0; axis<D; ++axis) for (int i=0; i<g::H_N3; ++i) {
            bool active=true;
            for (int d=0; d<D; ++d) {
                const int index=(i/g::H_DN[d])%g::H_NX-g::H_BW;
                if (index < 0 || index >= n+(d==axis)) active=false;
            }
            if (!active) continue;
            double p=(ph::fgamma_-1)*energy;
            double normal_flux=0;
            for (int d=0; d<D; ++d) {
                const double m=u[ph::sx_i+d][i]-0.5*h*grad[d][axis];
                double m2=m*m;
                for (int t=0; t<D; ++t) if (t!=axis) m2+=h*h/12*grad[d][t]*grad[d][t];
                p-=0.5*(ph::fgamma_-1)*m2;
                if (d==axis) normal_flux=m2;
            }
            near("analytic face-averaged momentum flux", f[axis][ph::sx_i+axis][i], normal_flux+p, 1e-13);
        }
    }
    if constexpr (D==3) {
        // Check the rotating face's averaged flux and CFL witness using the
        // independent scalar solver and the exact affine trace at each point.
        constexpr double omega=0.375;
        unitiger_reconstruction::stage_capture<D> capture;
        const auto timestep=unitiger_reconstruction::stage_flux(scheme,
            unitiger_riemann::solver::hllc, computer, u, f, x, omega, nullptr, &capture, width);
        const g geometry;
        double max_speed=0.0;
        std::vector<double> trace(nf), scalar_flux(nf);
        for (int axis=0; axis<3; ++axis) {
            const auto& cells=geometry.get_indexes(g::H_BW, g::face_pts()[axis][0]);
            for (std::size_t face=0; face<cells.size(); ++face) {
                const int cell=cells[face];
                state averaged{};
                for (int q=0; q<4; ++q) {
                    const auto offset=face_point(axis,0,q);
                    point at;
                    for (int d=0; d<3; ++d) at[d]=x[d][cell]+h*offset[d];
                    for (int field=0; field<nf; ++field) trace[field]=u[field][cell];
                    for (int d=0; d<3; ++d) for (int t=0; t<3; ++t)
                        trace[ph::sx_i+d]+=h*offset[t]*grad[d][t];
                    for (int field=0; field<nf; ++field) for (int side=0; side<2; ++side)
                        near("captured Gauss point", capture.gauss[field][2*(4*axis+q)+side].at(face), trace[field], 1e-13);
                    const double face_speed=axis==0 ? -omega*at[1] : axis==1 ? omega*at[0] : 0.0;
                    double sl,sr;
                    unitiger_riemann::face_flux<3,ph>(trace, trace, axis, at, face_speed, scalar_flux, sl, sr);
                    max_speed=std::max({max_speed,-sl,sr});
                    for (int field=0; field<nf; ++field) averaged[field]+=0.25*scalar_flux[field];
                }
                for (int field=0; field<nf; ++field)
                    near("rotating face averaged flux", f[axis][field][cell], averaged[field], 1e-13);
            }
        }
        near("largest Gauss-point speed", timestep.a, max_speed, 1e-13);
        const point at{timestep.x,timestep.y,timestep.z};
        const double face_speed=timestep.dim==0 ? -omega*at[1] : timestep.dim==1 ? omega*at[0] : 0.0;
        double sl,sr;
        unitiger_riemann::face_flux<3,ph>(timestep.ul, timestep.ur, timestep.dim, at, face_speed, scalar_flux, sl, sr);
        near("CFL witness at reported Gauss point", std::max(-sl,sr), max_speed, 1e-13);
    }
}

// A density contact runs through a smooth compression in z. Adding a pressure
// jump between k=1 and k=2 marks the two adjacent x faces. The SIMD face
// pairs (0,1) and (2,3) must therefore make opposite choices in their halves.
void check_transverse_shock_quadrature() {
    using unitiger_riemann::energy_flux;
    using unitiger_riemann::method;
    using unitiger_reconstruction::hllc_layout;
    using unitiger_reconstruction::scheme;
    using unitiger_reconstruction::simd_options;
    constexpr simd_options kernels[] = {
        {1,hllc_layout::face4}, {1,hllc_layout::faces},
        {2,hllc_layout::face4}, {2,hllc_layout::faces},
        {4,hllc_layout::face4}, {4,hllc_layout::faces},
        {8,hllc_layout::face4}, {8,hllc_layout::faces}
    };
    constexpr int n=8; // Allow the widest reconstruction to process a full batch.
    using g=cell_geometry<3,n>;
    constexpr int nf=phys::spc_i+5;
    constexpr double h=1.0/n, omega=0.125;
    hydro_computer<3,n,phys> computer;
    const auto& faces=computer.get_indexes(g::H_BW,g::face_pts()[0][0]);
    std::array<std::array<std::array<double,g::H_N3>,nf>,3> flux;
#ifndef NDEBUG
    for (auto& axis : flux) for (auto& field : axis)
        field.fill(std::numeric_limits<double>::signaling_NaN());
#endif
    for (bool shock : {false,true}) {
        hydro::state_type u(nf);
        hydro::x_type x(3);
        for (auto& field : u) field.reserve(g::H_N3);
        for (auto& axis : x) axis.reserve(g::H_N3);
        for (int cell=0; cell<g::H_N3; ++cell) {
            const int i=cell/g::H_DNX-g::H_BW, j=(cell/g::H_DNY)%g::H_NX-g::H_BW, k=cell%g::H_NX-g::H_BW;
            for (int d=0; d<3; ++d) x[d].push_back(((cell/g::H_DN[d])%g::H_NX-g::H_BW+0.5)*h);
            const double rho=(i<2 ? 1.0 : 2.0) + 0.02*j;
            const double p=1.0+0.03*k+0.01*j+(shock && k>=2 ? 7.0 : 0.0);
            const double vz=0.5-0.02*k-(shock && k>=2 ? 0.25 : 0.0);
            auto mean=density_only(rho);
            mean[phys::pot_i]=2.0*rho;
            mean[phys::sz_i]=rho*vz;
            mean[phys::egas_i]=p/(phys::fgamma_-1.0)+0.5*rho*vz*vz;
            mean[phys::tau_i]=std::pow(p/(phys::fgamma_-1.0),1.0/phys::fgamma_);
            for (int f=0; f<nf; ++f) u[f].push_back(mean[f]);
        }
        for (auto reconstruction : {scheme::weno3,scheme::weno4}) for (auto simd : kernels)
        for (auto energy : {energy_flux::gas_only,energy_flux::gas_plus_potential}) {
            unitiger_reconstruction::stage_capture<3> capture;
            unitiger_reconstruction::stage_flux(reconstruction,unitiger_riemann::solver::hllc_shock,
                computer,u,flux,x,omega,nullptr,&capture,simd,energy);
            for (int k=0; k<n; ++k) {
                const int cell=g::to_index(g::H_BW+2,g::H_BW+1,g::H_BW+k);
                const auto face=std::find(faces.begin(),faces.end(),cell)-faces.begin();
                const bool flagged=shock && (k==1 || k==2);
                state hll{}, hllc{};
                for (int q=0; q<4; ++q) {
                    std::vector<double> left, right;
                    left.reserve(nf);
                    right.reserve(nf);
                    for (int f=0; f<nf; ++f) {
                        left.push_back(capture.gauss[f][2*q].at(face));
                        right.push_back(capture.gauss[f][2*q+1].at(face));
                    }
                    const auto offset=face_point(0,0,q);
                    point at;
                    for (int d=0; d<3; ++d) at[d]=x[d][cell]+h*offset[d];
                    double sl,sr;
                    state point_flux;
#ifndef NDEBUG
                    point_flux.fill(std::numeric_limits<double>::signaling_NaN());
#endif
                    const auto scalar_hll=unitiger_riemann::face_flux<3,phys,state,method::hll>(
                        left,right,0,at,-omega*at[1],point_flux,sl,sr,energy);
                    for (int f=0; f<nf; ++f) hll[f]+=0.25*point_flux[f];
                    const auto scalar_hllc=unitiger_riemann::face_flux<3,phys>(
                        left,right,0,at,-omega*at[1],point_flux,sl,sr,energy);
                    for (int f=0; f<nf; ++f) hllc[f]+=0.25*point_flux[f];
                    if (scalar_hll!=method::hll || scalar_hllc!=method::hllc)
                        throw std::runtime_error("Transverse shock fixture reached a Riemann fallback");
                }
                if (std::abs(hll[phys::rho_i]-hllc[phys::rho_i]) < 1e-3)
                    throw std::runtime_error("Transverse contact must distinguish both solvers");
                const auto& expected=flagged ? hll : hllc;
                if (std::abs(expected[phys::pot_i]) < 1e-6)
                    throw std::runtime_error("Transverse contact must distinguish both energy conventions");
                for (int f=0; f<nf; ++f)
                    near("transverse shock face quadrature",flux[0][f][cell],expected[f],
                        1e-12*std::max(1.0,std::abs(expected[f])));
            }
        }
    }
}

// The periodic profile contains both one-sided limiter choices, a centered
// slope, and a local extremum. Values and slopes are in cell units.
void check_face_center_schemes() {
    constexpr int n=5;
    using g=cell_geometry<3,n>;
    using unitiger_reconstruction::scheme;
    const g geometry;
    constexpr double h=1.0/n, omega=0.375;
    constexpr std::array<double,8> values{0,1,5,6,5,3,1,-2};
    constexpr std::array<double,8> slopes{4.0/3,4.0/3,4.0/3,0,-4.0/3,-2,-2.5,0};
    const auto index=[&](int cell, int axis) {
        return ((cell/g::H_DN[axis])%g::H_NX + 2*axis)%values.size();
    };
    const auto expected=[&](int cell, int axis, double fraction) {
        double signal=0.0;
        for (int d=0; d<3; ++d) signal+=0.02*(d+1)*values[index(cell,d)];
        signal+=fraction*0.02*(axis+1)*slopes[index(cell,axis)];
        // All primitive fields are affine in this signal, so their minmod
        // slopes follow the table above. The products rho*v and rho*|v|²
        // make the corresponding conserved fields nonlinear.
        state result;
        const double rho=1.3+signal, pressure=1.1-0.2*signal;
        result[phys::rho_i]=rho;
        result[phys::egas_i]=pressure/(phys::fgamma_-1.0);
        result[phys::tau_i]=rho*(0.9+0.04*signal);
        result[phys::pot_i]=rho*(0.2-0.3*signal);
        for (int d=0; d<3; ++d) {
            const double v=0.1*(d+1)+(0.2-0.15*d)*signal;
            result[phys::sx_i+d]=rho*v;
            result[phys::egas_i]+=0.5*rho*v*v;
            result[phys::lx_i+d]=rho*(0.05*d+0.1*signal);
        }
        for (int s=0; s<5; ++s) result[phys::spc_i+s]=rho*(0.2+0.02*(s-2)*signal);
        return result;
    };

    const int nf=phys::field_count();
    hydro::state_type u(nf);
    hydro::x_type x(3);
    for (auto& field : u) field.reserve(g::H_N3);
    for (auto& coord : x) coord.reserve(g::H_N3);
    for (int cell=0; cell<g::H_N3; ++cell) {
        const auto mean=expected(cell,0,0.0);
        for (int f=0; f<nf; ++f) u[f].push_back(mean[f]);
        for (int d=0; d<3; ++d)
            x[d].push_back(((cell/g::H_DN[d])%g::H_NX-g::H_BW+0.5)*h);
    }
    hydro_computer<3,n,phys> computer;
    std::array<std::array<std::array<double,g::H_N3>,phys::spc_i+5>,3> flux;
#ifndef NDEBUG
    for (auto& axis : flux) for (auto& field : axis)
        field.fill(std::numeric_limits<double>::signaling_NaN());
#endif
    state point_flux;
#ifndef NDEBUG
    point_flux.fill(std::numeric_limits<double>::signaling_NaN());
#endif
    std::vector<double> ul,ur;
    ul.reserve(nf);
    ur.reserve(nf);
    // The normal-line sweep and the optional geometry-ordered trace capture
    // must produce the same flux at every active face.
    for (bool save_traces : {true,false}) for (auto reconstruction : {scheme::weno1,scheme::weno2}) {
        const double half_slope=reconstruction==scheme::weno2 ? 0.5 : 0.0;
        unitiger_reconstruction::stage_capture<3> capture;
        const auto step=unitiger_reconstruction::stage_flux(reconstruction,unitiger_riemann::solver::hllc,
            computer,u,flux,x,omega,nullptr,save_traces ? &capture : nullptr);
        if (save_traces && capture.gauss.at(0).size()!=6)
            throw std::runtime_error("Expected two traces per axis");
        double fastest=0.0;
        for (int axis=0; axis<3; ++axis) {
            const auto& cells=geometry.get_indexes(g::H_BW,g::face_pts()[axis][0]);
            for (std::size_t face=0; face<cells.size(); ++face) {
                const int cell=cells[face];
                const auto left=expected(cell-g::H_DN[axis],axis,half_slope);
                const auto right=expected(cell,axis,-half_slope);
                point center{x[0][cell],x[1][cell],x[2][cell]};
                center[axis]-=h/2;
                const double velocity=axis==0 ? -omega*center[1] : axis==1 ? omega*center[0] : 0.0;
                double sl,sr;
                ul.assign(left.begin(),left.end());
                ur.assign(right.begin(),right.end());
                unitiger_riemann::face_flux<3,phys>(ul,ur,axis,center,velocity,point_flux,sl,sr);
                fastest=std::max({fastest,-sl,sr});
                for (int f=0; f<nf; ++f) {
                    if (save_traces) {
                        near("left face-center trace",capture.gauss.at(f).at(2*axis).at(face),left[f],2e-14);
                        near("right face-center trace",capture.gauss.at(f).at(2*axis+1).at(face),right[f],2e-14);
                    }
                    near("face-center ALE flux",flux[axis][f][cell],point_flux[f],2e-13);
                }
            }
        }
        near("largest face-center signal speed",step.a,fastest,2e-13);
    }
}

void check_minmod_admissibility() {
    constexpr int n=4;
    using g=cell_geometry<1,n>;
    using ph=physics<1>;
    constexpr double fractions[][3]={{0.1,0.4,0.5},{0.2,0.3,0.5},{0.5,0.2,0.3}};
    hydro::state_type u(ph::field_count());
    hydro::x_type x(1);
    for (auto& field : u) field.reserve(g::H_N3);
    x[0].reserve(g::H_N3);
    for (int i=0; i<g::H_N3; ++i) {
        const int v=std::clamp(i-g::H_BW,0,2);
        x[0].push_back((i-g::H_BW+0.5)/n);
        for (int f=0; f<ph::field_count(); ++f) {
            double value=0.0;
            if (f==ph::rho_i) value=1.0;
            if (f==ph::egas_i) value=0.05+0.5*v*v;
            if (f==ph::sx_i) value=v;
            if (f>=ph::spc_i && f<ph::spc_i+3) value=fractions[v][f-ph::spc_i];
            u[f].push_back(value);
        }
    }

    hydro_computer<1,n,ph> computer;
    std::array<std::array<std::array<double,g::H_N3>,ph::spc_i+5>,1> flux;
#ifndef NDEBUG
    for (auto& field : flux[0]) field.fill(std::numeric_limits<double>::signaling_NaN());
#endif
    for (bool cold : {true,false}) {
        if (!cold) for (auto& energy : u[ph::egas_i]) energy+=4.0;
        unitiger_reconstruction::stage_capture<1> capture;
        unitiger_reconstruction::stage_flux(unitiger_reconstruction::scheme::weno2,unitiger_riemann::solver::hllc,
            computer,u,flux,x,0.0,nullptr,&capture);
        // The middle cell's pressure is constant and its velocity varies
        // linearly. Converting its right primitive trace adds kinetic energy
        // at v=1.5, including the quadratic term the frozen Jacobian misses.
        near("primitive-limited momentum",capture.gauss[ph::sx_i][0].at(2),1.5,1e-14);
        near("primitive-limited energy",capture.gauss[ph::egas_i][0].at(2),
            (cold ? 0.05 : 4.05)+0.5*1.5*1.5,1e-14);
        for (int side=0; side<2; ++side) for (int face=0; face<=n; ++face) {
            const double rho=capture.gauss[ph::rho_i][side][face];
            double sum=0.0;
            for (int f=ph::spc_i; f<ph::field_count(); ++f) {
                const double fraction=capture.gauss[f][side][face];
                if (fraction<0.0) throw std::runtime_error("Negative minmod species density");
                sum+=fraction;
            }
            near("minmod species closure",sum,rho,2e-14);
        }
    }
    // At v=128 the left cell resolves its thermal energy; the middle and
    // right cells use the entropy tracer for pressure. Their actual thermal
    // energies and their pressure-equivalent energies have different slopes.
    constexpr double resolved[]{16.0,0.3,0.75}, entropy_energy[]{1.0,10.0,4.0};
    constexpr double fast_velocity=128.0, kinetic=0.5*fast_velocity*fast_velocity;
    for (int i=0; i<g::H_N3; ++i) {
        const int j=std::clamp(i-g::H_BW,0,2);
        u[ph::sx_i][i]=fast_velocity;
        u[ph::egas_i][i]=kinetic+resolved[j];
        u[ph::tau_i][i]=std::pow(entropy_energy[j],1.0/ph::fgamma_);
    }
    unitiger_reconstruction::stage_capture<1> mixed;
    unitiger_reconstruction::stage_flux(unitiger_reconstruction::scheme::weno2,unitiger_riemann::solver::hllc,
        computer,u,flux,x,0.0,nullptr,&mixed);
    // Pressure/(gamma-1) follows 16,10,4. In contrast, E-K has a local
    // minimum at 0.3 and its slope vanishes in the middle cell.
    near("dual pressure from mixed stencil",mixed.gauss[ph::tau_i][0].at(2),
        std::pow(7.0,1.0/ph::fgamma_),2e-13);
    near("independent dual-energy trace",mixed.gauss[ph::egas_i][0].at(2),kinetic+0.3,1e-12);

}

// The flux is shared by the two cells. In a cold affine profile WENO2/3/4
// must reconstruct identical physical traces and the Euler flux at each face.
void check_cold_wd_traces() {
    using ph=physics<1>;
    using unitiger_reconstruction::scheme;
    constexpr int n=5;
    using g=cell_geometry<1,n>;
    ph::set_degenerate_eos(.25,1.);
    hydro_computer<1,n,ph> computer;
    hydro::x_type x(1);
    for (int i=0; i<g::H_N3; ++i) x[0].push_back((i-g::H_BW+.5)/n);
    std::array<std::array<std::array<double,g::H_N3>,ph::spc_i+5>,1> flux;
#ifndef NDEBUG
    for (auto& field : flux[0]) field.fill(std::numeric_limits<double>::signaling_NaN());
#endif
    for (double boost : {0.,.5}) for (double thermal : {0.,.0001,-.01}) {
        const double velocity=.125+boost, phi=5.*boost;
        const bool gradient=thermal==0.;
        const double tau=gradient ? 0. : .008;
        const auto density=[&](double at) {return gradient ? 1.+.1*at : 1.;};
        hydro::state_type u(ph::field_count());
        for (int i=0; i<g::H_N3; ++i) {
            const double rho=density(x[0][i]);
            for (int f=0; f<ph::field_count(); ++f) {
                double v=0.;
                if (f==ph::rho_i || f==ph::spc_i) v=rho;
                if (f==ph::egas_i) v=.5*rho*velocity*velocity+unitiger_eos::cold_curve<ph>(rho).e+thermal;
                if (f==ph::sx_i) v=rho*velocity;
                if (f==ph::pot_i) v=rho*phi;
                if (f==ph::tau_i) v=tau;
                u[f].push_back(v);
            }
        }
        for (auto method : {scheme::weno1,scheme::weno2,scheme::weno3,scheme::weno4}) {
            unitiger_reconstruction::stage_capture<1> capture;
            unitiger_reconstruction::stage_flux(method,unitiger_riemann::solver::hllc,computer,u,flux,x,0.,nullptr,&capture);
            for (int face=0; face<=n; ++face) for (int side=0; side<2; ++side) {
                const double at=(face+(method==scheme::weno1 ? side-.5 : 0.))/n;
                const double rho=density(at);
                const auto cold=unitiger_eos::cold_curve<ph>(rho);
                const double etau=std::pow(tau,ph::fgamma_);
                const double energy=.5*rho*velocity*velocity+cold.e+(thermal<0. ? etau : thermal);
                near("WD face density",capture.gauss[ph::rho_i][side][face],rho,3.e-14);
                near("WD face energy",capture.gauss[ph::egas_i][side][face],energy,3.e-14);
                const double fpot=flux[0][ph::pot_i][g::H_BW+face];
                near("WD shared potential flux",fpot,phi*flux[0][ph::rho_i][g::H_BW+face],3.e-14);
                if (method!=scheme::weno1 || !gradient)
                    near("WD shared energy flux",flux[0][ph::egas_i][g::H_BW+face],
                        velocity*(energy+cold.p+(ph::fgamma_-1.)*etau)+fpot,3.e-13);
            }
        }
    }
    ph::set_degenerate_eos(0.,1.);
}

// Perturb independent thermodynamic coordinates, including composition
// at fixed density. Isentropic c² checks below use du/drho=(u+p)/rho.
void check_nonideal_thermodynamics() {
    constexpr double rho=1.23, tau=0.4, q=0.7, step=1.e-5;
    for (const bool ipr : {false,true}) {
        phys::set_degenerate_eos(ipr?0.:0.2,1.);
        phys::set_ideal_plus_rad_eos(ipr?1.:0.,ipr?0.3:0.,1.e-12,50,false,1.e-20);
        phys::set_mu({1.,4.,12.,16.,20.},{1.,2.,6.,8.,10.});
        for (double pressure : {0.4,3.,2000.}) {
            double u,c2;
            if (!unitiger_eos::from_pressure<phys>(rho,pressure,q,u,c2))
                throw std::runtime_error("EOS p->u");
            const auto eos=unitiger_eos::recover<phys>(rho,u,u,tau,q);
            near("EOS pressure inversion",eos.p,pressure,4.e-14*pressure);
            const auto p=[&](double r,double ei,double gas) {
                return unitiger_eos::recover<phys>(r,ei,ei,tau,gas).p;
            };
            const auto derivative=[&](double dr,double du,double dq) {
                return (p(rho+step*dr,u+step*du,q+step*dq)
                    -p(rho-step*dr,u-step*du,q-step*dq))/(2.*step);
            };
            const double tol=1.e-7*std::max(pressure,1.);
            near("pressure density derivative",eos.dpdrho,derivative(1.,0.,0.),tol);
            near("pressure material energy derivative",eos.dpdu,derivative(0.,1.,0.),tol);
            near("pressure composition derivative",eos.dpdq,derivative(0.,0.,1.),tol);
            near("isentropic derivative",eos.sound2,derivative(1.,(u+pressure)/rho,q/rho),tol);
            near("pressure-inverse acoustic speed",c2,eos.sound2,tol);
        }
        if (!ipr) {
            const auto cold=unitiger_eos::cold_curve<phys>(rho);
            const auto zero=unitiger_eos::recover<phys>(rho,cold.e,cold.e,0.,0.);
            near("purely cold donor",zero.p,cold.p,0.);
            near("purely cold sound speed",zero.sound2,cold.dpdr,0.);
            const auto dual=unitiger_eos::recover<phys>(rho,-2.,3.,tau,0.);
            near("subcold dual donor",dual.p,cold.p+(phys::fgamma_-1.)*std::pow(tau,phys::fgamma_),1.e-14);
            if (!dual.dual || dual.dpdu!=0. || dual.dpdtau<=0.)
                throw std::runtime_error("cold dual derivative");
        }
        check_frozen_jacobian<3>();
        check_frozen_jacobian<4>();
        check_packed_donors();
        check_smooth_child_convergence();
    }
}

} // namespace

int main() {
    check_face_center_schemes();
    check_minmod_admissibility();
    check_handoff_table();
    check_fourth_order_stencil();
    check_frozen_jacobian<3>();
    check_frozen_jacobian<4>();
    check_zero_mean_quadratic();
    check_child_moments();
    check_smooth_child_convergence();
    check_sharp_shear();
    check_packed_donors();
    check_transverse_shock_quadrature();
    for (auto scheme : {unitiger_reconstruction::scheme::weno3, unitiger_reconstruction::scheme::weno4}) {
        check_face_quadrature<1>(scheme);
        check_face_quadrature<2>(scheme);
        check_face_quadrature<3>(scheme,4);
        check_face_quadrature<3>(scheme,8);
    }
    check_cold_wd_traces();
    check_nonideal_thermodynamics();
}
