// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/gravity/pan_projection.hpp"
#include "octotiger/test_problems/polytropic_star.hpp"
#include "octotiger/unitiger/pan_dg_numerics.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

using namespace octotiger::pan_dg;
namespace {
constexpr double gamma_star=5./3;
constexpr int stride=2;
using state_array=std::array<double,fields*modes*stride>;
using scalar_array=std::array<double,modes*stride>;

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template <typename F>
void sample_points(F&& visit) {
    for (int i=0; i<nq; ++i) for (int j=0; j<nq; ++j) for (int k=0; k<nq; ++k)
        visit(std::array<double,3>{node(i),node(j),node(k)});
    for (int d=0; d<3; ++d) for (int s:{-1,1}) {
        std::array<double,3> x;
        x[d]=s;
        for (int i=0; i<nq; ++i) for (int j=0; j<nq; ++j) {
            x[(d+1)%3]=node(i);
            x[(d+2)%3]=node(j);
            visit(x);
            for (int a:{-1,1}) for (int b:{-1,1}) {
                x[(d+1)%3]=(a+node(i))/2;
                x[(d+2)%3]=(b+node(j))/2;
                visit(x);
            }
        }
    }
    const double lobatto[]={-1.,-std::sqrt(0.2),std::sqrt(0.2),1.};
    for (double x:lobatto) for (double y:lobatto) for (double z:lobatto)
        visit(std::array<double,3>{x,y,z});
    visit(std::array<double,3>{0,0,0});
}

double evaluate(const double* coeff, const std::array<double,3>& x) {
    double v=0;
    for (int m=0; m<modes; ++m) v+=basis(m,x[0],x[1],x[2])*coeff[m*stride];
    return v;
}

void check_samples(const state_array& state,const scalar_array& energy,
        const scalar_array* reference=nullptr) {
    sample_points([&](const auto& x) {
        double u[fields];
        for (int f=0; f<4; ++f) u[f]=evaluate(state.data()+f*modes*stride,x);
        u[4]=evaluate(energy.data(),x);
        check(u[0]>0 && pressure(u,1./u[0],gamma_star)>0,"Nonpositive quadrature state");
        if (reference)
            check(evaluate(reference->data(),x)>0,"Nonpositive reference pressure");
    });
    // Independent quadrature of each child average before octree prolongation.
    for (int a:{-1,1}) for (int b:{-1,1}) for (int c:{-1,1}) {
        double u[fields]={}, p0=0;
        for (int i=0;i<nq;++i) for (int j=0;j<nq;++j) for (int k=0;k<nq;++k) {
            std::array<double,3> x={(node(i)+a)/2,(node(j)+b)/2,(node(k)+c)/2};
            const double w=weight(i)*weight(j)*weight(k)*0.125;
            for (int f=0;f<4;++f) u[f]+=w*evaluate(state.data()+f*modes*stride,x);
            u[4]+=w*evaluate(energy.data(),x);
            if (reference) p0+=w*evaluate(reference->data(),x);
        }
        check(u[0]>0 && pressure(u,1./u[0],gamma_star)>0,"Nonpositive child average");
        if (reference) check(p0>0,"Nonpositive child reference pressure");
    }
}

void star_surface() {
    // Same Lane-Emden model, atmosphere, AMR cell width and surface cells
    // as the native n=1.5 comparison with the two FMM runs.
    constexpr double dx=1./256;
    octotiger::test_problems::polytropic_star model(1.5,0.03421139163291,0.125,
        0.0001220703125,1.,1.e-10,0.,gamma_star,1.);
    for (const auto ijk:{std::array<int,3>{18,18,18},{22,22,0},{26,17,4},{31,0,0},{0,0,0},{60,60,60}}) {
        std::array<double,3> x;
        for (int d=0;d<3;++d) x[d]=(ijk[d]+0.5)*dx;
        const auto mean=model.cell_average(x[0],x[1],x[2],dx);
        state_array u;
        scalar_array reference, energy, tracer;
        u.fill(-42);
        reference.fill(-42);
        tracer.fill(-42);
        // A legacy FV checkpoint supplies the tracer mean independently of the gas mean.
        const double archive_tau=std::nextafter(mean.tracer,0.);
        project_star_cell(model,x,dx,mean.density,mean.energy,u.data(),stride,gamma_star,reference.data(),
            node_rule::legendre,tracer.data(),archive_tau);
        check(tracer[0]==archive_tau,"Changed the archived stellar tracer mean");
        const bool atmosphere=mean.density==model.atmosphere().density;
        check(u[0]==mean.density && u[4*modes*stride]==mean.energy,"Changed stellar FV average");
        double high_mode=0;
        for (int m=0;m<modes;++m) {
            energy[m*stride]=u[(4*modes+m)*stride];
            check(std::abs(reference[m*stride]-(gamma_star-1)*energy[m*stride])<=
                1.e-15*std::abs(reference[m*stride]),"Pressure differs from stationary gas state");
            for (int f=1;f<4;++f) check(u[(f*modes+m)*stride]==0,"Nonstationary stellar projection");
            for (int f=0;f<fields;++f)
                check(u[(f*modes+m)*stride+1]==-42,"Projection crossed a cell stride");
            check(reference[m*stride+1]==-42 && tracer[m*stride+1]==-42,"Projection crossed a cell stride");
            if (m) high_mode=std::max(high_mode,std::abs(u[m*stride]));
        }
        check((high_mode==0)==atmosphere,"Lost the polynomial profile or perturbed the atmosphere");
        check_samples(u,energy,&reference);
        sample_points([&](const auto& x) {
            const double tolerance=256*std::numeric_limits<double>::epsilon();
            check(evaluate(tracer.data(),x)>0,"Stellar tracer undershoots zero");
            check(evaluate(u.data(),x)>=model.atmosphere().density-tolerance*mean.density,
                "Stellar reference undershoots its atmospheric density");
            check(evaluate(energy.data(),x)>=model.atmosphere().energy-tolerance*mean.energy,
                "Stellar reference undershoots its atmospheric energy");
        });
        check(limit_positive_cell(u.data(),stride,gamma_star,reference.data())==1,
            "Repeated stellar projection limiting");
    }
}

void coarse_star_atmosphere() {
    // The post-coarsening upper z trace on this cell used to give 1.2e-15
    // reference pressure, although even the atmosphere has p=6.7e-8.
    octotiger::test_problems::polytropic_star model(1.5,.098526,.36,.002,1.,1.e-5,1.e-7,gamma_star,1.);
    const std::array<double,3> center{.1125,.1125,.2375};
    const auto mean=model.cell_average(center[0],center[1],center[2],.125);
    state_array u;
    scalar_array reference;
    project_star_cell(model,center,.125,mean.density,mean.energy,u.data(),stride,gamma_star,reference.data());
    const double floor=(gamma_star-1)*model.atmosphere().energy;
    check(evaluate(reference.data(),{node(3),node(3),1})>=floor*(1.-1.e-8),
        "Near-zero reference pressure in the post-coarsening stellar face flux");
    check(u[0]==mean.density && u[4*modes*stride]==mean.energy,"Changed coarse stellar averages");
}

void specific_energy_envelope() {
    // This archive cell at the stellar surface gave e/rho=238.5 under
    // independent density and energy limiting, while the center gives 0.0088.
    const double dx=1./256;
    const std::array<double,3> center{-.087890625,-.060546875,.064453125};
    octotiger::test_problems::polytropic_star model(1.5,.03421139163291,.125,.0001220703125,
        1.,1.e-10,0.,gamma_star,1.);
    const auto mean=model.cell_average(center[0],center[1],center[2],dx);
    const auto inner=model.cell_average(std::abs(center[0])-dx/2,std::abs(center[1])-dx/2,
        std::abs(center[2])-dx/2,0.);
    for (auto rule:{node_rule::legendre,node_rule::lobatto}) {
        state_array u;
        project_star_cell(model,center,dx,mean.density,mean.energy,u.data(),stride,gamma_star,nullptr,rule);
        check(u[0]==mean.density && u[4*modes*stride]==mean.energy,"Changed stellar-surface means");
        sample_points([&](const auto& x) {
            const double rho=evaluate(u.data(),x),energy=evaluate(u.data()+4*modes*stride,x);
            check(energy<=rho*(inner.energy/inner.density)*(1+1.e-8),"Created a hot stellar surface node");
        });
    }
}

void quarter_face() {
    // This polynomial is positive on all unsplit Gauss faces, volume nodes
    // and Lobatto nodes but negative at a quarter-face integration point.
    state_array u{};
    scalar_array energy{};
    const double center=0.5*(node(2)+1);
    u[0]=1+1./3+center*center-0.005;
    u[stride]=-1;
    u[2*stride]=-2*center;
    u[7*stride]=2./3;
    u[4*modes*stride]=energy[0]=1;
    for (int i=0;i<nq;++i) for (int j=0;j<nq;++j)
        check(evaluate(u.data(),{1,node(i),node(j)})>0,"Expected admissible coarse Gauss faces");
    check(evaluate(u.data(),{1,center,center})<0,"Expected bad coarse-fine trace");
    const double mean=u[0];
    const double theta=limit_positive_cell(u.data(),stride,gamma_star);
    check(theta>0 && theta<1 && u[0]==mean,"Failed conservative mortar limiting");
    check_samples(u,energy);
}

void thermal_stage() {
    state_array u{};
    scalar_array gas{}, density_before{}, total_minus_gas{};
    u[0]=1;
    u[stride]=1.2; // negative density on the low-x face
    auto t=limit_density_cell(u.data(),stride);
    check(t>0 && t<1 && u[0]==1,"Density limiter did not conserve the mean");
    // Leave margin for the high-Mach thermal test independent of roundoff
    // in synthesizing rho near the density floor.
    u[stride]*=0.6;
    for (int m=0; m<modes; ++m) density_before[m*stride]=u[m*stride];
    u[modes*stride]=0.25;
    u[(modes+2)*stride]=3;
    gas[0]=2;
    gas[2*stride]=1.2;
    for (int m=0;m<modes;++m) {
        total_minus_gas[m*stride]=0.125*(1+m);
        u[(4*modes+m)*stride]=gas[m*stride]+total_minus_gas[m*stride];
    }
    const auto before=u;
    check(limit_thermal_cell(u.data(),gas.data(),stride,gamma_star),"Missed bad pressure");
    check_samples(u,gas);
    for (int f=0;f<fields;++f)
        check(u[f*modes*stride]==before[f*modes*stride],"Changed conservative cell mean");
    check(gas[0]==2,"Changed gas mean");
    for (int m=0;m<modes;++m) {
        check(density_before[m*stride]==u[m*stride],"Thermal limiter changed the density source");
        check(std::abs(u[(4*modes+m)*stride]-gas[m*stride]-total_minus_gas[m*stride])<1.e-14,
            "Thermal limiter changed gravitational potential energy");
    }
    check(!limit_thermal_cell(u.data(),gas.data(),stride,gamma_star),"Repeated thermal limiting");
    gas[0]=-1;
    try { limit_thermal_cell(u.data(),gas.data(),stride,gamma_star); }
    catch (const std::domain_error&) { return; }
    throw std::runtime_error("Accepted an inadmissible cell-mean gas energy");
}
} // namespace

int main() {
    star_surface();
    coarse_star_atmosphere();
    specific_energy_envelope();
    quarter_face();
    thermal_stage();
    std::puts("Pan stellar means, volume/face/mortar states, child means, and conservative thermal limiting passed");
}
