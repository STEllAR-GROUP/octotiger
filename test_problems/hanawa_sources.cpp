// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/gravity/hanawa_sources.hpp"
#include "octotiger/gravity/hanawa_mass.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <stdexcept>

namespace {
using namespace octotiger::hanawa;
constexpr int n=8,w=n+6, nf=14, degree=5;
constexpr double pi=3.141592653589793238462643;
constexpr int wave[3]={1,2,1};
using value=std::array<double,nf>;
using modes=std::array<std::array<std::complex<double>,nf>,degree+1>;
using faces=mass_faces<n>;
constexpr int compact=(n+1)*(n+1)*(n+1);

// theta = 2pi(x+2y+z), Delta phi = rho - 1. Mass flux is rho*v.
// Use harmonics up to degree two in rho and phi, one in v. Their products
// are trigonometric polynomials of degree at most five.
modes Fourier_coefficients() {
    modes result{};
    constexpr int samples=32;
    const double k2=6.*4.*pi*pi;
    for(int s=0;s<samples;++s) {
        const double t=2.*pi*s/samples;
        value a;
        a[0]=1.+.28*std::cos(t)+.08*std::sin(2.*t);
        a[1]=-(.28*std::cos(t)+.02*std::sin(2*t))/k2;
        for(int d=0;d<3;++d) {
            const double g=-2.*pi*wave[d]*(.28*std::sin(t)-.04*std::cos(2*t))/k2;
            a[2+d]=a[0]*(.3-.11*d+.2*std::sin(t+.55*d));
            a[5+d]=g;
            a[8+d]=a[0]*g;
            a[11+d]=a[2+d]*g;
        }
        for(int m=0;m<=degree;++m) {
            const auto weight=std::polar(1./samples,-m*t);
            for(int f=0;f<nf;++f) result[m][f]+=weight*a[f];
        }
    }
    return result;
}

struct exact_cell {
    double rho,phi;
    double mass[3],force[3],work[3],ma[3],mb[3];
};

std::vector<exact_cell> averages(int grid,const modes& coeff) {
    std::vector<exact_cell> out;out.reserve(2*grid);
    // p counts half cells of phase, covering cell centers and all face centers.
    for(int p=0;p<2*grid;++p) {
        exact_cell exact{};
        for(int m=0;m<=degree;++m) {
            const auto ph=std::polar(m?2.:1.,pi*m*p/grid);
            double sinc[3],first[3];
            for(int d=0;d<3;++d) {
                const double a=m*pi*wave[d]/grid;
                sinc[d]=a==0. ? 1. : std::sin(a)/a;
                // imaginary coefficient in the integral of (x-x_c)*exp(ikx)
                first[d]=a==0. ? 0. : (std::sin(a)-a*std::cos(a))/(2.*grid*a*a);
            }
            const double vol=sinc[0]*sinc[1]*sinc[2];
            exact.rho+=std::real(ph*coeff[m][0])*vol;
            exact.phi+=std::real(ph*coeff[m][1])*vol;
            for(int d=0;d<3;++d) {
                const int a=(d+1)%3,b=(d+2)%3;
                const auto force=ph*coeff[m][8+d];
                exact.force[d]+=std::real(force)*vol;
                exact.work[d]+=std::real(ph*coeff[m][11+d])*vol;
                exact.mass[d]+=std::real(ph*coeff[m][2+d])*sinc[a]*sinc[b];
                exact.ma[d]+=-std::imag(force)*first[b]*sinc[a]*sinc[d];
                exact.mb[d]+= std::imag(force)*first[a]*sinc[b]*sinc[d];
            }
        }
        out.push_back(exact);
    }
    return out;
}

void cubic_extrapolation() {
    std::array<double,compact> f;
    std::array<double,faces::storage> ext;
    const std::array<std::vector<double>,6> physical;
    const auto polynomial=[](const int* q) {
        const double t=q[0]+2*q[1]+3*q[2];return 2.+t*(1.+t*(3.+t));
    };
    for(int d=0;d<3;++d) {
        for(int i=0;i<n+(d==0);++i)for(int j=0;j<n+(d==1);++j)for(int k=0;k<n+(d==2);++k){
            int q[]={i,j,k};f[faces::physical_index(q)]=polynomial(q);
        }
        faces::pack(d,f.data(),physical,ext.data());
        for(int face=0;face<6;++face) {
            const int axis=face/2;
            faces::plane(axis,d,face%2 ? n+(axis==d) : -1,[&](const int* q){
                if(ext[faces::index(q[0],q[1],q[2])]!=polynomial(q))
                    throw std::runtime_error("cubic face extension failed");
            });
        }
    }
}

// Every periodic block occurs with one of grid/n phases. Measure all phases.
// In closure mode all six exterior planes are supplied by the local cubic
// extension, testing the errors of even the boundary-adjacent cells.
std::array<double,4> errors(int grid,const modes& coeff,bool boundary) {
    const auto exact=averages(grid,coeff);
    const auto state=[&](int phase)->const exact_cell& {
        const int period=2*grid; return exact[(phase%period+period)%period];
    };
    std::array<double,4> sum{};
    for(int block=0;block<grid;block+=n) {
        std::array<double,w*w*w> rho,phi;
        for(int i=-3;i<n+3;++i)for(int j=-3;j<n+3;++j)for(int k=-3;k<n+3;++k) {
            const int index=((i+3)*w+j+3)*w+k+3;
            const auto& v=state(2*(block+i+2*j+k+2));rho[index]=v.rho;phi[index]=v.phi;
        }
        std::array<std::array<double,compact>,3> f;
        const double* field[]={f[0].data(),f[1].data(),f[2].data()};
        const auto populate=[&](int origin) {
            for(int d=0;d<3;++d)
                for(int i=0;i<n+(d==0);++i)for(int j=0;j<n+(d==1);++j)for(int k=0;k<n+(d==2);++k){
                    int q[]={i,j,k};
                    f[d][faces::physical_index(q)]=state(2*(origin+i+2*j+k+2)-wave[d]).mass[d];
                }
        };
        std::array<std::vector<double>,6> halos;
        if(!boundary) for(int face=0;face<6;++face) {
            const int axis=face/2;
            populate(block+(face%2?1:-1)*n*wave[axis]);
            halos[face]=faces::send(field,face^1);
            if(halos[face].size()!=faces::plane_size)throw std::runtime_error("mass halo length");
        }
        populate(block);
        std::array<std::array<double,faces::storage>,3> ext;
        for(int d=0;d<3;++d) {
            faces::pack(d,field[d],halos,ext[d].data());
            if(!boundary) for(int face=0;face<6;++face) {
                const int axis=face/2;
                faces::plane(axis,d,face%2 ? n+(axis==d) : -1,[&](const int* q){
                    const auto expected=state(2*(block+q[0]+2*q[1]+q[2]+2)-wave[d]).mass[d];
                    if(ext[d][faces::index(q[0],q[1],q[2])]!=expected)
                        throw std::runtime_error("shared mass flux plane disagrees");
                });
            }
        }
        for(int i=0;i<n;++i)for(int j=0;j<n;++j)for(int k=0;k<n;++k){
            const int cell=((i+3)*w+j+3)*w+k+3,face=faces::index(i,j,k);
            const auto& e=state(2*(block+i+2*j+k+2));
            const double* p=phi.data()+cell;const double* r=rho.data()+cell;
            const double h=1./grid;
            const direction_source s[]={source<0,n>(p,r,ext[0].data()+face,grid,h),
                source<1,n>(p,r,ext[1].data()+face,grid,h),source<2,n>(p,r,ext[2].data()+face,grid,h)};
            const double pos[]={(block+i+.5)*h,(j+.5)*h,(k+.5)*h};
            double work_error=0.,torque_error[3]{};
            for(int d=0;d<3;++d) {
                const int a=(d+1)%3,b=(d+2)%3;
                const double diff=s[d].force-e.force[d];
                sum[0]+=std::abs(diff);
                work_error+=s[d].work-e.work[d];
                torque_error[a]+=pos[b]*diff+s[d].moment_a-e.ma[d];
                torque_error[b]+=-pos[a]*diff+s[d].moment_b-e.mb[d];
            }
            sum[1]+=std::abs(work_error);
            for(double err:torque_error)sum[2]+=std::abs(err);
            sum[3]+=std::abs(work_error+.37*torque_error[2]); // inertial work in a rotating frame
        }
    }
    for(double& x:sum)x/=grid*n*n;
    return sum;
}
}

int main(){
    cubic_extrapolation();
    const auto coeff=Fourier_coefficients();
    std::puts("mass_boundary,n,force_L1,work_L1,torque_L1,rotating_work_L1,min_order");
    for(bool boundary:{false,true}){
        auto prev=errors(16,coeff,boundary);
        for(int ncell:{16,32,64,128}) {
            const auto e=ncell==16 ? prev : errors(ncell,coeff,boundary);
            for(double error:e)if(!(error>0.) || !std::isfinite(error))return 1;
            double order=100.;
            for(int f=0;f<4;++f)if(ncell!=16)order=std::min(order,std::log2(prev[f]/e[f]));
            std::printf("%s,%d,%.9e,%.9e,%.9e,%.9e,%.5f\n",boundary?"physical":"periodic",
                ncell,e[0],e[1],e[2],e[3],ncell==16?0.:order);
            if(ncell==128 && (!(order>3.7) || !std::isfinite(order)))return 1;
            prev=e;
        }
    }
}
