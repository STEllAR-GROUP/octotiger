// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/gravity/pan_isolated_boundary.hpp"
#include "octotiger/unitiger/pan_dg_octree_rhs.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>

using namespace octotiger::pan_dg;

int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    // Cell [-1,1]^3. Every nonconstant P3 source moment contributes but the
    // cell average vanishes. A cell-center point-mass boundary gives zero.
    double rho[modes];
    for (int m=0;m<modes;++m) rho[m]=(m==0 ? 0.0 : std::sin(1.37*m));
    const std::vector<std::array<int,3>> xyz{{0,0,0}};
    // Ten-point Gauss integrates each volume moment through degree 15+3.
    constexpr double u[]={0.1488743389816312,0.4333953941292472,0.6794095682990244,
        0.8650633666889845,0.9739065285171717};
    constexpr double w[]={0.2955242247147529,0.2692667193099964,0.2190863625159820,
        0.1494513491505806,0.0666713443086881};
    struct sample { double pos[3], r2, charge; };
    std::vector<sample> mass;
    for (int i=0;i<10;++i) for (int j=0;j<10;++j) for (int k=0;k<10;++k) {
        const double p[]={i&1 ? -u[i/2] : u[i/2], j&1 ? -u[j/2] : u[j/2], k&1 ? -u[k/2] : u[k/2]};
        double density=0;
        for (int m=0;m<modes;++m) density+=rho[m]*basis(m,p[0],p[1],p[2]);
        mass.push_back({{p[0],p[1],p[2]},p[0]*p[0]+p[1]*p[1]+p[2]*p[2],
            density*w[i/2]*w[j/2]*w[k/2]/(4*std::acos(-1.0))});
    }
    double worst=0,amplitude=0;
    for (int L:{0,1,4,8,15}) {
        isolated_dg_boundary boundary(MPI_COMM_SELF,L,0,1,2,xyz);
        std::vector<std::array<double*,6>> ptr(1);
        double traces[6][face_modes];
        for (int f=0;f<6;++f) ptr[0][f]=traces[f];
        boundary.project({rho},ptr);
        for (int f=0;f<6;++f) {
            double expected[face_modes]{};
            for (int i=0;i<nq;++i) for (int j=0;j<nq;++j) {
                double x[3];
                x[f/2]=f%2 ? 1.0 : -1.0;
                x[(f/2+1)%3]=node(i);
                x[(f/2+2)%3]=node(j);
                const double inv_r2=1/(1+node(i)*node(i)+node(j)*node(j));
                double phi=0;
                for (const auto& s:mass) {
                    double dot=0;
                    for (int d=0;d<3;++d) dot+=x[d]*s.pos[d];
                    // Addition theorem expressed in ordinary Legendre polynomials.
                    double previous=0,current=1,series=1;
                    for (int l=1;l<=L;++l) {
                        const double next=inv_r2*((2*l-1)*dot*current-(l-1)*s.r2*previous)/l;
                        series+=next; previous=current; current=next;
                    }
                    phi-=s.charge*std::sqrt(inv_r2)*series;
                }
                for (int b=0;b<4;++b) for (int c=0;c<4-b;++c)
                    expected[face_mode(b,c)]+=0.25*weight(i)*weight(j)*(2*b+1)*(2*c+1)
                        *legendre(b,node(i))*legendre(c,node(j))*phi;
            }
            for (int m=0;m<face_modes;++m) {
                worst=std::max(worst,std::abs(traces[f][m]-expected[m]));
                amplitude=std::max(amplitude,std::abs(traces[f][m]));
            }
        }
    }
    std::printf("isolated modal multipole max trace error %.3g, amplitude %.3g\n",worst,amplitude);
    MPI_Finalize();
    return worst<2e-12 && amplitude>0.01 ? 0 : 1;
}
