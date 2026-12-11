// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/gravity/multigrid_mesh.hpp"
#include "octotiger/gravity/pan_potential.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace dg = octotiger::pan_dg;
namespace mg = octotiger::multigrid;

std::array<double,2> reconstruction_error(double h) {
    std::array<double,125> patch;
    const std::array<double,3> k{1.3,-0.9,2.0};
    constexpr double phase=0.53;
    double average=1.0;
    for (const auto component : k) {
        const double s=0.5*h*component;
        average*=std::sin(s)/s;
    }
    for (int i=-2; i<=2; ++i) for (int j=-2; j<=2; ++j) for (int l=-2; l<=2; ++l)
        patch[(i+2)*25+(j+2)*5+l+2]=average*std::cos(phase+h*(k[0]*i+k[1]*j+k[2]*l));
    std::array<double,dg::modes> phi;
    std::array<double,3*dg::modes> gradient;
    dg::reconstruct_potential(patch.data()+62,5,h,phi.data(),gradient.data(),1);
    if (phi[0]!=patch[62]) throw std::runtime_error("Changed potential average");
    std::array<double,2> err{};
    for (int i=0; i<dg::nq; ++i) for (int j=0; j<dg::nq; ++j) for (int l=0; l<dg::nq; ++l) {
        const double x=dg::node(i), y=dg::node(j), z=dg::node(l);
        const double angle=phase+0.5*h*(k[0]*x+k[1]*y+k[2]*z);
        double v=0;
        std::array<double,3> g{};
        for (int m=0; m<dg::modes; ++m) {
            const double b=dg::basis(m,x,y,z);
            v+=b*phi[m];
            for (int d=0; d<3; ++d) g[d]+=b*gradient[d*dg::modes+m];
        }
        err[0]=std::max(err[0],std::abs(v-std::cos(angle)));
        for (int d=0; d<3; ++d) err[1]=std::max(err[1],std::abs(g[d]+k[d]*std::sin(angle)));
    }
    return err;
}

// Resolve a pure dipole, followed by a zero source on the same hierarchy.
// A positive-source center-of-mass calculation is singular for this example.
void signed_isolated() {
    constexpr int n=OCTOTIGER_GRIDDIM, w=n+6;
    const double h=2.0/n;
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    std::vector<mg::mesh_block> mesh;
    if (rank==0) mesh.push_back({0,false});
    std::array<double,w*w*w> halo;
    double amplitude=1;
    mg::mesh_fields fields;
    fields.density=[&](std::size_t,int i,int j,int k) {
        // On [-1,1]^3 this linear density integrates to zero, with
        // Cartesian first moments (8/3,8/3,-8/3) times the amplitude.
        return amplitude*(-1+h*(i+j-k+0.5));
    };
    fields.stage_potential=[&](std::size_t) { return halo.data(); };
    mg::solve_options opts;
    opts.hanawa_mullen=true;
    opts.signed_source=true;
    opts.boundary_multipole_degree=1;
    opts.relative_tolerance=1e-11;
    mg::mesh_solver solver(MPI_COMM_WORLD,opts,mesh,fields);
    for (double scale : {1.0,-0.25,0.0}) {
        amplitude=scale;
        if (!solver.solve().converged) throw std::runtime_error("Signed multigrid solve failed");
        double error=0;
        if (rank==0) for (int i : {-3,n+2}) for (int j=0; j<n; ++j) for (int k=0; k<n; ++k) {
            const double xc=-1+(i+0.5)*h,yc=-1+(j+0.5)*h,zc=-1+(k+0.5)*h;
            double expected=0;
            for (int a=0; a<4; ++a) for (int b=0; b<4; ++b) for (int c=0; c<4; ++c) {
                const double x=xc+0.5*h*dg::node(a),y=yc+0.5*h*dg::node(b),z=zc+0.5*h*dg::node(c);
                const double r2=x*x+y*y+z*z;
                expected-=dg::weight(a)*dg::weight(b)*dg::weight(c)*scale*(x+y-z)/(3*r2*std::sqrt(r2));
            }
            const double actual=halo[((i+3)*w+j+3)*w+k+3];
            error=std::max(error,std::abs(actual-expected));
            if (!std::isfinite(actual)) error=1;
        }
        MPI_Allreduce(MPI_IN_PLACE,&error,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
        if (!rank) std::cout<<"signed dipole boundary error "<<error<<"\n";
        // The isolated H&M ghost potential includes terms through h^4 of
        // the cube average; the independent Gauss integral includes h^6.
        if (error>0.3*std::pow(h/(1+2*h),6))
            throw std::runtime_error("Incorrect signed dipole boundary potential, error "+std::to_string(error));
    }
}

int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    int status=0;
    try {
        const auto coarse=reconstruction_error(0.2),fine=reconstruction_error(0.1);
        std::cout<<"potential and gradient refinement ratios "<<coarse[0]/fine[0]<<" "<<coarse[1]/fine[1]<<"\n";
        if (!(fine[0]<0.1*coarse[0] && fine[1]<0.1*coarse[1]))
            throw std::runtime_error("P3 potential or gradient reconstruction lost order");
        signed_isolated();
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<"\n"; status=1;
    }
    MPI_Finalize();
    return status;
}
