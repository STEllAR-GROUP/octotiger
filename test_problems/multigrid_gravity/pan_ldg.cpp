// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/gravity/pan_ldg_octree.hpp"
#include <cmath>
#include <cstdio>

namespace dg=octotiger::pan_dg;
namespace {
double polynomial(double x,double y,double z) { return 0.7+x*x*x+y*z+0.2*x; }

int check(MPI_Comm comm,int rank,int size) {
    constexpr int n=3,cells=n*n*n,span=dg::modes*cells;
    constexpr double dx=1.0/n;
    std::vector<octotiger::multigrid::mesh_block> blocks;
    std::vector<std::array<int,3>> coordinates;
    for (int i=0;i<9;++i) if (i*size/9==size-1-rank) {
        blocks.push_back({i,i==0});
        const int child=i-1;
        coordinates.push_back({child&1,(child>>1)&1,(child>>2)&1});
    }
    const auto count=blocks.size();
    std::vector<std::vector<double>> memory(count);
    std::vector<const double*> rhs(count);
    std::vector<double*> phi(count),g(count);
    std::vector<std::array<const double*,6>> wall(count);
    std::vector<dg::octree_rhs_input> inputs(count);
    dg::pan_exchange halo(comm,blocks,coordinates,1,n);
    dg::octree_ldg solver(comm,halo,n,dx,coordinates,1,blocks);
    double errors[3]={};
    for (int test=0;test<2;++test) {
        for (std::size_t b=0;b<count;++b) if (!blocks[b].refined) {
            memory[b].assign(5*span+6*dg::face_modes*n*n,0.);
            auto* source=memory[b].data();
            rhs[b]=source; phi[b]=source+span; g[b]=source+2*span;
            auto center=[&](int d,int k){return -1.+(coordinates[b][d]*n+k+0.5)*dx;};
            for (int c=0;c<cells;++c) {
                if (test==0) source[c]=6*center(0,c/(n*n));
                source[c+cells]=test==0 ? 3*dx : (c%2 ? 0.8 : -1.0);
            }
            if (test==0) for (int side=0;side<6;++side) {
                const int d=side/2,t=(d+1)%3,u=(d+2)%3;
                if (coordinates[b][d]!=(side&1)) continue;
                auto* face=source+5*span+side*dg::face_modes*n*n;
                wall[b][side]=face;
                for (int i=0;i<n;++i) for (int j=0;j<n;++j)
                    for (int a=0;a<4;++a) for (int f=0;f<4-a;++f) {
                        double sum=0;
                        for (int q=0;q<dg::nq;++q) for (int s=0;s<dg::nq;++s) {
                            double x[3];
                            x[d]=(side&1) ? 1.0 : -1.0;
                            x[t]=center(t,i)+0.5*dx*dg::node(q); x[u]=center(u,j)+0.5*dx*dg::node(s);
                            sum+=dg::weight(q)*dg::weight(s)*dg::legendre(a,dg::node(q))*
                                dg::legendre(f,dg::node(s))*polynomial(x[0],x[1],x[2]);
                        }
                        face[(dg::face_mode(a,f)*n+i)*n+j]=0.25*(2*a+1)*(2*f+1)*sum;
                    }
            } else wall[b].fill(nullptr);
        }
        solver.solve(rhs,phi,g,wall);
        for (std::size_t b=0;b<count;++b) { inputs[b].phi=phi[b]; inputs[b].g=g[b]; }
        halo.fill(inputs,6,7); halo.fill(inputs,7,8);
        for (std::size_t b=0;b<count;++b) if (!blocks[b].refined) {
            dg::ldg_octree_traces t;
            for (int side=0;side<6;++side) { t.ghost[side]=inputs[b].ghost[side]; t.wall[side]=wall[b][side]; }
            for (int c=0;c<cells;++c) {
                const double x=-1+(coordinates[b][0]*n+c/(n*n)+0.5)*dx;
                const double y=-1+(coordinates[b][1]*n+c/n%n+0.5)*dx;
                const double z=-1+(coordinates[b][2]*n+c%n+0.5)*dx;
                if (test==0) {
                    errors[0]=std::max(errors[0],std::abs(phi[b][c]-polynomial(x,y,z)-x*dx*dx/4));
                    errors[0]=std::max(errors[0],std::abs(g[b][c]-(3*x*x+dx*dx/4+0.2)));
                } else errors[2]=std::max(errors[2],std::abs(phi[b][cells+c]));
                for (int m=0;m<dg::modes;++m)
                    errors[1]=std::max(errors[1],std::abs(rhs[b][m*cells+c]+
                        dg::octree_ldg_action(phi[b],g[b],t,n,1/dx,c,m)));
            }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE,errors,3,MPI_DOUBLE,MPI_MAX,comm);
    if (!rank) std::printf("cubic recovery %.3g, maximum true residual %.3g, pure dipole response %.3g\n",
        errors[0],errors[1],errors[2]);
    return !(errors[0]<3e-9 && errors[1]<5e-8 && errors[2]>1e-5);
}
}
int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    int rank,size;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&size);
    int result=check(MPI_COMM_WORLD,rank,size);
    MPI_Finalize();
    return result;
}
