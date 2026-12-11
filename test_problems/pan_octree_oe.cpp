// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/gravity/pan_octree_oe.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#ifdef OCTOTIGER_HAVE_PAN_CUDA
#include <cuda_runtime.h>
#endif

using namespace octotiger::pan_dg;
namespace {
constexpr int width=4;
struct model {
    int n, cells, span;
    std::vector<double> state, equilibrium, gas, scratch;
    explicit model(int size) : n(size),cells(n*n*n),span(modes*cells),
        state(fields*span),equilibrium(2*span),gas(cells,5.0),scratch(fields*span) {}
    octree_oe_block view() {
        return {state.data(),equilibrium.data(),equilibrium.data()+span,gas.data(),scratch.data()};
    }
    void initialize(std::array<int,3> block,bool perturb) {
        for (int c=0;c<cells;++c) {
            const int i=block[0]*n+c/(n*n), j=block[1]*n+(c/n)%n, k=block[2]*n+c%n;
            for (int m=0;m<modes;++m) {
                double rho=m==0 ? 1+0.04*i : 0.001*(m+1);
                double energy=m==0 ? -3+0.01*j : -0.004*(k+m);
                equilibrium[m*cells+c]=rho;
                equilibrium[span+m*cells+c]=energy;
                for (int f=0;f<fields;++f) {
                    const double base=f==0 ? rho : f==4 ? energy : 0.0;
                    const double amplitude=0.009*(f+1)*(i%2 ? 1 : -1)*(k%2 ? 1.0 : 0.6);
                    state[f*span+m*cells+c]=base+(perturb ? amplitude/(m+1) : 0.0);
                }
            }
        }
    }
};

void evaluate(bool cuda) {
    int rank,size;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&size);
    model full(width);
    std::vector<octree_oe_block> full_view{full.view()};
    pan_exchange reference(MPI_COMM_SELF,{{0,false}},{{0,0,0}},0,width);
    const double dx=1.0/width, dt=0.01;
    full.initialize({0,0,0},false);
    const auto equilibrium=full.state;
    apply_octree_oe(MPI_COMM_SELF,reference,full_view,width,dx,2,dt,false);
    if (full.state!=equilibrium) throw std::runtime_error("OE changed the hydrostatic reference");

    full.initialize({0,0,0},true);
    const auto initial=full.state;
    apply_octree_oe(MPI_COMM_SELF,reference,full_view,width,dx,2,dt,false);
    for (int f=0;f<fields;++f) {
        bool damped=false;
        for (int i=0;i<full.span;++i) {
            const int index=f*full.span+i;
            if (i<full.cells && full.state[index]!=initial[index])
                throw std::runtime_error("OE changed a conservative cell average");
            if (i>=full.cells) {
                const double before=std::abs(initial[index]-equilibrium[index]);
                const double after=std::abs(full.state[index]-equilibrium[index]);
                if (after>before+1.e-14) throw std::runtime_error("OE amplified a perturbation");
                damped|=after<0.95*before;
            }
        }
        if (!damped) throw std::runtime_error("OE left a discontinuous component undamped");
    }

    // Repeat the same global mesh split over the eight children. Their faces
    // exercise real exchanges. A two-rank invocation also checks MPI packets.
    std::vector<octotiger::multigrid::mesh_block> nodes;
    std::vector<std::array<int,3>> coords;
    std::vector<model> leaves;
    std::vector<octree_oe_block> views;
    leaves.reserve(8);
    for (int pos=0;pos<9;++pos) if (pos*size/9==rank) {
        nodes.push_back({pos,pos==0});
        const int id=std::max(0,pos-1);
        coords.push_back({id&1,(id>>1)&1,(id>>2)&1});
        if (pos==0) { views.push_back({}); continue; }
        auto& leaf=leaves.emplace_back(width/2);
        leaf.initialize(coords.back(),true);
        views.push_back(leaf.view());
    }
    pan_exchange divided(MPI_COMM_WORLD,nodes,coords,1,width/2);
    apply_octree_oe(MPI_COMM_WORLD,divided,views,width/2,dx,2,dt,cuda);
    double error=0;
    for (std::size_t node=0;node<nodes.size();++node) {
        if (!views[node].state) continue;
        const int n=width/2;
        for (int i=0;i<n;++i) for (int j=0;j<n;++j) for (int k=0;k<n;++k) {
            const auto& x=coords[node];
            const int src=((x[0]*n+i)*width+x[1]*n+j)*width+x[2]*n+k;
            for (int m=0;m<fields*modes;++m)
                error=std::max(error,std::abs(views[node].state[((m*n+i)*n+j)*n+k]-full.state[m*full.cells+src]));
        }
    }
    MPI_Allreduce(MPI_IN_PLACE,&error,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    if (rank==0) std::printf("OE decomposition error %.3e\n",error);
    if (error>3.e-13) throw std::runtime_error("Inconsistent shared-face OE damping");
}
}
int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    const bool cuda=argc==2 && std::string(argv[1])=="--cuda";
    int status=0;
    if (cuda) {
#ifdef OCTOTIGER_HAVE_PAN_CUDA
        int devices=0;
        if (cudaGetDeviceCount(&devices)!=cudaSuccess || devices==0) status=77;
#else
        status=77;
#endif
    }
    MPI_Allreduce(MPI_IN_PLACE,&status,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    try { if (!status) evaluate(cuda); }
    catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); status=1; }
    MPI_Finalize();
    return status;
}
