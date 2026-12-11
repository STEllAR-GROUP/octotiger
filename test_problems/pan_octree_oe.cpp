// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/gravity/pan_octree_oe.hpp"
#include <algorithm>
#include "octotiger/unitiger/pan_octree_oe_kernel.hpp"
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

    // A bound surface cell can have negative recovered gas energy while
    // its independently advected entropy tracer supplies positive pressure.
    model cold(width);
    cold.initialize({0,0,0},true);
    cold.state.resize((fields+1)*cold.span);
    std::fill(cold.gas.begin(),cold.gas.end(),-1.0);
    for (int m=0;m<modes;++m) for (int c=0;c<cold.cells;++c)
        cold.state[fields*cold.span+m*cold.cells+c]=m ? 0.002/(1+m) : 0.5;
    auto cold_block=cold.view();
    cold_block.dual_energy=true;
    const auto cold_initial=cold.state;
    apply_octree_oe(MPI_COMM_SELF,reference,{cold_block},width,dx,2,dt,cuda);
    bool tau_damped=false;
    for (int f=0;f<=fields;++f) for (int c=0;c<cold.cells;++c) {
        const auto at=f*cold.span+c;
        if (cold.state[at]!=cold_initial[at])
            throw std::runtime_error("Dual-energy OE changed a conserved mean");
    }
    for (int i=cold.cells;i<cold.span;++i) {
        const double now=cold.state[fields*cold.span+i],before=cold_initial[fields*cold.span+i];
        if (!(now>=0 && now<=before)) throw std::runtime_error("Invalid OE entropy damping");
        tau_damped|=now<before;
    }
    if (!tau_damped) throw std::runtime_error("OE did not damp the entropy tracer");

    // The linear limiter also reconstructs a pressure slope from tau when
    // the conservative subtraction fails. Its CPU and CUDA paths carry the
    // same sixth component through the troubled-cell update.
    cold.gas.resize(cold.span);
    cold.state=cold_initial;
    for (int c=0;c<cold.cells;++c) cold.gas[10*cold.cells+c]=2.0;
    cold_block=cold.view();
    cold_block.dual_energy=true;
    cold_block.gas_energy_eq=nullptr;
    apply_octree_linear(MPI_COMM_SELF,reference,{cold_block},width,2,cuda);
    for (int c=0;c<cold.cells;++c) for (int m=0;m<modes;++m) {
        const auto i=(fields*modes+m)*cold.cells+c;
        if (!std::isfinite(cold.state[i]) || (m==0 && cold.state[i]!=cold_initial[i])
                || (m>=4 && cold.state[i]!=0))
            throw std::runtime_error("Invalid dual-energy linear entropy reconstruction");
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
// A single smooth physical cubic has zero jumps through its third derivative
// when viewed from either side of a nonconforming face, in either cell size.
void smooth_amr(bool cuda) {
    int rank,ranks;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    constexpr int n=3,cells=n*n*n;
    std::vector<octotiger::multigrid::mesh_block> nodes;
    std::vector<std::array<int,3>> coords;
    std::vector<int> levels;
    std::vector<std::vector<double>> data;
    std::vector<octree_rhs_input> input;
    for (int pos=0;pos<17;++pos) if (pos*ranks/17==rank) {
        const int level=pos==0?0:pos>=2 && pos<10?2:1;
        const int k=pos<2?0:pos<10?pos-2:pos-9;
        nodes.push_back({pos,pos<2});levels.push_back(level);
        coords.push_back({k&1,(k>>1)&1,(k>>2)&1});
        input.emplace_back();data.emplace_back();
        if (pos<2) continue;
        const double h=1.0/(n*(1<<level));
        auto& u=data.back();
        u.resize(fields*modes*cells);
        input.back().gas=u.data();
        for (int c=0;c<cells;++c) {
            int at[]={c/n/n,c/n%n,c%n};
            for (int i=0;i<nq;++i) for (int j=0;j<nq;++j) for (int k=0;k<nq;++k) {
                const double ref[]={node(i),node(j),node(k)};
                double x[3];
                for (int a=0;a<3;++a) x[a]=h*(coords.back()[a]*n+at[a]+0.5*(1+ref[a]));
                const double poly=x[0]*x[1]*x[2]+x[1]*x[1]*x[0]+x[2]*x[2]*x[2]+x[0];
                const double w=poly*weight(i)*weight(j)*weight(k)*0.125;
                for (int m=0;m<modes;++m)
                    u[m*cells+c]+=inv_mass(m)*basis(m,ref[0],ref[1],ref[2])*w;
            }
        }
    }
    pan_exchange ex(MPI_COMM_WORLD,nodes,coords,2,n,levels);
    ex.fill_oe(input);
    double error=0;
    for (std::size_t b=0;b<input.size();++b) if (input[b].gas) {
        oe_faces faces{};
        faces.outflow=true;
        faces.inverse[0]=1;
        std::copy_n(input[b].ghost,6,faces.ghost);
        std::copy_n(input[b].finer,6,faces.finer);
        for (int a=0;a<3;++a) for (int f=0;f<(n+1)*n*n;++f) {
            double jump[4];
            oe_face(input[b].gas,faces,n,a,f,jump);
            for (double value:jump) error=std::max(error,std::abs(value));
        }
#ifdef OCTOTIGER_HAVE_PAN_CUDA
        if (cuda) {
            std::vector<double> wave(3*cells,1.0),factors(3*cells);
            octree_oe_factors_cuda(input[b].gas,faces,wave.data(),n,0.1,factors.data());
            for (double value:factors) error=std::max(error,std::abs(value));
        }
#endif
    }
    MPI_Allreduce(MPI_IN_PLACE,&error,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    if (!rank) std::printf("Smooth coarse/fine P3 derivative jump %.3e\n",error);
    if (error>2e-11) throw std::runtime_error("Incorrect OE coarse/fine derivative scaling");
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
    try { if (!status) {evaluate(cuda);smooth_amr(cuda);} }
    catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); status=1; }
    MPI_Finalize();
    return status;
}
