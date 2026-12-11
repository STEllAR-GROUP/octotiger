// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/gravity/pan_exchange.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#ifdef OCTOTIGER_HAVE_PAN_CUDA
#include <cuda_runtime.h>
#endif

using namespace octotiger::pan_dg;
namespace {
constexpr int n=3,cells=n*n*n,span=modes*cells;
using rhs_fn=void (*)(const octree_rhs_input&,double*,double*);

void check(bool cuda,int rank,int ranks) {
    // Refine the negative corner of a level-one mesh. Odd n puts a parent
    // cell astride the quadrant boundary and exercises partial MPI packets.
    std::vector<octotiger::multigrid::mesh_block> nodes;
    std::vector<std::array<int,3>> xyz;
    std::vector<int> levels;
    for (int pos=0;pos<17;++pos) if (pos*ranks/17==rank) {
        nodes.push_back({pos,pos<2});
        const int k=pos<2 ? 0 : pos<10 ? pos-2 : pos-9;
        xyz.push_back({k&1,(k>>1)&1,(k>>2)&1});
        levels.push_back(pos==0 ? 0 : pos>=2 && pos<10 ? 2 : 1);
    }
    pan_exchange exchange(MPI_COMM_WORLD,nodes,xyz,2,n,levels);
    std::vector<octree_rhs_input> in(nodes.size());
    // Evaluate the limiter's neighboring primitive means for a linear
    // coordinate field. Across a coarse face the area-weighted mean samples
    // the same tangential physical center, with the fine normal center.
    std::vector<std::vector<double>> primitive(nodes.size());
    for (std::size_t b=0;b<nodes.size();++b) if (!nodes[b].refined) {
        auto& data=primitive[b];data.resize(fields*cells);
        const double h=1.0/(n*(1<<levels[b]));
        for (int c=0;c<cells;++c) {
            const int at[]={c/n/n,c/n%n,c%n};
            for (int f=0;f<fields;++f) data[f*cells+c]=(xyz[b][f%3]*n+at[f%3]+0.5)*h;
        }
        in[b].gas=data.data();
    }
    exchange.fill_means(in);
    double mean_error=0;
    for (std::size_t b=0;b<nodes.size();++b) if (!nodes[b].refined) {
        const double h=1.0/(n*(1<<levels[b]));
        for (int side=0;side<6;++side) if (in[b].ghost[side]) {
            const int axis=side/2,t=(axis+1)%3,bt=(axis+2)%3;
            const double other_h=h*(in[b].finer[side]?0.5:in[b].coarser[side]?2:1);
            for (int i=0;i<n;++i) for (int j=0;j<n;++j) {
                double x[3];
                x[axis]=(xyz[b][axis]*n+((side&1)?n:0))*h+((side&1)?0.5:-0.5)*other_h;
                x[t]=(xyz[b][t]*n+i+0.5)*h;x[bt]=(xyz[b][bt]*n+j+0.5)*h;
                if (in[b].coarser[side]) for (int d:{t,bt}) x[d]=(std::floor(x[d]/other_h)+0.5)*other_h;
                for (int f=0;f<fields;++f)
                    mean_error=std::max(mean_error,std::abs(x[f%3]-in[b].ghost[side][(f*n+i)*n+j]));
            }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE,&mean_error,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    if (mean_error>2e-15) throw std::runtime_error("incorrect AMR limiter mean");
    // Use a physical linear field to distinguish the maximum of the four
    // fine neighbors from their mean at an AMR face.
    for (std::size_t b=0;b<nodes.size();++b) if (!nodes[b].refined) {
        auto& data=primitive[b];
        for (int c=0;c<cells;++c) data[c]+=data[cells+c]+data[2*cells+c];
        in[b].energy=data.data();
    }
    exchange.fill_energy_max(in);
    double max_error=0;
    for (std::size_t b=0;b<nodes.size();++b) if (!nodes[b].refined) {
        const double h=1.0/(n*(1<<levels[b]));
        for (int side=0;side<6;++side) if (in[b].ghost[side]) {
            const int a=side/2,t=(a+1)%3,u=(a+2)%3;
            const double neighbor_h=h*(in[b].finer[side] ? 0.5 : in[b].coarser[side] ? 2 : 1);
            for (int i=0;i<n;++i) for (int j=0;j<n;++j) {
                const double normal=(xyz[b][a]*n+((side&1)?n:0))*h+((side&1)?0.5:-0.5)*neighbor_h;
                auto tangential=[&](int axis,int ij) {
                    const double center=(xyz[b][axis]*n+ij+0.5)*h;
                    if (in[b].coarser[side]) return (std::floor(center/neighbor_h)+0.5)*neighbor_h;
                    return center+(in[b].finer[side] ? 0.25*h : 0.0);
                };
                const double expected=normal+tangential(t,i)+tangential(u,j);
                max_error=std::max(max_error,std::abs(in[b].ghost[side][i*n+j]-expected));
            }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE,&max_error,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    if (max_error>3.e-15) throw std::runtime_error("incorrect AMR dual-energy synchronization maximum");
    std::vector<std::vector<double>> storage(nodes.size());
    std::vector<double> rhs(fields*span),mass(span),host(fields*span);
    rhs_fn assemble=octree_rhs_simd;
#ifdef OCTOTIGER_HAVE_PAN_CUDA
    if (cuda) assemble=octree_rhs_cuda;
#endif
    struct retained {subcell_layout layout;std::vector<double> state,rhs;};
    std::vector<retained> fv(nodes.size());
    for (int test=0;test<13;++test) {
        const bool dual=test>=11;
        const int nf=fields+int(dual);
        rhs.resize(nf*span); host.resize(nf*span);
        const int scenario=test<5 ? test : test==5 ? 3 : test==7 ? 2 : 1;
        // 0 = discontinuous polynomial equilibrium on every interface,
        // 1 = nonstationary discontinuous data, 2 = uniform diode-outflow test.
        double defects[fields]{},balance=0,parity=0,escape=0;
        for (std::size_t b=0;b<nodes.size();++b) if (!nodes[b].refined) {
            auto& s=storage[b];
            s.assign(16*span,0.0);
            auto& v=in[b];
            v.gas=s.data(); v.energy=v.gas+4*span; v.rho_eq=v.gas+5*span; v.p_eq=v.gas+6*span;
            v.phi=v.gas+7*span; v.g=v.gas+8*span; v.delta_g=v.gas+11*span;
            v.phi_dot=v.gas+14*span; v.g_dot=v.g; v.n=n;
            v.dx=1.0/(n*(1<<levels[b])); v.gamma=2; v.four_pi_G=1; v.outflow=true;
            v.has_reference=test<8;
            v.dual_energy=dual;
            if (dual) v.outflow=false;
            if (!v.has_reference) {
                v.rho_eq=v.p_eq=v.eq_energy=v.delta_g=nullptr;
                v.fv={};
            }
            if (scenario>=3) {v.eq_energy=v.gas+6*span;v.gamma=5.0/3.0;}
            else v.eq_energy=nullptr;
            for (int m=0;m<modes;++m) for (int c=0;c<cells;++c) {
                const int i=m*cells+c;
                const double noise=std::sin(0.1+0.79*m+1.22*c+2.36*nodes[b].position);
                const double base=m==0 ? 1 : 0;
                const double shape=scenario==2 ? 0 : (m==0 ? 0.13 : 0.002)*noise;
                s[i]=s[5*span+i]=base+shape;
                s[6*span+i]=scenario==0 ? base*(2+0.1*nodes[b].position)+shape : base;
                if (scenario>=3) {
                    const double scale=nodes[b].position==10 ? 1e-9 : 1.0;
                    s[6*span+i]=scale*(2*base+shape);
                    s[4*span+i]=s[6*span+i];
                    if (scenario==4) s[4*span+i]*=1.0+1.e-10*(1+0.01*c);
                } else if (scenario==0) s[4*span+i]=s[6*span+i];
                else {
                    for (int d=1;d<=3;++d) s[d*span+i]=((d==2 ? -1.0 : 1.0)*d*0.1)*base+shape;
                    s[4*span+i]=3*base+shape;
                    if (scenario==1) {
                        // In the dual cases every node needs tracer pressure. A
                        // constant tracer/mass ratio has the same modal residual.
                        if (dual) {
                            s[5*span+i]=0.375*s[i];
                            s[4*span+i]=-3*base+shape;
                        }
                        s[7*span+i]=0.5*base+shape;
                        s[14*span+i]=0.1*base+0.3*shape;
                        for (int d=0;d<3;++d) s[(8+d)*span+i]=(d-1)*0.12*base+shape;
                    }
                }
            }
        }
        if (test>=5) {
            for (std::size_t b=0;b<nodes.size();++b) if (!nodes[b].refined) {
                auto& v=in[b];auto& data=fv[b];
                auto& l=data.layout;
                l.selected.clear();l.index.assign(cells,-1);
                for (int c=0;c<cells;++c) if ((test!=8 && test!=11 && (c+nodes[b].position)%4==0) || test==7 || test==10) {
                    l.index[c]=int(l.selected.size());l.selected.push_back(c);
                }
                data.state.resize(l.selected.size()*nf*343);
                data.rhs.resize(data.state.size());
                subcell_initialize(v.gas,v.energy,cells,l,v.gamma,data.state.data(),nullptr,dual);
                v.fv={l.index.data(),l.selected.data(),int(l.selected.size()),data.state.data(),
                    nullptr,data.rhs.data()};
            }
            exchange.prepare_fv(in,test>=8,dual);
        }
        exchange.fill(in,0,8,test>=8 && !dual);
        exchange.fill(in,8,10);
        for (std::size_t b=0;b<nodes.size();++b) if (!nodes[b].refined) {
            auto& v=in[b];
            const double* dot=v.phi_dot;
            v.phi_dot=nullptr;
            assemble(v,mass.data(),nullptr);
            v.phi_dot=dot;
            double out[4],energy;
            v.outward_hydro=out;
            assemble(v,rhs.data(),&energy);
            v.outward_hydro=nullptr;
            for (int i=0;i<span;++i) parity=std::max(parity,std::abs(mass[i]-rhs[i]));
            if (dual) for (int i=0;i<span;++i)
                parity=std::max(parity,std::abs(rhs[fields*span+i]-0.375*rhs[i]));
            if (cuda) {
                octree_rhs_simd(v,host.data(),nullptr);
                for (int i=0;i<nf*span;++i) parity=std::max(parity,std::abs(host[i]-rhs[i]));
            }
            for (int f=0;f<fields;++f) {
                for (int c=0;c<cells;++c) defects[f]+=rhs[f*span+c]*(v.dx*v.dx*v.dx);
                defects[f]+=f==4 ? energy : out[f];
            }
            escape+=out[0];
            for (double a:rhs) {
                if (!std::isfinite(a)) throw std::runtime_error("nonfinite Pan mortar residual");
                if (!scenario || scenario>=3) balance=std::max(balance,std::abs(a));
            }
        }
        MPI_Allreduce(MPI_IN_PLACE,defects,fields,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE,&escape,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE,&balance,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE,&parity,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
        double defect=0;
        for (int f=0;f<fields;++f)
            if (f==0 || f==4 || (scenario==1 && test<8) || scenario==2)
                defect=std::max(defect,std::abs(defects[f]));
        // Projected reference-pressure jump terms are nonconservative
        // momentum sources in the first case. Only the residual should vanish.
        if (!rank) std::printf("case %d equilibrium %.3g closure %.3g parity %.3g mass out %.9g\n",
            test,balance,defect,parity,escape);
        if ((!scenario && balance>2e-11) || ((test==3 || test==5) && balance!=0.0) ||
                (scenario==4 && balance<1e-12) || defect>2e-12 ||
                parity>2e-10 ||
                (scenario==2 && std::abs(escape-0.6)>1e-12))
            throw std::runtime_error("Pan AMR mortar conservation or diode failure");
    }
}
}
int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    int rank,ranks,status=0;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    const bool cuda=argc==2 && std::string(argv[1])=="--cuda";
#ifdef OCTOTIGER_HAVE_PAN_CUDA
    int devices=0;
    if (cuda && (cudaGetDeviceCount(&devices)!=cudaSuccess || !devices)) status=77;
#else
    if (cuda) status=77;
#endif
    MPI_Allreduce(MPI_IN_PLACE,&status,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    try { if (!status) check(cuda,rank,ranks); }
    catch (const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());status=1;}
    MPI_Finalize();
    return status;
}
