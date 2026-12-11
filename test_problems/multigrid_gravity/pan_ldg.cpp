// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/gravity/pan_ldg_octree.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>

namespace dg=octotiger::pan_dg;
namespace {
double polynomial(double x,double y,double z) { return 0.7+x*x*x+y*z+0.2*x; }

// Probe true matrix diagonals with individual basis functions on an
// isolated block, covering its interior, wall faces, edges and corner.
bool check_diagonal() {
    constexpr int n=3,cells=n*n*n,span=dg::modes*cells;
    constexpr double inv_dx=7.;
    dg::ldg_octree_traces traces{};
    std::vector<double> phi(span,0),gradient(3*span);
    for (int mask=0;mask<8;++mask) for (int m=0;m<dg::modes;++m) {
        const int cell=((1+(mask&1))*n+1+((mask>>1)&1))*n+1+(mask>>2);
        phi[m*cells+cell]=1;
        for (int d=0;d<3;++d) for (int k=0;k<dg::modes;++k) for (int c=0;c<cells;++c)
            gradient[d*span+k*cells+c]=dg::octree_ldg_gradient(phi.data(),traces,n,inv_dx,c,k,d);
        const double diag=dg::octree_ldg_action(phi.data(),gradient.data(),traces,n,inv_dx,cell,m);
        if (std::abs(diag*dg::octree_ldg_inverse_diagonal(m,inv_dx,mask)-1)>1e-13) return false;
        phi[m*cells+cell]=0;
    }
    return true;
}

template<int n>
int check(MPI_Comm comm,int rank,int size,bool adaptive,bool cuda) {
    constexpr int cells=n*n*n,span=dg::modes*cells;
    const int finest=adaptive ? 2 : 1;
    const double finest_dx=std::ldexp(2./n,-finest);
    std::vector<octotiger::multigrid::mesh_block> blocks;
    std::vector<std::array<int,3>> coordinates;
    std::vector<int> levels;
    int position=0;
    auto add=[&](auto&& self,std::array<int,3> loc,int level)->void {
        const bool refined=level==0 || (adaptive && level==1 && loc==std::array<int,3>{0,0,0});
        const int id=position++;
        if (id*size/(adaptive ? 17 : 9)==size-1-rank) {
            blocks.push_back({id,refined});
            coordinates.push_back(loc);
            levels.push_back(level);
        }
        if (refined) for (int child=0;child<8;++child)
            self(self,{2*loc[0]+(child&1),2*loc[1]+((child>>1)&1),2*loc[2]+(child>>2)},level+1);
    };
    add(add,{0,0,0},0);
    const auto count=blocks.size();
    std::vector<std::vector<double>> memory(count);
    std::vector<const double*> rhs(count);
    std::vector<double*> phi(count),g(count);
    std::vector<std::array<const double*,6>> wall(count);
    std::vector<dg::octree_rhs_input> inputs(count);
    dg::pan_exchange halo(comm,blocks,coordinates,finest,n);
    dg::octree_ldg solver(comm,halo,n,finest_dx,coordinates,finest,blocks,cuda,levels);
    double errors[3]={};
    for (int test=0;test<2;++test) {
        for (std::size_t b=0;b<count;++b) if (!blocks[b].refined) {
            const double dx=std::ldexp(2./n,-levels[b]);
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
                if (coordinates[b][d] != ((side&1) ? (1<<levels[b])-1 : 0)) continue;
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
            const double dx=std::ldexp(2./n,-levels[b]);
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
    // The coarse-face restriction must be the physical mass transpose of
    // subdivision. Check symmetry for discontinuous, non-polynomial data.
    std::vector<std::vector<double>> a(count),u(count),v(count);
    for (std::size_t b=0;b<count;++b) if (!blocks[b].refined) {
        a[b].resize(span); u[b].resize(span); v[b].resize(span);
        for (int k=0;k<span;++k) {
            const double coord=k+span*blocks[b].position;
            u[b][k]=std::sin(0.17*coord);
            v[b][k]=std::cos(0.13*coord+0.6);
        }
    }
    auto apply=[&](const auto& field) {
        for (std::size_t b=0;b<count;++b) if (!blocks[b].refined) inputs[b].phi=field[b].data();
        halo.fill(inputs,6,7);
        for (int phase=0;phase<2;++phase) {
            if (phase) halo.fill(inputs,7,8);
            for (std::size_t b=0;b<count;++b) if (!blocks[b].refined) {
                dg::ldg_octree_traces traces{};
                std::copy_n(inputs[b].ghost,6,traces.ghost);
                const double inv_dx=std::ldexp(n*0.5,levels[b]);
                for (int m=0;m<dg::modes;++m) for (int c=0;c<cells;++c) {
                    const int k=m*cells+c;
                    if (phase) a[b][k]=dg::octree_ldg_action(field[b].data(),g[b],traces,n,inv_dx,c,m);
                    else for (int d=0;d<3;++d)
                        g[b][d*span+k]=dg::octree_ldg_gradient(field[b].data(),traces,n,inv_dx,c,m,d);
                }
            }
        }
    };
    double pair[2]{};
    for (int i=0;i<2;++i) {
        apply(i ? v : u);
        for (std::size_t b=0;b<count;++b) if (!blocks[b].refined) {
            const double volume=std::pow(std::ldexp(2./n,-levels[b]),3);
            for (int m=0;m<dg::modes;++m) for (int c=0;c<cells;++c) {
                const auto k=m*cells+c;
                pair[i]+=volume*(i ? u[b][k] : v[b][k])*a[b][k]/dg::inv_mass(m);
            }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE,pair,2,MPI_DOUBLE,MPI_SUM,comm);
    const double asymmetry=std::abs(pair[0]-pair[1])/(1+std::abs(pair[0])+std::abs(pair[1]));
    MPI_Allreduce(MPI_IN_PLACE,errors,3,MPI_DOUBLE,MPI_MAX,comm);
    if (!rank) std::printf("%s n=%d: cubic recovery %.3g, maximum true residual %.3g, pure dipole response %.3g, symmetry %.3g\n",
        adaptive ? "AMR" : "uniform",n,errors[0],errors[1],errors[2],asymmetry);
    return !(errors[0]<3e-9 && errors[1]<5e-8 && errors[2]>1e-5 && asymmetry<1e-11);
}
}
int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    int rank,size;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&size);
    const bool cuda=argc==2 && std::strcmp(argv[1],"--cuda")==0;
    int result=!check_diagonal();
    result|=check<3>(MPI_COMM_WORLD,rank,size,false,cuda);
    result|=check<3>(MPI_COMM_WORLD,rank,size,true,cuda);
    result|=check<4>(MPI_COMM_WORLD,rank,size,true,cuda);
    MPI_Finalize();
    return result;
}
