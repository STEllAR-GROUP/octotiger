// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/gravity/pan_isolated_boundary.hpp"
#include "octotiger/unitiger/pan_dg_octree_rhs.hpp"
#include "src/multigrid_gravity/poisson/spherical_harmonics.hpp"
#include <algorithm>
#include <cmath>

namespace octotiger::pan_dg {
namespace {
constexpr int max_order=multigrid::max_boundary_multipole_degree;
constexpr int terms(int l) { return (l+1)*(l+2)*(l+3)/6; }
constexpr int index(int a,int b,int c) {
    const int l=a+b+c;
    return terms(l-1)+(b+c)*(b+c+1)/2+c;
}
using moment_row=std::array<std::array<double,4>,max_order+1>;

// Average of (center+h ξ)^a P_k(ξ) over [-1,1]. The multiplication
// recurrence is exact even when the requested multipole degree exceeds P3.
moment_row moments(double center,double h,int order) {
    std::array<double,max_order+2> row{},next{};
    row[0]=1;
    moment_row result;
    for (int a=0;a<=order;++a) {
        std::copy_n(row.begin(),4,result[a].begin());
        if (a==order) break;
        for (int k=0;k<=a+1;++k) {
            double raised=(k+1)*row[k+1];
            if (k) raised+=k*row[k-1];
            next[k]=center*row[k]+h*raised/(2*k+1);
        }
        row.swap(next);
    }
    return result;
}

// Homogeneous Cartesian polynomials for real regular solid harmonics.
// Construct the sparse map once; at each solve apply its transpose to the
// integrated Cartesian moments before the single small MPI reduction.
struct term { int cart,harmonic; double coefficient; };
std::vector<term> harmonic_map(int limit) {
    using polynomial=std::vector<double>;
    const int size=terms(limit);
    std::vector<term> result;
    polynomial real(size),imag(size);
    real[0]=1;
    auto shifted=[&](polynomial& dest,const polynomial& src,int l,int x,int y,int z,double scale) {
        for (int a=0;a<=l;++a) for (int b=0;b<=l-a;++b) {
            const int c=l-a-b;
            dest[index(a+x,b+y,c+z)]+=scale*src[index(a,b,c)];
        }
    };
    for (int m=0;m<=limit;++m) {
        if (m) {
            polynomial r(size),i(size);
            shifted(r,real,m-1,1,0,0, 0.5/m);
            shifted(r,imag,m-1,0,1,0,-0.5/m);
            shifted(i,real,m-1,0,1,0, 0.5/m);
            shifted(i,imag,m-1,1,0,0, 0.5/m);
            real.swap(r); imag.swap(i);
        }
        const int components=m ? 2 : 1;
        for (int part=0;part<components;++part) {
            polynomial previous(size),current=part ? imag : real;
            for (int l=m;l<=limit;++l) {
                const int harmonic=l*(l+1)+(part ? -m : m);
                for (int t=terms(l-1);t<terms(l);++t) if (current[t]!=0)
                    result.push_back({t,harmonic,(m ? 2 : 1)*current[t]});
                if (l==limit) break;
                polynomial next(size);
                const int k=l+1;
                const double inv=1.0/(k*k-m*m);
                shifted(next,current,l,0,0,1,(2*k-1)*inv);
                if (l>m) {
                    shifted(next,previous,l-1,2,0,0,-inv);
                    shifted(next,previous,l-1,0,2,0,-inv);
                    shifted(next,previous,l-1,0,0,2,-inv);
                }
                previous.swap(current); current.swap(next);
            }
        }
    }
    return result;
}
template<int L> double value(const double* H,double x,double y,double z) {
    double higher=0;
    const double r=multigrid::detail::sfmm::spherical_singular_harmonic<double,L>(x,y,z,
        [&](int i,double v) { higher+=H[i]*v; });
    if constexpr (L>=1) higher+=(H[3]*x+H[1]*y+H[2]*z)*r*r*r;
    return -(H[0]*r+higher);
}
template<int... L> constexpr auto evaluators(std::integer_sequence<int,L...>) {
    return std::array{&value<L>...};
}
}

struct isolated_dg_boundary::data {
    MPI_Comm comm;
    int degree,n,depth;
    double dx, width;
    const std::vector<std::array<int,3>>& loc;
    std::vector<term> map;
    std::vector<std::vector<moment_row>> axes;
    std::vector<int> level;
    data(MPI_Comm comm,int degree,int depth,int n,double dx,const std::vector<std::array<int,3>>& loc,
        const std::vector<int>& depths)
      : comm(comm),degree(degree),n(n),depth(depth),dx(dx),width(std::ldexp(n*dx,depth)),loc(loc),
        map(harmonic_map(degree)),axes(depth+1),level(depths) {
        if (level.empty()) level.assign(loc.size(),depth);
        if (level.size()!=loc.size()) throw std::invalid_argument("inconsistent Pan boundary geometry");
        for (int l:level) {
            if (l<0 || l>depth) throw std::invalid_argument("invalid Pan boundary level");
            auto& axis=axes[l];
            if (!axis.empty()) continue;
            const int side=n*(1<<l);
            axis.reserve(side);
            for (int i=0;i<side;++i) axis.push_back(moments((i+0.5)/side-0.5,0.5/side,degree));
        }
    }
    bool project(const std::vector<const double*>& source,const std::vector<std::array<double*,6>>& faces) {
        const int cells=n*n*n;
        std::vector<double> raw(terms(degree),0), H((degree+1)*(degree+1)+1,0);
        for (std::size_t leaf=0;leaf<source.size();++leaf) if (source[leaf]) {
            const auto& axis=axes[level[leaf]];
            const double volume_ratio=std::ldexp(1.0,3*(depth-level[leaf]));
            for (int i=0;i<n;++i) for (int j=0;j<n;++j) for (int k=0;k<n;++k) {
                const int cell=(i*n+j)*n+k;
                double rho[modes],norm=0;
                for (int m=0;m<modes;++m) { rho[m]=volume_ratio*source[leaf][m*cells+cell]; norm+=std::abs(rho[m]); }
                if (norm==0) continue;
                H.back()=1;
                const auto& X=axis[loc[leaf][0]*n+i];
                const auto& Y=axis[loc[leaf][1]*n+j];
                const auto& Z=axis[loc[leaf][2]*n+k];
                for (int a=0;a<=degree;++a) {
                    double yz[4][4]{};
                    for (int m=0;m<modes;++m)
                        yz[pan_dg::degree(m,1)][pan_dg::degree(m,2)]+=X[a][pan_dg::degree(m,0)]*rho[m];
                    for (int b=0;b<=degree-a;++b) {
                        double z[4]{};
                        for (int v=0;v<4;++v) for (int w=0;w<4-v;++w) z[w]+=Y[b][v]*yz[v][w];
                        for (int c=0;c<=degree-a-b;++c)
                            raw[index(a,b,c)]+=z[0]*Z[c][0]+z[1]*Z[c][1]+z[2]*Z[c][2]+z[3]*Z[c][3];
                    }
                }
            }
        }
        const double measure=dx*dx*dx/(12.56637061435917295385*width);
        for (const auto& t:map) H[t.harmonic]+=measure*t.coefficient*raw[t.cart];
        int ranks;
        MPI_Comm_size(comm,&ranks);
        if (ranks>1) MPI_Allreduce(MPI_IN_PLACE,H.data(),int(H.size()),MPI_DOUBLE,MPI_SUM,comm);
        static constexpr auto eval=evaluators(std::make_integer_sequence<int,max_order+1>{});
        const bool zero=std::all_of(H.begin(),H.end()-1,[](double x) {return x==0;});
        for (std::size_t leaf=0;leaf<faces.size();++leaf) for (int f=0;f<6;++f) if (auto out=faces[leaf][f]) {
            if (zero) { std::fill_n(out,face_modes*n*n,0.0); continue; }
            const int d=f/2,e=(d+1)%3,h=(d+2)%3;
            const int side=n*(1<<level[leaf]);
            for (int i=0;i<n;++i) for (int j=0;j<n;++j) {
                double coefficients[face_modes]{};
                for (int q=0;q<nq;++q) for (int r=0;r<nq;++r) {
                    double x[3];
                    x[d]=(f%2 ? 0.5 : -0.5);
                    x[e]=(loc[leaf][e]*n+i+0.5*(1+node(q)))/side-0.5;
                    x[h]=(loc[leaf][h]*n+j+0.5*(1+node(r)))/side-0.5;
                    const double v=0.25*weight(q)*weight(r)*eval[degree](H.data(),x[0],x[1],x[2]);
                    for (int b=0;b<4;++b) for (int c=0;c<4-b;++c)
                        coefficients[face_mode(b,c)]+=v*(2*b+1)*(2*c+1)*legendre(b,node(q))*legendre(c,node(r));
                }
                for (int m=0;m<face_modes;++m) out[(m*n+i)*n+j]=coefficients[m];
            }
        }
        return H.back()!=0;
    }
};

isolated_dg_boundary::isolated_dg_boundary(MPI_Comm comm,int degree,int level,int n,double dx,
        const std::vector<std::array<int,3>>& loc,const std::vector<int>& levels)
    : data_(std::make_unique<data>(comm,degree,level,n,dx,loc,levels)) {}
isolated_dg_boundary::~isolated_dg_boundary()=default;
bool isolated_dg_boundary::project(const std::vector<const double*>& source,const std::vector<std::array<double*,6>>& faces) {
    return data_->project(source,faces);
}
}
