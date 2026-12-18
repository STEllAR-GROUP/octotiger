// Distributed under the Boost Software License, Version 1.0.
// Compare Octo-Tiger's n=1.5 STAR gravity to the continuum and direct cell sum.
// Pass the center, scale length, central density, and one or more single-rank
// final.silo.data/0.silo files produced on the same mesh with the same density.
#include "lane_emden_reference.hpp"
#include <silo.h>

#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <utility>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using vec = std::array<double,3>;
constexpr double G = 6.67259e-8; // CGS units in the Silo output.

struct mesh {
    std::array<std::vector<double>,3> x;
    std::vector<double> mass;
    bool operator==(const mesh& other) const { return mass==other.mass && x==other.x; }
};

struct snapshot {
    mesh cells;
    std::vector<vec> g;
};

snapshot load(const char* file) {
    std::unique_ptr<DBfile,decltype(&DBClose)> db(DBOpen(file,DB_UNKNOWN,DB_READ),DBClose);
    if (!db) throw std::runtime_error(std::string("Cannot open ")+file);
    auto* toc=DBGetToc(db.get());
    std::vector<std::string> blocks(toc->dir_names,toc->dir_names+toc->ndir);
    std::sort(blocks.begin(),blocks.end());
    snapshot s;
    for (const auto& block : blocks) {
        if (block.empty() || block.find_first_not_of("01234567")!=std::string::npos) continue;
        std::unique_ptr<DBquadmesh,decltype(&DBFreeQuadmesh)> grid(
            DBGetQuadmesh(db.get(),(block+"/quadmesh").c_str()),DBFreeQuadmesh);
        if (!grid || grid->ndims!=3 || grid->datatype!=DB_DOUBLE || grid->coordtype!=DB_COLLINEAR)
            throw std::runtime_error("Invalid leaf grid "+block);
        const int nx=grid->dims[0]-1, ny=grid->dims[1]-1, nz=grid->dims[2]-1;
        const auto field=[&](const char* name) {
            std::unique_ptr<DBquadvar,decltype(&DBFreeQuadvar)> v(
                DBGetQuadvar(db.get(),(block+"/"+name).c_str()),DBFreeQuadvar);
            if (!v || v->datatype!=DB_DOUBLE || v->nels!=nx*ny*nz || v->nvals!=1)
                throw std::runtime_error("Invalid leaf field "+block+"/"+name);
            return v;
        };
        const auto rho=field("rho_1"), gx=field("gx"), gy=field("gy"), gz=field("gz");
        for (int k=0;k<nz;++k) for (int j=0;j<ny;++j) for (int i=0;i<nx;++i) {
            const int q=i+nx*(j+ny*k);
            const std::array<int,3> index{i,j,k};
            double volume=1;
            for (int d=0;d<3;++d) {
                const auto* axis=static_cast<const double*>(grid->coords[d])+index[d];
                s.cells.x[d].push_back((axis[0]+axis[1])/2);
                volume*=axis[1]-axis[0];
            }
            s.cells.mass.push_back(static_cast<double*>(rho->vals[0])[q]*volume);
            s.g.push_back({static_cast<double*>(gx->vals[0])[q],static_cast<double*>(gy->vals[0])[q],
                static_cast<double*>(gz->vals[0])[q]});
        }
    }
    if (s.g.empty()) throw std::runtime_error("No leaf fields in snapshot");
    return s;
}

// Accumulate short double-precision source blocks in long double.
vec direct(const mesh& cells, std::size_t target) {
    std::array<long double,3> sum{};
    for (std::size_t start=0;start<cells.mass.size();start+=128) {
        const auto stop=std::min(start+128,cells.mass.size());
        double ax=0, ay=0, az=0;
        #pragma omp simd reduction(+:ax,ay,az)
        for (std::size_t j=start;j<stop;++j) {
            const double x=cells.x[0][j]-cells.x[0][target], y=cells.x[1][j]-cells.x[1][target];
            const double z=cells.x[2][j]-cells.x[2][target];
            const double r2=x*x+y*y+z*z+(j==target);
            const double factor=(j==target ? 0.0 : cells.mass[j])/(r2*std::sqrt(r2));
            ax+=factor*x; ay+=factor*y; az+=factor*z;
        }
        sum[0]+=ax; sum[1]+=ay; sum[2]+=az;
    }
    return {double(G*sum[0]),double(G*sum[1]),double(G*sum[2])};
}

template<class Reference>
double error(const std::vector<double>& mass, const vec* values, Reference reference) {
    long double numerator=0, denominator=0;
    for (std::size_t i=0;i<mass.size();++i) {
        const vec ref=reference(i);
        for (int d=0;d<3;++d) {
            const long double delta=values[i][d]-ref[d];
            numerator+=mass[i]*delta*delta;
            denominator+=static_cast<long double>(mass[i])*ref[d]*ref[d];
        }
    }
    const double relative=std::sqrt(numerator/denominator);
    if (!std::isfinite(relative)) throw std::runtime_error("Nonfinite acceleration comparison");
    return relative;
}
} // namespace

int main(int argc, char** argv) {
    if (argc<7) {
        std::cerr << "Usage: compare_gravity cx cy cz alpha central_density file.silo [file.silo ...]\n";
        return 2;
    }
    const vec center{std::stod(argv[1]),std::stod(argv[2]),std::stod(argv[3])};
    const double alpha=std::stod(argv[4]), rho=std::stod(argv[5]);
    if (!(alpha>0 && rho>0)) throw std::invalid_argument("Expected positive scale and density");
    const gravity_reference::lane_emden_three_halves profile;
    const double mass_scale=4*std::acos(-1.0)*rho*alpha*alpha*alpha;
    auto first=load(argv[6]);
    const mesh cells=std::move(first.cells);
    const auto analytic=[&](std::size_t i) {
        vec x;
        for (int d=0;d<3;++d) x[d]=cells.x[d][i]-center[d];
        const double r=std::hypot(x[0],x[1],x[2]);
        const double factor=r ? -G*mass_scale*profile.at(r/alpha)[1]/(r*r*r) : 0;
        return vec{factor*x[0],factor*x[1],factor*x[2]};
    };
    const auto n=cells.mass.size();
    std::unique_ptr<vec[]> discrete(new vec[n]);
#ifndef NDEBUG
    const double poison=std::numeric_limits<double>::signaling_NaN();
    std::fill_n(discrete.get(),n,vec{poison,poison,poison});
#endif
    #pragma omp parallel for schedule(static)
    for (std::size_t i=0;i<n;++i) discrete[i]=direct(cells,i);
    std::cout << std::setprecision(14) << "direct_vs_analytic " << error(cells.mass,discrete.get(),analytic)
        << "\nfile fmm_vs_direct fmm_vs_analytic\n";
    for (int f=6;f<argc;++f) {
        auto s=f==6 ? std::move(first) : load(argv[f]);
        if (f!=6 && !(s.cells==cells)) throw std::runtime_error("Mesh or density differs across snapshots");
        std::cout << argv[f] << ' ' << error(cells.mass,s.g.data(),[&](std::size_t i){return discrete[i];})
            << ' ' << error(cells.mass,s.g.data(),analytic) << '\n';
    }
}
