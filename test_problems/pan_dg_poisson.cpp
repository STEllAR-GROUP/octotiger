// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_dg.hpp"
#include "octotiger/unitiger/pan_dg_poisson.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {
using namespace octotiger::pan_dg;
struct errors {
    double potential=0, gradient=0;
};

// On [0,2]^3 take phi=sin(pi*(x+y-z)), with an arbitrary constant added
// to the Poisson source. This probes all three gradient signs, the removal
// of the spatial mean, and the accuracy of the P3 field inside every cell.
errors smooth_wave(int n) {
    const auto cells=cell_count(n), count=modes*cells;
    const double dx=2.0/n, pi=std::acos(-1.);
    auto rhs=allocate_field(count), phi=allocate_field(count), grad=allocate_field(3*count);
    std::fill_n(rhs.get(),count,0.);
    auto quadrature = [&](auto visit) {
        for (int i=0; i<nq; ++i) for (int j=0; j<nq; ++j) for (int k=0; k<nq; ++k) {
            const double offset=0.5*(1+node(i)+node(j)-node(k));
            const double w=weight(i)*weight(j)*weight(k)/8;
            std::array<double,modes> values;
            for (int m=0; m<modes; ++m) values[m]=basis(m,node(i),node(j),node(k));
            for (int x=0; x<n; ++x) for (int y=0; y<n; ++y) for (int z=0; z<n; ++z) {
                const double phase=pi*dx*(x+y-z+offset);
                visit((x*n+y)*n+z,phase,w,values);
            }
        }
    };
    quadrature([&](int c,double phase,double w,const auto& values) {
        const double source=-3*pi*pi*std::sin(phase);
        for (int m=0; m<modes; ++m) rhs[m*cells+c]+=inv_mass(m)*w*source*values[m];
    });
    for (std::size_t c=0; c<cells; ++c) rhs[c]+=13.5;
    periodic_poisson(n,dx).solve(rhs.get(),phi.get(),grad.get());
    const double mean=double(std::accumulate(phi.get(),phi.get()+cells,0.L)/cells);
    if (!(std::abs(mean)<1e-13)) throw std::runtime_error("incorrect potential gauge");

    errors result;
    quadrature([&](int c,double phase,double w,const auto& values) {
        auto error=[&](const double* field,double exact) {
            double numerical=0;
            for (int m=0; m<modes; ++m) numerical+=field[m*cells+c]*values[m];
            const double delta=numerical-exact;
            return w*delta*delta;
        };
        result.potential+=error(phi.get(),std::sin(phase));
        const double derivative=pi*std::cos(phase);
        for (int d=0; d<3; ++d)
            result.gradient+=error(grad.get()+d*count,d==2 ? -derivative : derivative);
    });
    return {std::sqrt(result.potential/cells),std::sqrt(result.gradient/(3*cells))};
}
}

int main() {
    const auto coarse=smooth_wave(4), fine=smooth_wave(8);
    std::cout << "RMS potential " << coarse.potential << " -> " << fine.potential
              << ", gradient " << coarse.gradient << " -> " << fine.gradient << '\n';
    return !(fine.potential<0.003 && fine.gradient<0.030
          && fine.potential*10<coarse.potential && fine.gradient*6<coarse.gradient);
}
