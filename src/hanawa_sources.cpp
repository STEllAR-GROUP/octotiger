#include "octotiger/grid.hpp"
#include "octotiger/gravity/hanawa_sources.hpp"
#include "octotiger/gravity/hanawa_mass.hpp"
#include "octotiger/options.hpp"

namespace {
using faces = octotiger::hanawa::mass_faces<INX>;
static_assert(H_BW==3, "Update the hydro density stride when changing the hydro halo");

template<int d>
void accumulate(const double* phi, const double* density, const double* mass,
        const std::vector<std::vector<double>>& x, double h, double omega,
        std::vector<std::vector<double>>& rhs) {
    constexpr int a=(d+1)%3, b=(d+2)%3;
    const double inv_h=1./h;
    double* force=rhs[sx_i+d].data();
    double* energy=rhs[egas_i].data();
    double* torque_a=rhs[lx_i+a].data();
    double* torque_b=rhs[lx_i+b].data();
    for(int i=0; i<INX; ++i) for(int j=0; j<INX; ++j) {
        const int row=grid::hanawa_potential_index(i,j,0), f=faces::index(i,j,0);
        const int c=h0index(i,j,0);
#pragma omp simd
        for(int k=0; k<INX; ++k) {
            const auto s=octotiger::hanawa::source<d,INX>(
                phi+row+k,density+row+k,mass+f+k,inv_h,h);
            const double ta=x[b][row+k]*s.force+s.moment_a;
            const double tb=-x[a][row+k]*s.force+s.moment_b;
            force[c+k]+=s.force;
            torque_a[c+k]+=ta;
            torque_b[c+k]+=tb;
            double work=s.work;
            if constexpr (a==2) work+=omega*ta;
            if constexpr (b==2) work+=omega*tb;
            energy[c+k]+=work;
        }
    }
}
}

std::vector<double> grid::hanawa_mass_plane(int face) const {
    const double* mass[3]={F[0][rho_i].data(),F[1][rho_i].data(),F[2][rho_i].data()};
    return faces::send(mass,face);
}

void grid::add_hanawa_sources(const hanawa_mass_halo& halo) {
    const double* phi=hanawa_potential();
    if (!phi) throw std::logic_error("Missing converged stage potential for Hanawa-Mullen gravity");
#ifdef OCTOTIGER_HAVE_CUDA
    if (opts().hydro_device_kernel_type==interaction_device_kernel_type::CUDA &&
            opts().number_gpus>0 && opts().executors_per_gpu>0) {
        add_hanawa_sources_cuda(halo);
        return;
    }
#endif
    // Plane packing and the CPU sweep never suspend. Reuse one orientation's
    // mass-flux workspace per worker, independent of the number of leaves.
    static thread_local std::unique_ptr<double[]> mass(new double[faces::storage]);
    auto direction=[&](auto dim) {
        constexpr int d=decltype(dim)::value;
        faces::pack(d,F[d][rho_i].data(),halo,mass.get());
        accumulate<d>(phi,U[rho_i].data(),mass.get(),X,dx,omega,dUdt);
    };
    direction(std::integral_constant<int,0>{});
    direction(std::integral_constant<int,1>{});
    direction(std::integral_constant<int,2>{});
}
