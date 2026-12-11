// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_dg_gravity_operator.hpp"

#include "octotiger/unitiger/pan_dg_numerics.hpp"
#include <cstddef>
#if __has_include(<experimental/simd>)
#include <experimental/simd>
#endif

namespace octotiger::pan_dg {
namespace {
#if __has_include(<experimental/simd>)
namespace sx = std::experimental;
constexpr int width = sx::native_simd<double>::size() >= 8 ? 8 :
    sx::native_simd<double>::size() >= 4 ? 4 : sx::native_simd<double>::size() >= 2 ? 2 : 1;
using pack = sx::fixed_size_simd<double, width>;
inline pack load(const double* values) { return pack(values, sx::element_aligned); }
inline double sum(pack values) { return sx::reduce(values); }
#else
constexpr int width = 1;
using pack = double;
inline double load(const double* values) { return *values; }
inline double sum(double value) { return value; }
#endif

constexpr int face_points = nq * nq, volume_points = nq * face_points;
struct quadrature_tables {
    double volume[modes][volume_points], grad[3][modes][volume_points];
    double face[6][modes][face_points], volume_weight[volume_points], face_weight[face_points];

    constexpr quadrature_tables() : volume{}, grad{}, face{}, volume_weight{}, face_weight{} {
        for (int i=0; i<nq; ++i) for (int j=0; j<nq; ++j) {
            const int qf = i*nq+j;
            face_weight[qf] = weight(i)*weight(j)/4;
            for (int k=0; k<nq; ++k) {
                const int q = qf*nq+k;
                volume_weight[q] = face_weight[qf]*weight(k)/2;
                for (int m=0; m<modes; ++m) {
                    volume[m][q] = basis(m,node(i),node(j),node(k));
                    for (int a=0; a<3; ++a)
                        grad[a][m][q] = derivative(m,a,node(i),node(j),node(k));
                }
            }
            for (int side=0; side<6; ++side) {
                const int a = side/2;
                double xyz[3]{};
                xyz[a] = (side%2 == 0 ? -1 : 1);
                xyz[(a+1)%3] = node(i);
                xyz[(a+2)%3] = node(j);
                for (int m=0; m<modes; ++m) face[side][m][qf] = basis(m,xyz[0],xyz[1],xyz[2]);
            }
        }
    }
};
constexpr quadrature_tables quadrature{};

template<int points>
inline pack evaluate(const double* field, std::size_t cells, std::size_t c,
        const double (&basis_values)[modes][points], int q) {
    pack result(0.0);
    for (int m=0; m<modes; ++m) result += field[m*cells+c]*load(basis_values[m]+q);
    return result;
}

struct stage_fields {
    const double *gas, *energy, *rho_eq, *p_eq, *phi, *g_eq, *g_delta, *phi_dot, *g_dot;
    std::size_t cells;
    double inv_dx, gamma, four_pi_G;
    const double* component(int f) const { return f==4 ? energy : gas+f*modes*cells; }
};

// SIMD lanes correspond to quadrature points of the same cell. The mass-only
// pass produces exactly the DG mass residual used in the full stage.
template<int count>
void volume_terms(const stage_fields& s, std::size_t c, pack mean_ratio, pack (&out)[count][modes]) {
    const auto eval = [&](const double* field, int q) {
        return evaluate(field,s.cells,c,quadrature.volume,q);
    };
    for (int q=0; q<volume_points; q+=width) {
        pack fluxes[3][count], source[3];
        const pack w = load(quadrature.volume_weight+q);
        if constexpr (count==1) {
            for (int a=0; a<3; ++a) fluxes[a][0] = eval(s.component(a+1),q);
        } else {
            pack u[fields];
            for (int f=0; f<fields; ++f) u[f] = eval(s.component(f),q);
            const pack phi = eval(s.phi,q), phi_dot = eval(s.phi_dot,q);
            const pack pe = eval(s.p_eq,q), rho_e = eval(s.rho_eq,q);
            const pack inv = pack(1.0)/u[0], p = pressure(u,inv,s.gamma);
            for (int a=0; a<3; ++a) {
                const auto offset = a*modes*s.cells;
                const pack g_delta = eval(s.g_delta+offset,q);
                const pack dp = (2*s.inv_dx)*evaluate(s.p_eq,s.cells,c,quadrature.grad[a],q);
                source[a] = w*gravity_momentum_source(u[0],rho_e,mean_ratio,dp,g_delta);
                const pack velocity = u[a+1]*inv;
                fluxes[a][0] = u[a+1];
                for (int d=0; d<3; ++d) fluxes[a][1+d] = velocity*u[1+d];
                fluxes[a][1+a] += p-mean_ratio*pe;
                fluxes[a][4] = velocity*(u[4]+p) + gravity_energy_flux(u[a+1],phi,
                    eval(s.g_eq+offset,q)+g_delta,phi_dot,eval(s.g_dot+offset,q),s.four_pi_G);
            }
        }
        for (int a=0; a<3; ++a) for (int f=0; f<count; ++f) fluxes[a][f] *= w*(2*s.inv_dx);
        for (int m=0; m<modes; ++m) {
            for (int a=0; a<3; ++a) if (degree(m,a)!=0) {
                const pack dv = load(quadrature.grad[a][m]+q);
                for (int f=0; f<count; ++f) out[f][m] += dv*fluxes[a][f];
            }
            if constexpr (count!=1) {
                const pack v = load(quadrature.volume[m]+q);
                for (int a=0; a<3; ++a) out[1+a][m] += v*source[a];
            }
        }
    }
}

template<int count>
void face_terms(const stage_fields& s, std::size_t left, std::size_t right, int side,
        pack mean_ratio, pack (&out)[count][modes]) {
    const int a = side/2;
    const auto& left_basis = quadrature.face[2*a+1];
    const auto& right_basis = quadrature.face[2*a];
    const auto left_value = [&](const double* f,int q) { return evaluate(f,s.cells,left,left_basis,q); };
    const auto right_value = [&](const double* f,int q) { return evaluate(f,s.cells,right,right_basis,q); };
    for (int q=0; q<face_points; q+=width) {
        pack l[fields], r[fields], fhat[fields];
        for (int f=0; f<fields; ++f) {
            l[f] = left_value(s.component(f),q);
            r[f] = right_value(s.component(f),q);
        }
        const pack pl = left_value(s.p_eq,q), pr = right_value(s.p_eq,q);
        gravity_hllc(l,r,pl,pr,a,s.gamma,fhat);
        if constexpr (count!=1) {
            fhat[a+1] -= mean_ratio*equilibrium_face_pressure(pl,pr);
            // Eq. (3.18), alternating traces with C11 = 1. Both cells use
            // the same ordered traces, including the potential-jump penalty.
            const auto offset = a*modes*s.cells;
            const pack phi = left_value(s.phi,q), phi_dot = left_value(s.phi_dot,q);
            const pack g = right_value(s.g_eq+offset,q)+right_value(s.g_delta+offset,q)
                -(phi-right_value(s.phi,q));
            const pack g_dot = right_value(s.g_dot+offset,q)-(phi_dot-right_value(s.phi_dot,q));
            fhat[4] += gravity_energy_flux(fhat[0],phi,g,phi_dot,g_dot,s.four_pi_G);
        }
        const pack w = load(quadrature.face_weight+q)*((side%2==0 ? 1 : -1)*s.inv_dx);
        for (int f=0; f<count; ++f) fhat[f] *= w;
        for (int m=0; m<modes; ++m) {
            const pack v = load(quadrature.face[side][m]+q);
            for (int f=0; f<count; ++f) out[f][m] += v*fhat[f];
        }
    }
}

template<int count>
void assemble(const stage_fields& s, double* rhs, int n, int threads) {
    const std::size_t strides[3] = {std::size_t(n)*n,std::size_t(n),1};
#pragma omp parallel for num_threads(threads) if(threads>1) schedule(static)
    for (std::size_t c=0; c<s.cells; ++c) {
        pack out[count][modes];
        for (auto& field : out) for (auto& coefficient : field) coefficient = pack(0.0);
        pack mean_ratio(0.0);
        if constexpr (count!=1) mean_ratio = pack(s.gas[c]/s.rho_eq[c]);
        volume_terms<count>(s,c,mean_ratio,out);
        for (int a=0; a<3; ++a) {
            const auto stride = strides[a];
            const auto position = c/stride%n;
            const auto left = position==0 ? c+(n-1)*stride : c-stride;
            const auto right = position==std::size_t(n-1) ? c-(n-1)*stride : c+stride;
            face_terms<count>(s,left,c,2*a,mean_ratio,out);
            face_terms<count>(s,c,right,2*a+1,mean_ratio,out);
        }
        for (int f=0; f<count; ++f) for (int m=0; m<modes; ++m)
            rhs[(f*modes+m)*s.cells+c] = inv_mass(m)*sum(out[f][m]);
    }
}
} // namespace

void gravity_rhs_simd(const double* gas,const double* gas_energy,const double* rho_eq,
        const double* p_eq,const double* phi,const double* g_eq,const double* g_delta,
        const double* phi_dot,const double* g_dot,double* rhs,int n,double dx,
        double gamma,double four_pi_G,int threads) {
    const stage_fields s{gas,gas_energy,rho_eq,p_eq,phi,g_eq,g_delta,phi_dot,g_dot,
        std::size_t(n)*n*n,1.0/dx,gamma,four_pi_G};
    if (phi_dot) assemble<fields>(s,rhs,n,threads);
    else assemble<1>(s,rhs,n,threads);
}
} // namespace octotiger::pan_dg
