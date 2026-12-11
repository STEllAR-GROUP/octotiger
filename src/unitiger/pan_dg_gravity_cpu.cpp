// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_dg_gravity_operator.hpp"

#include "octotiger/unitiger/pan_dg_octree_rhs.hpp"
#include <cstddef>
#include "octotiger/unitiger/pan_mortar.hpp"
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
    double tangential[face_modes][face_points];
    double subface[4][6][modes][face_points];
    double face[6][modes][face_points], volume_weight[volume_points], face_weight[face_points];

    constexpr quadrature_tables() : volume{}, grad{}, tangential{}, subface{}, face{}, volume_weight{}, face_weight{} {
        for (int i=0; i<nq; ++i) for (int j=0; j<nq; ++j) {
            const int qf = i*nq+j;
            for (int b=0;b<4;++b) for(int c=0;c<4-b;++c)
                tangential[face_mode(b,c)][qf]=legendre(b,node(i))*legendre(c,node(j));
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
                for (int child=0;child<4;++child) {
                    xyz[(a+1)%3]=(node(i)+(child/2 ? 1 : -1))/2;
                    xyz[(a+2)%3]=(node(j)+(child%2 ? 1 : -1))/2;
                    for (int m=0;m<modes;++m) subface[child][side][m][qf]=basis(m,xyz[0],xyz[1],xyz[2]);
                }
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
    bool reference_energy=false;
    const double* component(int f) const { return f==4 ? energy : gas+f*modes*cells; }
};

// SIMD lanes correspond to quadrature points of the same cell. The mass-only
// pass produces exactly the DG mass residual used in the full stage.
template<int count,bool tree>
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
            const pack ref=eval(s.p_eq,q),rho_e=eval(s.rho_eq,q);
            const pack pe=s.reference_energy ? (s.gamma-1)*ref : ref;
            const pack inv = pack(1.0)/u[0], p = pressure(u,inv,s.gamma);
            for (int a=0; a<3; ++a) {
                const auto offset = a*modes*s.cells;
                const pack g_delta = eval(s.g_delta+offset,q);
                const pack dp = ((s.reference_energy ? s.gamma-1 : 1.0)*2*s.inv_dx)*evaluate(s.p_eq,s.cells,c,quadrature.grad[a],q);
                source[a] = w*gravity_momentum_source(u[0],rho_e,mean_ratio,dp,g_delta);
                const pack velocity = u[a+1]*inv;
                fluxes[a][0] = u[a+1];
                for (int d=0; d<3; ++d) fluxes[a][1+d] = velocity*u[1+d];
                fluxes[a][1+a] += s.reference_energy ? pressure_perturbation(u,ref,s.gamma)+(pack(1.0)-mean_ratio)*pe
                    : p-mean_ratio*pe;
                fluxes[a][4] = velocity*(u[4]+p) + gravity_energy_flux(u[a+1],phi,
                    eval(s.g_eq+offset,q)+(tree ? pack(0.0) : g_delta),phi_dot,eval(s.g_dot+offset,q),s.four_pi_G);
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

template<int count,bool tree>
void face_terms(const stage_fields& s, std::size_t left, std::size_t right, int side,
        pack mean_ratio, pack (&out)[count][modes], bool exterior, const double* ghost,
        int ij,int n, double& outward, const double* wall_data, int child, bool outflow, double* escaped) {
    const bool wall=tree && exterior && !ghost;
    const bool high=side%2;
    const int a = side/2;
    const auto& surface=child<0 ? quadrature.face : quadrature.subface[child];
    const auto& left_basis=surface[2*a+1];
    const auto& right_basis=surface[2*a];
    const auto value=[&](const double* field,int slot,bool from_left,int q) {
        if constexpr (tree) {
            if (exterior && from_left!=high) {
                if (wall) {
                    auto v=evaluate(field,s.cells,high ? left : right,quadrature.face[side],q);
                    return slot==a+1 ? -v : v;
                }
                pack v(0.0);
                const double* data=ghost+slot*face_modes*n*n+ij;
                for (int m=0;m<face_modes;++m)
                    v+=data[m*n*n]*load(quadrature.tangential[m]+q);
                return v;
            }
        }
        return evaluate(field,s.cells,from_left ? left : right,from_left ? left_basis : right_basis,q);
    };
    const auto left_value = [&](const double* f,int slot,int q) { return value(f,slot,true,q); };
    const auto right_value = [&](const double* f,int slot,int q) { return value(f,slot,false,q); };
    for (int q=0; q<face_points; q+=width) {
        pack l[fields], r[fields], fhat[fields];
        for (int f=0; f<fields; ++f) {
            l[f] = left_value(s.component(f),f,q);
            r[f] = right_value(s.component(f),f,q);
        }
        const pack pl = left_value(s.p_eq,5,q), pr = right_value(s.p_eq,5,q);
        const pack pe_star=(s.reference_energy ? s.gamma-1 : 1.0)*equilibrium_face_pressure(pl,pr);
        if (wall && outflow) {
            const auto* inside=high ? l : r;
            diode_flux(inside,a,high,s.gamma,fhat);
            if (s.reference_energy) {
                const auto normal=inside[a+1];
                const auto transport=select((high ? normal : -normal)<pack(0.0),pack(0.0),normal*normal/inside[0]);
                fhat[a+1]=transport+pressure_perturbation(inside,high ? pl : pr,s.gamma)+(pack(1.0)-mean_ratio)*pe_star;
            }
        } else {
            if (s.reference_energy) equilibrium_hllc(l,r,pl,pr,a,s.gamma,mean_ratio,fhat);
            else gravity_hllc(l,r,pl,pr,a,s.gamma,fhat);
            if (wall) { fhat[0]=pack(0.0); fhat[4]=pack(0.0); }
        }
        if constexpr (count!=1) {
            if (wall && escaped) for (int f=0;f<4;++f) {
                const auto physical=f==a+1 && s.reference_energy ? fhat[f]+mean_ratio*pe_star : fhat[f];
                escaped[f]+=(high ? 1 : -1)*sum(physical*load(quadrature.face_weight+q));
            }
            if (!s.reference_energy) fhat[a+1]-=mean_ratio*pe_star;
            // Eq. (3.18), alternating traces with C11 = 1. Both cells use
            // the same ordered traces, including the potential-jump penalty.
            const auto offset = a*modes*s.cells;
            pack phi = left_value(s.phi,6,q), phi_dot = left_value(s.phi_dot,8,q);
            pack g = right_value(s.g_eq+offset,7,q)+(tree ? pack(0.0) : right_value(s.g_delta+offset,7,q));
            pack g_dot = right_value(s.g_dot+offset,9,q);
            if (wall && wall_data) {
                pack boundary_phi(0.0),boundary_dot(0.0);
                for (int m=0;m<face_modes;++m) {
                    const auto row=load(quadrature.tangential[m]+q);
                    boundary_phi+=wall_data[m*n*n+ij]*row;
                    boundary_dot+=wall_data[(face_modes+m)*n*n+ij]*row;
                }
                const double normal=high ? 1.0 : -1.0;
                g+=normal*(boundary_phi-phi);
                g_dot+=normal*(boundary_dot-phi_dot);
                phi=boundary_phi;
                phi_dot=boundary_dot;
            } else {
                g+=right_value(s.phi,6,q)-phi;
                g_dot+=right_value(s.phi_dot,8,q)-phi_dot;
            }
            fhat[4] += gravity_energy_flux(fhat[0],phi,g,phi_dot,g_dot,s.four_pi_G);
            if (wall) outward+=(high ? 1 : -1)*sum(fhat[4]*load(quadrature.face_weight+q));
        }
        const pack w = load(quadrature.face_weight+q)*((side%2==0 ? 1 : -1)*s.inv_dx*(child<0 ? 1 : 0.25));
        for (int f=0; f<count; ++f) fhat[f] *= w;
        for (int m=0; m<modes; ++m) {
            const pack v = load(surface[side][m]+q);
            for (int f=0; f<count; ++f) out[f][m] += v*fhat[f];
        }
    }
}

template<int count,bool tree=false>
void assemble(const stage_fields& s, double* rhs, int n, int threads, const octree_rhs_input* input=nullptr,double* boundary=nullptr) {
    double outward=0;
    if constexpr (tree && count>1) if (input->outward_hydro) std::fill_n(input->outward_hydro,4,0.0);
    const std::size_t strides[3] = {std::size_t(n)*n,std::size_t(n),1};
#pragma omp parallel for num_threads(threads) if(threads>1) schedule(static) reduction(+:outward)
    for (std::size_t c=0; c<s.cells; ++c) {
        pack out[count][modes];
        for (auto& field : out) for (auto& coefficient : field) coefficient = pack(0.0);
        pack mean_ratio(0.0);
        if constexpr (count!=1) mean_ratio = pack(s.gas[c]/s.rho_eq[c]);
        volume_terms<count,tree>(s,c,mean_ratio,out);
        for (int a=0; a<3; ++a) {
            const auto stride = strides[a];
            const auto position = c/stride%n;
            const auto left = position==0 ? c+(n-1)*stride : c-stride;
            const auto right = position==std::size_t(n-1) ? c-(n-1)*stride : c+stride;
            const int ij=tree ? int((c/strides[(a+1)%3]%n)*n+c/strides[(a+2)%3]%n) : 0;
            for (int high=0;high<2;++high) {
                const int side=2*a+high;
                const bool edge=position==(high ? std::size_t(n-1) : 0);
                const bool split=tree && edge && input->finer[side];
                const auto* ghost=tree ? input->ghost[side] : nullptr;
                for (int child=0;child<(split ? 4 : 1);++child) {
                    int panel=0;
                    const int id=split ? mortar_cell(ij,child,n,panel) : ij;
                    face_terms<count,tree>(s,high ? c : left,high ? right : c,side,mean_ratio,out,edge,
                        split ? ghost+panel*trace_fields*face_modes*n*n : ghost,id,n,outward,
                        tree ? input->wall_phi[side] : nullptr,split ? child : -1,tree && input->outflow,
                        tree ? input->outward_hydro : nullptr);
                }
            }
        }
        for (int f=0; f<count; ++f) for (int m=0; m<modes; ++m)
            rhs[(f*modes+m)*s.cells+c] = inv_mass(m)*sum(out[f][m]);
    }
    if constexpr (tree && count>1) if (input->outward_hydro)
        for (int f=0;f<4;++f) input->outward_hydro[f]/=s.inv_dx*s.inv_dx;
    if (boundary) *boundary=outward/(s.inv_dx*s.inv_dx);
}
} // namespace

void octree_rhs_simd(const octree_rhs_input& v,double* rhs,double* outward) {
    const stage_fields s{v.gas,v.energy,v.rho_eq,v.eq_energy ? v.eq_energy : v.p_eq,v.phi,v.g,v.delta_g,v.phi_dot,
        v.g_dot,std::size_t(v.n)*v.n*v.n,1/v.dx,v.gamma,v.four_pi_G,v.eq_energy!=nullptr};
    if (v.phi_dot) assemble<fields,true>(s,rhs,v.n,1,&v,outward);
    else assemble<1,true>(s,rhs,v.n,1,&v,nullptr);
}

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
