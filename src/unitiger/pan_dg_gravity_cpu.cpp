// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_nodes.hpp"
#include "octotiger/unitiger/pan_dg_gravity_operator.hpp"

#include "octotiger/unitiger/pan_dg_octree_rhs.hpp"
#include <cstddef>
#include "octotiger/unitiger/pan_subcell_flux.hpp"
#if __has_include(<experimental/simd>) && !defined(OCTOTIGER_PAN_FORCE_SCALAR)
#include <experimental/simd>
#endif

namespace octotiger::pan_dg {
namespace {
#if __has_include(<experimental/simd>) && !defined(OCTOTIGER_PAN_FORCE_SCALAR)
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

    constexpr quadrature_tables(node_rule r) : volume{}, grad{}, tangential{}, subface{}, face{}, volume_weight{}, face_weight{} {
        for (int i=0; i<nq; ++i) for (int j=0; j<nq; ++j) {
            const int qf = i*nq+j;
            for (int b=0;b<4;++b) for(int c=0;c<4-b;++c)
                tangential[face_mode(b,c)][qf]=legendre(b,node(i,r))*legendre(c,node(j,r));
            face_weight[qf] = weight(i,r)*weight(j,r)/4;
            for (int k=0; k<nq; ++k) {
                const int q = qf*nq+k;
                volume_weight[q] = face_weight[qf]*weight(k,r)/2;
                for (int m=0; m<modes; ++m) {
                    volume[m][q] = basis(m,node(i,r),node(j,r),node(k,r));
                    for (int a=0; a<3; ++a)
                        grad[a][m][q] = derivative(m,a,node(i,r),node(j,r),node(k,r));
                }
            }
            for (int side=0; side<6; ++side) {
                const int a = side/2;
                double xyz[3]{};
                xyz[a] = (side%2 == 0 ? -1 : 1);
                xyz[(a+1)%3] = node(i,r);
                xyz[(a+2)%3] = node(j,r);
                for (int m=0; m<modes; ++m) face[side][m][qf] = basis(m,xyz[0],xyz[1],xyz[2]);
                for (int child=0;child<4;++child) {
                    xyz[(a+1)%3]=(node(i,r)+(child/2 ? 1 : -1))/2;
                    xyz[(a+2)%3]=(node(j,r)+(child%2 ? 1 : -1))/2;
                    for (int m=0;m<modes;++m) subface[child][side][m][qf]=basis(m,xyz[0],xyz[1],xyz[2]);
                }
            }
        }
    }
};
constexpr quadrature_tables gauss(node_rule::legendre),lobatto(node_rule::lobatto);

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
    bool euler_only=false;
    const quadrature_tables* quadrature=&gauss;
    bool has_reference=true;
    double sw1=0.001;
    const double* component(int f) const { return f==4 ? energy : gas+f*modes*cells; }
};

// SIMD lanes correspond to quadrature points of the same cell. The mass-only
// pass produces exactly the DG mass residual used in the full stage.
template<int count,bool tree,bool use_lobatto,bool euler_only=false,bool general=false>
void volume_terms(const stage_fields& s, std::size_t c, pack mean_ratio, pack (&out)[count][modes]) {
    const auto& quadrature=*s.quadrature;
    // Only the Lobatto kernel stores transformed fields. The mass pass needs
    // three momentum polynomials, the Euler pass five conserved polynomials.
    constexpr bool dual=count==fields+1;
    constexpr int hydro_fields=fields+int(dual);
    enum { potential=hydro_fields, potential_dt, reference, density_eq, delta_g, g_eq=general ? potential_dt+1 : delta_g+3, g_dt=g_eq+3 };
    constexpr int nfields=count==1 ? 3 : euler_only ? hydro_fields : g_dt+3;
    std::array<std::array<pack,volume_points/width>,use_lobatto ? nfields : 0> values;
    if constexpr (use_lobatto) {
        auto transform=[&](int i,const double* field) {
            lobatto_volume_packed<width>(field+c,s.cells,values[i].data(),load);
        };
        if constexpr (count==1) {
            for (int a=0;a<3;++a) transform(a,s.component(a+1));
        } else {
            for (int f=0;f<hydro_fields;++f) transform(f,s.component(f));
            if constexpr (!euler_only) {
                transform(potential,s.phi);
                transform(potential_dt,s.phi_dot);
                if constexpr (!general) {
                    transform(reference,s.p_eq);
                    transform(density_eq,s.rho_eq);
                }
                for (int a=0;a<3;++a) {
                    const auto offset=a*modes*s.cells;
                    if constexpr (!general) transform(delta_g+a,s.g_delta+offset);
                    transform(g_eq+a,s.g_eq+offset);
                    transform(g_dt+a,s.g_dot+offset);
                }
            }
        }
    }
    const auto eval = [&](int slot,const double* field,int q) {
        if constexpr (use_lobatto) return values[slot][q/width];
        else return evaluate(field,s.cells,c,quadrature.volume,q);
    };
    for (int q=0; q<volume_points; q+=width) {
        pack fluxes[3][count], source[3];
        const pack w = load(quadrature.volume_weight+q);
        if constexpr (count==1) {
            for (int a=0; a<3; ++a) fluxes[a][0] = eval(a,s.component(a+1),q);
        } else {
            pack u[hydro_fields];
            for (int f=0; f<hydro_fields; ++f) u[f] = eval(f,s.component(f),q);
            if constexpr (euler_only || general) {
                pack phi(0.0),phi_dot(0.0);
                if constexpr (general) {
                    phi=eval(potential,s.phi,q);
                    phi_dot=eval(potential_dt,s.phi_dot,q);
                }
                pack inv,p;
                if constexpr (dual) {
                    inv=pack(1.0)/u[0];
                    p=dual_pressure(u,inv,s.gamma,s.sw1);
                }
                for (int a=0;a<3;++a) {
                    if constexpr (dual) dual_flux(u,a,inv,p,fluxes[a]);
                    else flux(u,a,s.gamma,fluxes[a]);
                    if constexpr (general) {
                        const auto offset=a*modes*s.cells;
                        const auto g=eval(g_eq+a,s.g_eq+offset,q);
                        source[a]=-w*u[0]*g;
                        fluxes[a][4]+=gravity_energy_flux(u[a+1],phi,g,phi_dot,
                            eval(g_dt+a,s.g_dot+offset,q),s.four_pi_G);
                    } else source[a]=pack(0.0);
                }
            } else {
            const pack phi = eval(potential,s.phi,q), phi_dot = eval(potential_dt,s.phi_dot,q);
            const pack ref=eval(reference,s.p_eq,q),rho_e=eval(density_eq,s.rho_eq,q);
            const pack pe=s.reference_energy ? (s.gamma-1)*ref : ref;
            const pack inv = pack(1.0)/u[0], p = pressure(u,inv,s.gamma);
            for (int a=0; a<3; ++a) {
                const auto offset = a*modes*s.cells;
                const pack g_delta = eval(delta_g+a,s.g_delta+offset,q);
                const pack dp = ((s.reference_energy ? s.gamma-1 : 1.0)*2*s.inv_dx)*evaluate(s.p_eq,s.cells,c,quadrature.grad[a],q);
                source[a] = w*gravity_momentum_source(u[0],rho_e,mean_ratio,dp,g_delta);
                const pack velocity = u[a+1]*inv;
                fluxes[a][0] = u[a+1];
                for (int d=0; d<3; ++d) fluxes[a][1+d] = velocity*u[1+d];
                fluxes[a][1+a] += s.reference_energy ? pressure_perturbation(u,ref,s.gamma)+(pack(1.0)-mean_ratio)*pe
                    : p-mean_ratio*pe;
                fluxes[a][4] = velocity*(u[4]+p) + gravity_energy_flux(u[a+1],phi,
                    eval(g_eq+a,s.g_eq+offset,q)+(tree ? pack(0.0) : g_delta),phi_dot,eval(g_dt+a,s.g_dot+offset,q),s.four_pi_G);
            }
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

template<int count,bool tree,bool dual>
void face_terms(const stage_fields& s, std::size_t left, std::size_t right, int side,
        pack mean_ratio, pack (&out)[count][modes], bool exterior, const double* ghost,
        int ij,int n, double& outward, const double* wall_data, int child, bool outflow, double* escaped) {
    const auto& quadrature=*s.quadrature;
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
        constexpr int nf=fields+int(dual);
        pack l[nf], r[nf], fhat[nf];
        for (int f=0; f<nf; ++f) {
            l[f] = left_value(s.component(f),f,q);
            r[f] = right_value(s.component(f),f,q);
        }
        const bool has_reference=!s.euler_only && s.has_reference;
        const pack pl=has_reference ? left_value(s.p_eq,5,q) : pack(0.0);
        const pack pr=has_reference ? right_value(s.p_eq,5,q) : pack(0.0);
        const pack pe_star=(s.reference_energy ? s.gamma-1 : 1.0)*equilibrium_face_pressure(pl,pr);
        if (wall && outflow) {
            const auto* inside=high ? l : r;
            if constexpr (dual) dual_diode_flux(inside,a,high,s.gamma,s.sw1,fhat);
            else diode_flux(inside,a,high,s.gamma,fhat);
            if (s.reference_energy) {
                const auto normal=inside[a+1];
                const auto transport=select((high ? normal : -normal)<pack(0.0),pack(0.0),normal*normal/inside[0]);
                fhat[a+1]=transport+pressure_perturbation(inside,high ? pl : pr,s.gamma)+(pack(1.0)-mean_ratio)*pe_star;
            }
        } else {
            if constexpr (dual) dual_hllc(l,r,a,s.gamma,s.sw1,fhat);
            else if (s.reference_energy) equilibrium_hllc(l,r,pl,pr,a,s.gamma,mean_ratio,fhat);
            else if (!has_reference) hllc(l,r,a,s.gamma,fhat);
            else gravity_hllc(l,r,pl,pr,a,s.gamma,fhat);
            if (wall) {
                fhat[0]=pack(0.0); fhat[4]=pack(0.0);
                if constexpr (dual) fhat[5]=pack(0.0);
            }
        }
        if constexpr (count!=1) {
            if (wall && escaped) for (int f=0;f<4;++f) {
                const auto physical=f==a+1 && s.reference_energy ? fhat[f]+mean_ratio*pe_star : fhat[f];
                escaped[f]+=(high ? 1 : -1)*sum(physical*load(quadrature.face_weight+q));
            }
            if (!s.euler_only) {
            if (has_reference && !s.reference_energy) fhat[a+1]-=mean_ratio*pe_star;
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
            }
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

template<int count,bool tree=false,bool dual=false>
void assemble(const stage_fields& s, double* rhs, int n, int threads, const octree_rhs_input* input=nullptr,double* boundary=nullptr) {
    double outward=0;
    if constexpr (tree && count>1) if (input->outward_hydro) std::fill_n(input->outward_hydro,4,0.0);
    const std::size_t strides[3] = {std::size_t(n)*n,std::size_t(n),1};
#pragma omp parallel for num_threads(threads) if(threads>1) schedule(static) reduction(+:outward)
    for (std::size_t c=0; c<s.cells; ++c) {
        if constexpr (tree) if (input->fv.index && input->fv.index[c]>=0) continue;
        pack out[count][modes];
        for (auto& field : out) for (auto& coefficient : field) coefficient = pack(0.0);
        pack mean_ratio(0.0);
        if constexpr (count!=1) mean_ratio = pack(s.euler_only || !s.has_reference ? 1 : s.gas[c]/s.rho_eq[c]);
        if (s.quadrature==&lobatto) {
            if (s.euler_only) volume_terms<count,tree,true,true>(s,c,mean_ratio,out);
            else if constexpr (count>fields) volume_terms<count,tree,true,false,true>(s,c,mean_ratio,out);
            else if (!s.has_reference) volume_terms<count,tree,true,false,true>(s,c,mean_ratio,out);
            else volume_terms<count,tree,true>(s,c,mean_ratio,out);
        } else {
            if (s.euler_only) volume_terms<count,tree,false,true>(s,c,mean_ratio,out);
            else if constexpr (count>fields) volume_terms<count,tree,false,false,true>(s,c,mean_ratio,out);
            else if (!s.has_reference) volume_terms<count,tree,false,false,true>(s,c,mean_ratio,out);
            else volume_terms<count,tree,false>(s,c,mean_ratio,out);
        }
        for (int a=0; a<3; ++a) {
            const auto stride = strides[a];
            const auto position = c/stride%n;
            const auto left = position==0 ? c+(n-1)*stride : c-stride;
            const auto right = position==std::size_t(n-1) ? c-(n-1)*stride : c+stride;
            const int ij=tree ? int((c/strides[(a+1)%3]%n)*n+c/strides[(a+2)%3]%n) : 0;
            for (int high=0;high<2;++high) {
                const int side=2*a+high;
                const bool edge=(!tree || !input->periodic) && position==(high ? std::size_t(n-1) : 0);
                const bool split=tree && edge && input->finer[side];
                const auto* ghost=tree ? input->ghost[side] : nullptr;
                for (int child=0;child<(split ? 4 : 1);++child) {
                    if constexpr (tree) if ((input->fv.index || input->fv_index[side]) &&
                            subcell_interface(*input,int(c),side,split ? child : -1).active()) continue;
                    int panel=0;
                    const int id=split ? mortar_cell(ij,child,n,panel) : ij;
                    face_terms<count,tree,dual>(s,high ? c : left,high ? right : c,side,mean_ratio,out,edge,
                        split ? ghost+panel*input->trace_slots*face_modes*n*n : ghost,id,n,outward,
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
void add_subcells(const octree_rhs_input& v,double* rhs,double* outward) {
    if (!v.fv.index && std::none_of(v.fv_index,v.fv_index+6,[](auto* i){return i!=nullptr;})) return;
    const int cells=v.n*v.n*v.n,stride=fields+int(v.dual_energy);
    const int nf=v.euler_only || v.phi_dot ? stride : 1;
    for (int id=0;id<v.fv.count;++id) for (int sub=0;sub<343;++sub) subcell_internal(v,id,sub);
    for (int c=0;c<cells;++c) for (int side=0;side<6;++side) {
        const auto base=subcell_interface(v,c,side);
        const bool split=base.external && v.finer[side];
        for (int k=0;k<(split?4:1);++k) {
            const auto face=split ? subcell_interface(v,c,side,k) : base;
            if (!face.active()) continue;
            double data[fields+1][49];
            for (int b=0;b<49;++b) {
                double f[fields+1],pe;
                hybrid_flux(v,face,b,f,pe);
                for (int a=0;a<nf;++a) data[a][b]=f[a];
                if (face.wall && nf>1) {
                    const double w=(side&1 ? 1:-1)*v.dx*v.dx/49;
                    if (outward) *outward+=w*f[4];
                    if (v.outward_hydro) {
                        f[face.axis+1]+=hybrid_ratio(v,face,b)*pe;
                        for (int a=0;a<4;++a) v.outward_hydro[a]+=w*f[a];
                    }
                }
            }
            for (int f=0;f<nf;++f) {
                if (face.id>=0) for (int b=0;b<49;++b) hybrid_lift_fv(v,face,data[f],f,b);
                else for (int m=0;m<modes;++m) hybrid_lift_dg(v,face,data[f],f,m,rhs);
            }
        }
    }
    for (int id=0;id<v.fv.count;++id) for (int f=0;f<nf;++f)
        subcell_reconstruct(v.fv.rhs+(id*stride+f)*343,rhs+f*modes*cells+v.fv.selected[id],cells);
}
} // namespace

void octree_rhs_simd(const octree_rhs_input& v,double* rhs,double* outward) {
    const stage_fields s{v.gas,v.energy,v.rho_eq,v.eq_energy ? v.eq_energy : v.p_eq,v.phi,v.g,v.delta_g,v.phi_dot,
        v.g_dot,std::size_t(v.n)*v.n*v.n,1/v.dx,v.gamma,v.four_pi_G,v.has_reference && !v.euler_only && v.eq_energy,v.euler_only,v.nodes==node_rule::legendre ? &gauss : &lobatto,v.has_reference,v.dual_energy_sw1};
    if (v.dual_energy) {
        if (v.euler_only || v.phi_dot) assemble<fields+1,true,true>(s,rhs,v.n,1,&v,outward);
        else assemble<1,true,true>(s,rhs,v.n,1,&v,nullptr);
    } else if (v.euler_only || v.phi_dot) assemble<fields,true>(s,rhs,v.n,1,&v,outward);
    else assemble<1,true>(s,rhs,v.n,1,&v,nullptr);
    add_subcells(v,rhs,outward);
}

void gravity_rhs_simd(const double* gas,const double* gas_energy,const double* rho_eq,
        const double* p_eq,const double* phi,const double* g_eq,const double* g_delta,
        const double* phi_dot,const double* g_dot,double* rhs,int n,double dx,
        double gamma,double four_pi_G,int threads,node_rule rule,const double* eq_energy) {
    const stage_fields s{gas,gas_energy,rho_eq,eq_energy ? eq_energy : p_eq,phi,g_eq,g_delta,phi_dot,g_dot,
        std::size_t(n)*n*n,1.0/dx,gamma,four_pi_G,eq_energy!=nullptr,false,rule==node_rule::legendre ? &gauss : &lobatto};
    if (phi_dot) assemble<fields>(s,rhs,n,threads);
    else assemble<1>(s,rhs,n,threads);
}
} // namespace octotiger::pan_dg
