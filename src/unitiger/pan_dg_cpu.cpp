// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_dg.hpp"
#include "octotiger/unitiger/pan_nodes.hpp"
#include "octotiger/unitiger/pan_dg_oe.hpp"
#include "octotiger/unitiger/pan_dg_wave.hpp"
#include "octotiger/unitiger/pan_periodic_fv.hpp"
#include "octotiger/unitiger/pan_linear.hpp"
#include "octotiger/gravity/pan_projection.hpp"
#include <array>
#include <chrono>
#include <string>
#include <utility>
#if __has_include(<experimental/simd>) && !defined(OCTOTIGER_PAN_FORCE_SCALAR)
#include <experimental/simd>
#endif

namespace octotiger::pan_dg {
namespace {
#if __has_include(<experimental/simd>) && !defined(OCTOTIGER_PAN_FORCE_SCALAR)
namespace sx = std::experimental;
constexpr int width = sx::native_simd<double>::size() >= 8 ? 8 :
    sx::native_simd<double>::size() >= 4 ? 4 : sx::native_simd<double>::size() >= 2 ? 2 : 1;
using pack = sx::fixed_size_simd<double,width>;
inline pack load(const double* p) { return pack(p, sx::element_aligned); }
inline double sum(pack x) { return sx::reduce(x); }
#else
constexpr int width = 1;
using pack = double;
inline pack load(const double* p) { return *p; }
inline double sum(pack x) { return x; }
#endif

constexpr int volume_points = nq*nq*nq, face_points = nq*nq;
using face_moments = std::array<std::array<double,face_modes>,fields>;

struct tables {
    alignas(64) double phi[modes][volume_points];
    alignas(64) double grad[3][modes][volume_points];
    alignas(64) double trace[face_modes][face_points];
    alignas(64) double lift[face_modes][face_points];
    int face_mode[3][modes], parity[3][modes];
    node_rule rule;
    constexpr tables(node_rule r) : phi{}, grad{}, trace{}, lift{}, face_mode{}, parity{}, rule(r) {
        for (int a=0; a<3; ++a) {
            for (int m=0; m<modes; ++m) {
                const int b = degree(m,(a+1)%3), c = degree(m,(a+2)%3);
                face_mode[a][m] = (b+c)*(b+c+1)/2+c;
                parity[a][m] = degree(m,a)%2 ? -1 : 1;
            }
        }
        for (int i=0; i<nq; ++i) for (int j=0; j<nq; ++j) {
            for (int b=0; b<nq; ++b) for (int c=0; c<nq-b; ++c) {
                const int f = (b+c)*(b+c+1)/2+c;
                const int q = i*nq+j;
                trace[f][q] = legendre(b,node(i,r))*legendre(c,node(j,r));
                lift[f][q] = trace[f][q]*weight(i,r)*weight(j,r)*0.25;
            }
            for (int k=0; k<nq; ++k) {
                const int q = (i*nq+j)*nq+k;
                for (int m=0; m<modes; ++m) {
                    phi[m][q] = basis(m,node(i,r),node(j,r),node(k,r));
                    // 2 / dx from the reference-coordinate gradient, and 1/8
                    // from the reference cell average. The stage supplies 1/dx.
                    for (int a=0; a<3; ++a)
                        grad[a][m][q] = inv_mass(m)*0.25*weight(i,r)*weight(j,r)*weight(k,r)
                            *derivative(m,a,node(i,r),node(j,r),node(k,r));
                }
            }
        }
    }
};
constexpr tables gauss(node_rule::legendre),lobatto(node_rule::lobatto);

void volume(const tables& quadrature,const double* u, double* out, std::size_t cells,
        std::size_t cell, double gamma, double inv_dx) {
    pack values[fields][volume_points/width];
    pack fluxes[3][fields][volume_points/width];
    for (int f=0; f<fields; ++f) {
        if (quadrature.rule==node_rule::lobatto) {
            lobatto_volume_packed<width>(u+f*modes*cells+cell,cells,values[f],load);
            continue;
        }
        for (auto& v : values[f]) v = pack(u[(f*modes)*cells+cell]);
        for (int m=1; m<modes; ++m) {
            const pack coeff(u[(f*modes+m)*cells+cell]);
            for (int q=0; q<volume_points/width; ++q)
                values[f][q] += coeff*load(quadrature.phi[m]+q*width);
        }
    }
    for (int q=0; q<volume_points/width; ++q) {
        pack point[fields];
        for (int f=0; f<fields; ++f) point[f] = values[f][q];
        const pack inv = pack(1.0)/point[0];
        const pack p = pressure(point,inv,gamma);
        for (int a=0; a<3; ++a) {
            const pack v = point[a+1]*inv;
            fluxes[a][0][q] = point[a+1];
            for (int j=1; j<=3; ++j) fluxes[a][j][q] = point[j]*v;
            fluxes[a][a+1][q] += p;
            fluxes[a][4][q] = (point[4]+p)*v;
        }
    }
    for (int f=0; f<fields; ++f) for (int m=0; m<modes; ++m) {
        pack moment(0.0);
        for (int a=0; a<3; ++a) {
            if (degree(m,a) == 0) continue;
            for (int q=0; q<volume_points/width; ++q)
                moment += fluxes[a][f][q]*load(quadrature.grad[a][m]+q*width);
        }
        const auto id = (f*modes+m)*cells+cell;
        out[id] = inv_dx*sum(moment);
    }
}

using face_values = pack[fields][face_points/width];
void trace(const tables& quadrature,const double* u, std::size_t cells, std::size_t cell, int a, bool plus,
        face_values& point) {
    for (int f=0; f<fields; ++f) {
        double coeff[face_modes]{};
        for (int m=0; m<modes; ++m) {
            const double v = u[(f*modes+m)*cells+cell];
            coeff[quadrature.face_mode[a][m]] += plus ? v : quadrature.parity[a][m]*v;
        }
        for (int q=0; q<face_points/width; ++q) {
            pack value(coeff[0]);
            for (int m=1; m<face_modes; ++m)
                value += coeff[m]*load(quadrature.trace[m]+q*width);
            point[f][q] = value;
        }
    }
}

void boundary_trace(const tables& quadrature,int a, bool upper, int i, int j, double dx, double t, double gamma,
        face_values& values) {
    double face[fields][face_points];
    double xyz[3];
    xyz[a] = upper ? 1.0 : -1.0;
    for (int qi=0; qi<nq; ++qi) for (int qj=0; qj<nq; ++qj) {
        xyz[(a+1)%3] = -1.0+(i+0.5*(1.0+node(qi,quadrature.rule)))*dx;
        xyz[(a+2)%3] = -1.0+(j+0.5*(1.0+node(qj,quadrature.rule)))*dx;
        double point[fields];
        wave_state(xyz[0],xyz[1],xyz[2],t,gamma,point);
        for (int f=0; f<fields; ++f) face[f][qi*nq+qj]=point[f];
    }
    for (int f=0; f<fields; ++f) for (int q=0; q<face_points/width; ++q)
        values[f][q]=load(face[f]+q*width);
}

void face_flux(const tables& quadrature,const double* u, std::size_t cells, std::size_t left, std::size_t right,
        int a, int i, int j, double dx, double time, double gamma, face_moments& moments) {
    face_values l, r, normal_flux;
    if (left == cells) boundary_trace(quadrature,a,false,i,j,dx,time,gamma,l);
    else trace(quadrature,u,cells,left,a,true,l);
    if (right == cells) boundary_trace(quadrature,a,true,i,j,dx,time,gamma,r);
    else trace(quadrature,u,cells,right,a,false,r);
    for (int q=0; q<face_points/width; ++q) {
        pack ul[fields], ur[fields], fhat[fields];
        for (int f=0; f<fields; ++f) { ul[f]=l[f][q]; ur[f]=r[f][q]; }
        hllc(ul,ur,a,gamma,fhat);
        for (int f=0; f<fields; ++f) normal_flux[f][q]=fhat[f];
    }
    for (int f=0; f<fields; ++f) for (int m=0; m<face_modes; ++m) {
        pack moment(0.0);
        for (int q=0; q<face_points/width; ++q)
            moment += normal_flux[f][q]*load(quadrature.lift[m]+q*width);
        moments[f][m] = sum(moment);
    }
}

// Sweep a line with two adjacent interface moments in registers/cache. Each
// physical face has one Riemann solve and its flux enters both neighboring cells.
void surface_line(const tables& quadrature,const double* u, double* out, int n, std::size_t cells, int a,
        int i, int j, double dx, double t, double gamma, double dt_dx, bool analytic) {
    const std::size_t stride[3] = {std::size_t(n)*n,std::size_t(n),1};
    const auto first = i*stride[(a+1)%3]+j*stride[(a+2)%3];
    const auto last = first+(n-1)*stride[a];
    face_moments pair[2], periodic;
    auto* lower = &pair[0];
    auto* upper = &pair[1];
    face_flux(quadrature,u,cells,analytic ? cells : last,first,a,i,j,dx,t,gamma,*lower);
    if (!analytic) periodic = *lower;
    for (int s=0; s<n; ++s) {
        const auto cell = first+s*stride[a];
        if (s+1 == n && !analytic) upper = &periodic;
        else face_flux(quadrature,u,cells,cell,s+1 == n ? cells : cell+stride[a],
                       a,i,j,dx,t,gamma,*upper);
        for (int f=0; f<fields; ++f) for (int m=0; m<modes; ++m) {
            const int p = quadrature.face_mode[a][m];
            out[(f*modes+m)*cells+cell] += (dt_dx*inv_mass(m))*
                (quadrature.parity[a][m]*(*lower)[f][p]-(*upper)[f][p]);
        }
        std::swap(lower,upper);
    }
}
}

double advance_simd(double* state,int n,double dx,double gamma,double dt,
        int steps,int threads,bool analytic_boundary,bool oe) {
    evolution_options options;
    options.limiter=oe ? modal_limiter::oe : modal_limiter::none;
    return advance_simd(state,n,dx,gamma,dt,steps,threads,analytic_boundary,options);
}

double advance_simd(double* state,int n,double dx,double gamma,double dt,
        int steps,int threads,bool analytic_boundary,const evolution_options& options) {
    const bool limited=options.limiter!=modal_limiter::none;
    const auto& quadrature=options.nodes==node_rule::legendre ? gauss : lobatto;
    const auto cells = cell_count(n);
    if (!state || !(dx>0) || !(gamma>1) || !(dt>0) || !std::isfinite(dx+dt+gamma) ||
            steps<1 || threads<1 ||
            (analytic_boundary && (limited || !wave_domain(n,dx))))
        throw std::invalid_argument("invalid Pan DG advance");
#ifndef _OPENMP
    if (threads != 1) throw std::invalid_argument("this build supports one DG CPU thread");
#endif
    auto ensure_positive=[&](double* u) {
        if (options.nodes==node_rule::legendre) apply_positivity(u,n,gamma,threads);
        else for (std::size_t c=0;c<cells;++c) limit_positive_cell(u+c,cells,gamma,nullptr,options.nodes);
    };
    if (limited) ensure_positive(state);
    const auto count=cells*fields*modes;
    const double inv_dx=1./dx;
    auto evaluate=[&](const double* u,double* out,double time) {
#pragma omp parallel num_threads(threads) if(threads>1)
        {
#pragma omp for schedule(static)
            for (std::size_t c=0;c<cells;++c) volume(quadrature,u,out,cells,c,gamma,inv_dx);
            for (int a=0;a<3;++a) {
#pragma omp for collapse(2) schedule(static)
                for (int i=0;i<n;++i) for (int j=0;j<n;++j)
                    surface_line(quadrature,u,out,n,cells,a,i,j,dx,time,gamma,inv_dx,analytic_boundary);
            }
        }
    };
    auto map=[&](std::size_t size,auto operation) {
#pragma omp parallel for simd num_threads(threads) if(threads>1) schedule(static)
        for (std::size_t i=0;i<size;++i) operation(i);
    };
    auto copy=[](double* dst,const double* src,std::size_t size) { std::copy_n(src,size,dst); };
    auto limit=[&](double* u,double*,bool predictor) {
        if (!limited) return;
        if (!predictor) {
            if (options.limiter==modal_limiter::oe)
                apply_gravity_oe(u,nullptr,nullptr,nullptr,nullptr,n,dx,gamma,dt,threads);
            else limit_linear_periodic(u,n,gamma,threads);
        }
        ensure_positive(u);
    };
    const auto start=std::chrono::steady_clock::now();
    if (options.fallback==fv_fallback::off) {
        auto stage=allocate_field(count),rhs=allocate_field(count);
        periodic_time_steps(state,stage.get(),rhs.get(),count,dt,steps,options.integrator,
            allocate_field,map,copy,evaluate,limit);
    } else {
        if (cells>std::numeric_limits<int>::max()) throw std::invalid_argument("Pan FV grid too large");
        const auto face_size=std::size_t(fields)*face_modes*n*n;
        auto boundary=analytic_boundary ? allocate_field(6*face_size) : decltype(allocate_field(1)){};
        auto energy=[&](const double* u) {return u+4*modes*cells;};
        auto choose=[&](const double* u,const double* gas) {
            subcell_layout layout;
            layout.choose(u,gas,nullptr,nullptr,cells,gamma,options.fallback==fv_fallback::always);
            return layout;
        };
        auto mixed=[&](const double* u,double* out,double time,const subcell_view& fv) {
            if (!fv.count) { evaluate(u,out,time);return; }
            octree_rhs_input v{};
            v.gas=u;v.energy=energy(u);v.n=n;v.dx=dx;v.gamma=gamma;v.nodes=options.nodes;
            v.fv=fv;v.periodic=!analytic_boundary;v.euler_only=true;
            if (analytic_boundary) {
                map(6*face_size,analytic_face_modes{boundary.get(),dx,time,gamma,n});
                for (int face=0;face<6;++face) v.ghost[face]=boundary.get()+face*face_size;
            }
            octree_rhs_simd(v,out,nullptr);
        };
        auto positive=[&](double* u,double* sub,const int* selected,int size) {
            for (int id=0;id<size;++id) {
                repair_fv_density{sub,nullptr}(id);
                repair_fv_thermal{sub,nullptr,nullptr,nullptr,selected,int(cells),gamma,nullptr}(id);
            }
            map(size*fields,restore_fv_field{selected,sub,u,int(cells)});
            for (int id=0;id<size;++id)
                limit_positive_cell(u+selected[id],cells,gamma,nullptr,options.nodes);
        };
        periodic_fv_steps(state,cells,gamma,dt,steps,options.integrator,allocate_field,map,
            copy,energy,choose,host_fv_indices,mixed,limit,positive);
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
}
}
