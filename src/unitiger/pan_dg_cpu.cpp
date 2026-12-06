// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_dg.hpp"
#include "octotiger/unitiger/pan_dg_oe.hpp"
#include "octotiger/unitiger/pan_dg_wave.hpp"
#include <array>
#include <chrono>
#include <string>
#include <utility>
#if __has_include(<experimental/simd>)
#include <experimental/simd>
#endif

namespace octotiger::pan_dg {
namespace {
#if __has_include(<experimental/simd>)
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

constexpr int volume_points = nq*nq*nq, face_points = nq*nq, face_modes = 10;
using face_moments = std::array<std::array<double,face_modes>,fields>;

struct tables {
    alignas(64) double phi[modes][volume_points];
    alignas(64) double grad[3][modes][volume_points];
    alignas(64) double trace[face_modes][face_points];
    alignas(64) double lift[face_modes][face_points];
    int face_mode[3][modes], parity[3][modes];
    constexpr tables() : phi{}, grad{}, trace{}, lift{}, face_mode{}, parity{} {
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
                trace[f][q] = legendre(b,node(i))*legendre(c,node(j));
                lift[f][q] = trace[f][q]*weight(i)*weight(j)*0.25;
            }
            for (int k=0; k<nq; ++k) {
                const int q = (i*nq+j)*nq+k;
                for (int m=0; m<modes; ++m) {
                    phi[m][q] = basis(m,node(i),node(j),node(k));
                    // 2 / dx from the reference-coordinate gradient, and 1/8
                    // from the reference cell average. The stage supplies 1/dx.
                    for (int a=0; a<3; ++a)
                        grad[a][m][q] = inv_mass(m)*0.25*weight(i)*weight(j)*weight(k)
                            *derivative(m,a,node(i),node(j),node(k));
                }
            }
        }
    }
};
constexpr tables quadrature{};

void volume(const double* u, const double* base, double* out, std::size_t cells,
        std::size_t cell, double gamma, double b, double dt_dx) {
    pack values[fields][volume_points/width];
    pack fluxes[3][fields][volume_points/width];
    for (int f=0; f<fields; ++f) {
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
        out[id] = u[id]+(1.0-b)*(base[id]-u[id])+dt_dx*sum(moment);
    }
}

using face_values = pack[fields][face_points/width];
void trace(const double* u, std::size_t cells, std::size_t cell, int a, bool plus,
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

void boundary_trace(int a, bool upper, int i, int j, double dx, double t, double gamma,
        face_values& values) {
    double face[fields][face_points];
    double xyz[3];
    xyz[a] = upper ? 1.0 : -1.0;
    for (int qi=0; qi<nq; ++qi) for (int qj=0; qj<nq; ++qj) {
        xyz[(a+1)%3] = -1.0+(i+0.5*(1.0+node(qi)))*dx;
        xyz[(a+2)%3] = -1.0+(j+0.5*(1.0+node(qj)))*dx;
        double point[fields];
        wave_state(xyz[0],xyz[1],xyz[2],t,gamma,point);
        for (int f=0; f<fields; ++f) face[f][qi*nq+qj]=point[f];
    }
    for (int f=0; f<fields; ++f) for (int q=0; q<face_points/width; ++q)
        values[f][q]=load(face[f]+q*width);
}

void face_flux(const double* u, std::size_t cells, std::size_t left, std::size_t right,
        int a, int i, int j, double dx, double time, double gamma, face_moments& moments) {
    face_values l, r, normal_flux;
    if (left == cells) boundary_trace(a,false,i,j,dx,time,gamma,l);
    else trace(u,cells,left,a,true,l);
    if (right == cells) boundary_trace(a,true,i,j,dx,time,gamma,r);
    else trace(u,cells,right,a,false,r);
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
void surface_line(const double* u, double* out, int n, std::size_t cells, int a,
        int i, int j, double dx, double t, double gamma, double dt_dx, bool analytic) {
    const std::size_t stride[3] = {std::size_t(n)*n,std::size_t(n),1};
    const auto first = i*stride[(a+1)%3]+j*stride[(a+2)%3];
    const auto last = first+(n-1)*stride[a];
    face_moments pair[2], periodic;
    auto* lower = &pair[0];
    auto* upper = &pair[1];
    face_flux(u,cells,analytic ? cells : last,first,a,i,j,dx,t,gamma,*lower);
    if (!analytic) periodic = *lower;
    for (int s=0; s<n; ++s) {
        const auto cell = first+s*stride[a];
        if (s+1 == n && !analytic) upper = &periodic;
        else face_flux(u,cells,cell,s+1 == n ? cells : cell+stride[a],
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
    const auto cells = cell_count(n);
    if (!state || !(dx>0) || !(gamma>1) || !(dt>0) || !std::isfinite(dx+dt+gamma) ||
            steps<1 || threads<1 ||
            (analytic_boundary && (oe || !wave_domain(n,dx))))
        throw std::invalid_argument("invalid Pan DG advance");
#ifndef _OPENMP
    if (threads != 1) throw std::invalid_argument("this build supports one DG CPU thread");
#endif
    if (oe) apply_positivity(state,n,gamma,threads);
    const auto count = cells*fields*modes;
    auto scratch1=allocate_field(count), scratch2=allocate_field(count);
    double* base=state;
    double* work=scratch1.get();
    constexpr double beta[] = {1.0,0.25,2.0/3.0};
    constexpr double stage_time[] = {0.0,1.0,0.5};
    const auto start=std::chrono::steady_clock::now();
    for (int step=0; step<steps; ++step) {
        for (int s=0; s<3; ++s) {
            const double* u = s==0 ? base : (s==1 ? work : scratch2.get());
            double* out = s==1 ? scratch2.get() : work;
            const double dt_dx=beta[s]*dt/dx, time=(step+stage_time[s])*dt;
#pragma omp parallel num_threads(threads) if(threads>1)
            {
#pragma omp for schedule(static)
                for (std::size_t c=0; c<cells; ++c)
                    volume(u,base,out,cells,c,gamma,beta[s],dt_dx);
                for (int a=0; a<3; ++a) {
#pragma omp for collapse(2) schedule(static)
                    for (int i=0; i<n; ++i) for (int j=0; j<n; ++j)
                        surface_line(u,out,n,cells,a,i,j,dx,time,gamma,dt_dx,analytic_boundary);
                }
            }
            if (oe) {
                try {
                    apply_oe(out,n,dx,gamma,dt,threads);
                } catch (const std::domain_error& error) {
                    // The caller's buffer can be the current RK destination.
                    // Restore the last accepted step before permitting a retry.
                    if (base != state) std::copy_n(base,count,state);
                    throw std::domain_error("DG step rejected after "+std::to_string(step)
                        +" completed steps: "+error.what());
                } catch (...) {
                    if (base != state) std::copy_n(base,count,state);
                    throw;
                }
            }
        }
        std::swap(base,work);
    }
    const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    if (base != state) std::copy_n(base,count,state);
    return seconds;
}
}
