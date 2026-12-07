#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cweno_rhs {
constexpr double floor_value = 1e-12;
constexpr std::array<double, 3> point = {-0.77459666924148337704, 0., 0.77459666924148337704};
// Weights integrate the mean over [-1,1].
constexpr std::array<double, 3> weight = {5./18., 4./9., 5./18.};
struct Face : std::array<V,3> {
    Face() {
#ifndef NDEBUG
        for (V& v : *this) v.fill(std::numeric_limits<double>::signaling_NaN());
#endif
    }
};

inline double pressure(const V& v) {
    return (gamma_gas-1.)*(v[3] - 0.5*(v[1]*v[1]+v[2]*v[2])/v[0]);
}

inline void record(const V& v, double& rho_min, double& p_min) {
    for (double component : v)
        if (!std::isfinite(component))
            throw std::runtime_error("nonfinite Euler state");
    rho_min = std::min(rho_min,v[0]);
    if (v[0] > 0.) {
        const double p = pressure(v);
        if (!std::isfinite(p))
            throw std::runtime_error("nonfinite Euler pressure");
        p_min = std::min(p_min,p);
    }
}

inline V blend(const V& a, const V& v, double theta) {
    V result;
    for (int k=0;k<4;++k)
        result[k] = a[k]+theta*(v[k]-a[k]);
    return result;
}

// Nodes 0..11 are west, east, south and north faces. The remaining nine
// give the cell integral used in the two first-moment equations.
using Nodes = std::array<V,21>;
inline double check_nodes(Nodes& nodes, const V& a, bool protect, Stats& stats) {
    double rho_min=std::numeric_limits<double>::infinity();
    double p_min=std::numeric_limits<double>::infinity();
    for (const V& v : nodes)
        record(v,rho_min,p_min);
    stats.rho_raw=std::min(stats.rho_raw,rho_min);
    stats.p_raw=std::min(stats.p_raw,p_min);
    const double bound = protect ? floor_value : 0.;
    if (rho_min > bound && p_min > bound) {
        stats.rho_used=std::min(stats.rho_used,rho_min);
        stats.p_used=std::min(stats.p_used,p_min);
        return 1.;
    }
    if (!protect)
        throw std::runtime_error("inadmissible reconstructed state");
    double theta=1.;
    if (rho_min < floor_value)
        theta=std::clamp((a[0]-floor_value)/(a[0]-rho_min),0.,1.);
    for (const V& v : nodes) {
        auto admissible = [&](double t) {
            const V q=blend(a,v,t);
            return q[0]>=floor_value && pressure(q)>=floor_value;
        };
        if (admissible(theta))
            continue;
        double low=0., high=theta;
        for (int iter=0;iter<52;++iter) {
            const double mid=0.5*(low+high);
            if (admissible(mid)) low=mid;
            else high=mid;
        }
        theta=low;
    }
    if (theta<1.) {
        ++stats.scaled;
        theta*=1.-1.e-12;
        for (V& v : nodes)
            v=blend(a,v,theta);
    }
    rho_min=std::numeric_limits<double>::infinity();
    p_min=std::numeric_limits<double>::infinity();
    for (const V& v : nodes)
        record(v,rho_min,p_min);
    stats.rho_used=std::min(stats.rho_used,rho_min);
    stats.p_used=std::min(stats.p_used,p_min);
    if (rho_min<floor_value || p_min<floor_value)
        throw std::runtime_error("positivity scaling failed");
    return theta;
}

inline V physical_flux(const V& v, double p, int axis) {
    const double speed=v[axis+1]/v[0];
    V f={v[axis+1], speed*v[1], speed*v[2], speed*(v[3]+p)};
    f[axis+1]+=p;
    return f;
}

// Each call scatters one shared numerical flux into its adjacent residuals.
// A missing pointer denotes a physical boundary.
inline void face_flux(const Face& left, const Face& right, int axis,
                      double inv_h, Cell* lo, Cell* hi) {
    for (int n=0;n<3;++n) {
        const V& l=left[n];
        const V& r=right[n];
        const double pl=pressure(l), pr=pressure(r);
        const V fl=physical_flux(l,pl,axis), fr=physical_flux(r,pr,axis);
        const double speed=std::max(std::abs(l[axis+1]/l[0])+std::sqrt(gamma_gas*pl/l[0]),
                                    std::abs(r[axis+1]/r[0])+std::sqrt(gamma_gas*pr/r[0]));
        for (int k=0;k<4;++k) {
            const double f=0.5*weight[n]*inv_h*(fl[k]+fr[k]-speed*(r[k]-l[k]));
            if (lo) {
                lo->a[k]-=f;
                lo->bx[k]-=3.*f*(axis==0 ? 1. : point[n]);
                lo->by[k]-=3.*f*(axis==1 ? 1. : point[n]);
            }
            if (hi) {
                hi->a[k]+=f;
                hi->bx[k]+=3.*f*(axis==0 ? -1. : point[n]);
                hi->by[k]+=3.*f*(axis==1 ? -1. : point[n]);
            }
        }
    }
}
}

inline void rhs(const std::vector<Cell>& u,int nx,int ny,double h,bool periodic,
                bool nonlinear,bool project,bool protect,std::vector<Cell>& base,
                std::vector<Cell>& deriv,Stats& stats) {
    using namespace cweno_rhs;
    base=u;
    deriv.assign(u.size(),Cell{V{}, V{}, V{}});
    const double inv_h=1./h;
    auto get = [&](int i,int j) {
        if (i>=0 && i<nx && j>=0 && j<ny)
            return u[j*nx+i];
        if (periodic) {
            i=(i+nx)%nx;
            j=(j+ny)%ny;
            return u[j*nx+i];
        }
        Cell exterior=u[std::clamp(j,0,ny-1)*nx+std::clamp(i,0,nx-1)];
        if (i<0 || i>=nx) exterior.bx={};
        if (j<0 || j>=ny) exterior.by={};
        return exterior;
    };
    std::vector<Face> row_top(nx), first_bottom(periodic ? nx : 0);
    for (int j=0;j<ny;++j) {
        Face prev_right, first_left;
        for (int i=0;i<nx;++i) {
            const int index=j*nx+i;
            const Cell& c=u[index];
            ++stats.cells;
            record(c.a,stats.rho_mean,stats.p_mean);
            if (!(c.a[0]>(protect ? floor_value : 0.) && pressure(c.a)>(protect ? floor_value : 0.)))
                throw std::runtime_error("inadmissible stage mean");
            stats.max_b=std::max({stats.max_b,std::abs(c.bx[0]),std::abs(c.by[0])});
            double central;
            const Poly poly=reconstruct(get,i,j,h,nonlinear,central);
            if (!std::isfinite(central))
                throw std::runtime_error("nonfinite CWENO weight");
            const bool flagged=central<0.4;
            stats.flagged+=flagged;
            Nodes nodes;
            for (int n=0;n<3;++n) {
                nodes[n]=eval(poly,-1.,point[n]);
                nodes[3+n]=eval(poly,1.,point[n]);
                nodes[6+n]=eval(poly,point[n],-1.);
                nodes[9+n]=eval(poly,point[n],1.);
                for (int m=0;m<3;++m)
                    nodes[12+3*n+m]=eval(poly,point[m],point[n]);
            }
            const double theta=check_nodes(nodes,c.a,protect,stats);
            if (project && (flagged || theta<1.)) {
                for (int k=0;k<4;++k) {
                    base[index].bx[k]=theta*poly.c[1][k];
                    base[index].by[k]=theta*poly.c[2][k];
                }
            }
            Cell& d=deriv[index];
            // d(3<xi U>)/dt contains +6<F_x>/h. Eta gives +6<F_y>/h.
            for (int n=0;n<3;++n) {
                for (int m=0;m<3;++m) {
                    const V& v=nodes[12+3*n+m];
                    const double p=pressure(v);
                    const V f=physical_flux(v,p,0), g=physical_flux(v,p,1);
                    const double w=6.*inv_h*weight[n]*weight[m];
                    for (int k=0;k<4;++k) {
                        d.bx[k]+=w*f[k];
                        d.by[k]+=w*g[k];
                    }
                }
            }
            Face left, right, bottom, top;
            for (int n=0;n<3;++n) {
                left[n]=nodes[n];
                right[n]=nodes[3+n];
                bottom[n]=nodes[6+n];
                top[n]=nodes[9+n];
            }
            if (i>0) face_flux(prev_right,left,0,inv_h,&deriv[index-1],&d);
            else if (periodic) first_left=left;
            else face_flux(left,left,0,inv_h,nullptr,&d);
            if (i==nx-1) {
                if (periodic) face_flux(right,first_left,0,inv_h,&d,&deriv[j*nx]);
                else face_flux(right,right,0,inv_h,&d,nullptr);
            }
            prev_right=right;
            if (j>0) face_flux(row_top[i],bottom,1,inv_h,&deriv[index-nx],&d);
            else if (periodic) first_bottom[i]=bottom;
            else face_flux(bottom,bottom,1,inv_h,nullptr,&d);
            if (j==ny-1) {
                if (periodic) face_flux(top,first_bottom[i],1,inv_h,&d,&deriv[i]);
                else face_flux(top,top,1,inv_h,&d,nullptr);
            }
            row_top[i]=top;
        }
    }
}
