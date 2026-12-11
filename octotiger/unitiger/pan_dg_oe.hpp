// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include "octotiger/unitiger/pan_nodes.hpp"
#include <cstddef>
#include <limits>

namespace octotiger::pan_dg {

// Pan et al., section 3.6. All three directional derivatives below refer to
// the reference cell. h^k cancels their physical scale (2/h)^k in the sensor.
UNITIGER_HD constexpr int mode_index(int a, int b, int c) {
    const int d = a+b+c;
    return d*(d+1)*(d+2)/6 + (b+c)*(b+c+1)/2 + c;
}

UNITIGER_HD constexpr double legendre_partial(int n, int order, double x) {
    if (order == 0) return legendre(n,x);
    if (order == 1) return legendre_derivative(n,x);
    if (order == 2) return n == 2 ? 3.0 : (n == 3 ? 15.0*x : 0.0);
    return n == 3 ? 15.0 : 0.0;
}

inline constexpr int quadrature_points=nq*nq*nq+6*nq*nq;

UNITIGER_HD constexpr void quadrature_position(int point, double* x,node_rule rule=node_rule::legendre) {
    if (point < nq*nq*nq) {
        x[0]=node(point/(nq*nq),rule); x[1]=node(point/nq%nq,rule); x[2]=node(point%nq,rule);
    } else {
        const int face=(point-nq*nq*nq)/(nq*nq), axis=face/2;
        x[axis]=face%2 ? 1.0 : -1.0;
        x[(axis+1)%3]=node(point/nq%nq,rule); x[(axis+2)%3]=node(point%nq,rule);
    }
}

// The paper sets sigma=0 for a constant component. In planar Euler flow,
// cancellation between volume and surface pressure fluxes can leave transverse
// momentum at roundoff even though its domain mean is zero. rho*c gives that
// component a dimensional roundoff scale under changes of density or velocity
// units. Variations above the threshold still use their own measured norm.
UNITIGER_HD inline double oe_reference_scale(int field, const double* mean, double gamma) {
    const double reference=::fabs(mean[field]);
    if (field==0 || field==4) return reference;
    const double p=pressure(mean,1.0/mean[0],gamma);
    const double acoustic_momentum=::sqrt(mean[0])*::sqrt(p)*::sqrt(gamma);
    return ::fmax(reference,acoustic_momentum);
}

UNITIGER_HD inline double inverse_deviation(double maximum, double reference) {
    return maximum > 32.0*std::numeric_limits<double>::epsilon()*reference
        ? 1.0/maximum : 0.0;
}

UNITIGER_HD constexpr double oe_scale(int order) {
    constexpr double scale[4]={0.1,0.6,1.0,14.0/15.0}; // (2k+1) 2^k / (10 k!)
    return scale[order];
}

UNITIGER_HD inline double derivative_jump_average(const double* traces, int dn, int dt, int db) {
    const int remaining=3-dn-dt-db;
    if (remaining == 0) {
        // Highest derivatives are constant over the face.
        return ::fabs(traces[mode_index(dn,dt,db)]
            *legendre_partial(dt,dt,1.0)*legendre_partial(db,db,1.0));
    }
    double average=0.0;
    for (int i=0; i<nq; ++i)
        for (int j=0; j<nq; ++j) {
            double jump=0.0;
            for (int b=dt; b<=3-dn-db; ++b) {
                double row=0.0;
                for (int c=db; c<=3-dn-b; ++c)
                    row += traces[mode_index(dn,b,c)]*legendre_partial(c,db,node(j));
                jump += row*legendre_partial(b,dt,node(i));
            }
            average += 0.25*weight(i)*weight(j)*::fabs(jump);
        }
    return average;
}

// The bitangential contractions are independent of the first quadrature
// coordinate. P3 needs at most four four-point rows. Specializing each of
// the 20 derivative triples makes all degree bounds and indices constant.
template<int dn,int dt,int db>
inline void integrate_jump(const double* traces,double* score) {
    constexpr int order=dn+dt+db,remaining=3-order;
    if constexpr (!remaining) {
        score[order]+=::fabs(traces[mode_index(dn,dt,db)]
            *legendre_partial(dt,dt,1.0)*legendre_partial(db,db,1.0));
    } else {
        double rows[remaining+1][nq];
        for (int b=0;b<=remaining;++b) for (int j=0;j<nq;++j) {
            double row=0.0;
            for (int c=db;c<=3-dn-dt-b;++c)
                row+=traces[mode_index(dn,dt+b,c)]*legendre_partial(c,db,node(j));
            rows[b][j]=row;
        }
        double average=0.0;
        for (int i=0;i<nq;++i) for (int j=0;j<nq;++j) {
            double jump=0.0;
            for (int b=0;b<=remaining;++b)
                jump+=rows[b][j]*legendre_partial(dt+b,dt,node(i));
            average+=0.25*weight(i)*weight(j)*::fabs(jump);
        }
        score[order]+=average;
    }
    if constexpr (order<3) integrate_jump<dn,dt,db+1>(traces,score);
    else if constexpr (dn+dt<3) integrate_jump<dn,dt+1,0>(traces,score);
    else if constexpr (dn<3) integrate_jump<dn+1,0,0>(traces,score);
}

// Left is the cell on the negative side of a shared Cartesian face. For
// each normal derivative, form the two-dimensional polynomial of its jump
// once. Its tangential derivatives give every mixed jump in equation (3.37).
UNITIGER_HD inline void field_jump(const double* left,std::size_t left_stride,
        const double* right,std::size_t right_stride,int axis,int f,bool mirror_left,
        bool mirror_right,double* scores) {
    const int tangent=(axis+1)%3, bitangent=(axis+2)%3;
    double traces[modes];
    for (int m=0; m<modes; ++m) traces[m]=0.0;
    for (int m=0; m<modes; ++m) {
        const int a=degree(m,axis), b=degree(m,tangent), c=degree(m,bitangent);
        const int idx=m;
        double l=left[idx*left_stride], r=right[idx*right_stride];
        if ((mirror_left || mirror_right) && ((a+(f==axis+1))&1)) {
            if (mirror_left) l=-l;
            if (mirror_right) r=-r;
        }
        for (int dn=0; dn<=a; ++dn) {
            const double jump = (a-dn)%2 ? l+r : l-r;
            traces[mode_index(dn,b,c)] += legendre_partial(a,dn,1.0)*jump;
        }
    }
    bool nonzero=false;
    for (double x:traces) nonzero|=x!=0.0;
    if (!nonzero) return;

    double by_order[4] = {0.0,0.0,0.0,0.0}; // sums of absolute face integrals
#ifdef __CUDA_ARCH__
    for (int dn=0; dn<=3; ++dn) {
        for (int dt=0; dt<=3-dn; ++dt) {
            for (int db=0; db<=3-dn-dt; ++db) {
                by_order[dn+dt+db] += derivative_jump_average(traces,dn,dt,db);
            }
        }
    }
#else
    integrate_jump<0,0,0>(traces,by_order);
#endif
    for (int k=0;k<4;++k) scores[k]+=by_order[k];
}

UNITIGER_HD inline void face_sigma_strided(const double* left, std::size_t left_stride,
        const double* right, std::size_t right_stride, int axis, const double* inverse_scale,
        double* sigma, bool mirror_left=false, bool mirror_right=false) {
    for (int k=0;k<4;++k) sigma[k]=0;
    for (int f=0;f<fields;++f) if (inverse_scale[f]!=0) {
        double score[4]{};
        field_jump(left+f*modes*left_stride,left_stride,right+f*modes*right_stride,right_stride,
            axis,f,mirror_left,mirror_right,score);
        for (int k=0;k<4;++k) sigma[k]=::fmax(sigma[k],oe_scale(k)*score[k]*inverse_scale[f]);
    }
}

UNITIGER_HD inline void face_sigma(const double* left, const double* right,
        std::size_t stride, int axis, const double* inverse_scale, double* sigma) {
    face_sigma_strided(left,stride,right,stride,axis,inverse_scale,sigma);
}

// Only the 19 higher modes change. Their damping rates accumulate by degree.
UNITIGER_HD inline void damp_rates(double* cell, std::size_t stride, double dt_over_dx,
        const double* rates) {
    double accumulated=rates[0];
    for (int d=1; d<=3; ++d) {
        accumulated+=rates[d];
        const double factor=::exp(-dt_over_dx*accumulated);
        if (factor == 1.0) continue;
        const int begin=mode_index(d,0,0), end=mode_index(d+1,0,0);
        for (int f=0; f<fields; ++f)
            for (int m=begin; m<end; ++m)
                cell[(f*modes+m)*stride] *= factor;
    }
}

UNITIGER_HD inline double mean_wave(const double* cell, std::size_t stride,
        int axis, double gamma) {
    double u[fields];
    for (int f=0; f<fields; ++f) u[f]=cell[f*modes*stride];
    const double inv_rho=1.0/u[0];
    return ::fabs(u[axis+1]*inv_rho)+::sqrt(gamma*pressure(u,inv_rho,gamma)*inv_rho);
}

UNITIGER_HD inline bool admissible_mean(const double* u, double gamma) {
    if (!(u[0]>0.0) || !std::isfinite(u[0])) return false;
    const double p=pressure(u,1.0/u[0],gamma);
    return p>0.0 && std::isfinite(p);
}

// Conservative convex scaling toward a positive cell mean, following Zhang
// and Shu (JCP 229, 8918, 2010). Internal energy is concave on rho>0, so
// each quadrature point contributes one interval of admissible factors.
UNITIGER_HD inline double positivity_point(const double* mean, const double* u, double gamma) {
    if (!admissible_mean(mean,gamma)) return -1.0;
    for (int f=0; f<fields; ++f) if (!std::isfinite(u[f])) return -1.0;
    const double floor_rho=1.e-12*mean[0];
    const double floor_p=1.e-12*pressure(mean,1.0/mean[0],gamma);
    if (u[0]>floor_rho) {
        const double p=pressure(u,1.0/u[0],gamma);
        if (p>floor_p && std::isfinite(p)) return 1.0;
    }

    // Restrict density first; bisect the remaining interval only when
    // pressure requires further limiting. Both endpoint states are finite.
    double hi=u[0]>floor_rho ? 1.0 : (mean[0]-floor_rho)/(mean[0]-u[0]);
    double lo=0.0;
    for (int i=0; i<54; ++i) {
        const double t=(i==0) ? hi : 0.5*(lo+hi);
        double trial[fields];
        for (int f=0; f<fields; ++f) trial[f]=(1.0-t)*mean[f]+t*u[f];
        const double p=trial[0]>0.0 ? pressure(trial,1.0/trial[0],gamma) : 0.0;
        if (p>floor_p && std::isfinite(p)) {
            lo=t;
            if (i==0) break;
        } else {
            hi=t;
        }
    }
    // The nodal state is evaluated again from scaled modal coefficients.
    return lo*(1.0-128.0*std::numeric_limits<double>::epsilon());
}

UNITIGER_HD inline void scale_modes(double* cell, std::size_t stride, double theta) {
    if (theta == 1.0) return;
    for (int f=0; f<fields; ++f)
        for (int m=1; m<modes; ++m) cell[(f*modes+m)*stride]*=theta;
}

double oe_deviation(const double* field,std::size_t stride,double global_mean);
void apply_positivity(double* state, int n, double gamma, int threads=1);
void apply_periodic_positivity(double* state,int n,double gamma,int threads,node_rule rule,
    const int* selected=nullptr,int selected_count=0);
void apply_oe(double* state, int n, double dx, double gamma, double dt, int threads=1);
void apply_gravity_oe(double* state,double* scratch,const double* rho_eq,const double* total_eq,
    const double* gas,int n,double dx,double gamma,double dt,int threads);

} // namespace octotiger::pan_dg
