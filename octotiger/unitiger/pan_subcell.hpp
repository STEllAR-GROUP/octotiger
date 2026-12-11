// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/unitiger/pan_fv_checkpoint.hpp"

#include "octotiger/unitiger/pan_dg_gravity_operator.hpp"
#include "octotiger/unitiger/pan_dg_oe.hpp"
#include <algorithm>
#include <cstddef>
#include <vector>
#include <stdexcept>

namespace octotiger::pan_dg {
inline constexpr int subcell_face=49;

// Exact subinterval averages of P_n(x), x = center + xi/7.
UNITIGER_HD constexpr double subcell_basis(int k,int i) {
    const int r=2*i+1-subcell_width;
    return k==0 ? 1.0 : k==1 ? r/7.0 : k==2 ? (3*r*r-48)/98.0 : r*(5*r*r-142)/686.0;
}
UNITIGER_HD constexpr double subcell_pair(int a,int b) {
    double sum=0;
    for (int i=0;i<subcell_width;++i) sum+=subcell_basis(a,i)*subcell_basis(b,i);
    return sum/subcell_width;
}

// The discrete averages of P0,P1,P2,P3 are orthogonal by parity and mean,
// apart from the P1-P3 pair on a single coordinate axis. In the total-degree
// P3 space only the three pure linear modes couple to their pure cubics.
// Inverting these three Gram blocks gives the constrained least-squares lift.
UNITIGER_HD constexpr double subcell_trial(int m,int i,int j,int k) {
    return subcell_basis(degree(m,0),i)*subcell_basis(degree(m,1),j)*subcell_basis(degree(m,2),k);
}

UNITIGER_HD constexpr double subcell_dual(int m,int i,int j,int k) {
    constexpr double norms[4]={1,subcell_pair(1,1),subcell_pair(2,2),subcell_pair(3,3)};
    constexpr double cross=subcell_pair(1,3);
    constexpr double det=norms[1]*norms[3]-cross*cross;
    const int p[]={degree(m,0),degree(m,1),degree(m,2)},coord[]={i,j,k};
    const int order=p[0]+p[1]+p[2];
    if (order==1 || order==3) for (int d=0;d<3;++d) if (p[d]==order) {
        const int partner=4-order;
        return (norms[partner]*subcell_basis(order,coord[d])-cross*subcell_basis(partner,coord[d]))/det;
    }
    return subcell_trial(m,i,j,k)/(norms[p[0]]*norms[p[1]]*norms[p[2]]);
}

UNITIGER_HD inline double subcell_average(const double* modal,std::size_t stride,int sub) {
    double result=modal[0];
    for (int m=1;m<modes;++m) result=::fma(modal[m*stride],subcell_trial(m,sub/49,sub/7%7,sub%7),result);
    return result;
}
UNITIGER_HD inline void subcell_project(const double* modal,std::size_t stride,double* values) {
    for (int s=0;s<subcells_per_cell;++s) values[s]=subcell_average(modal,stride,s);
}
UNITIGER_HD inline double subcell_mean(const double* values) {
    double sum=0,error=0;
    for (int s=0;s<subcells_per_cell;++s) {
        const double y=(values[s]-values[0])-error,next=sum+y;
        error=(next-sum)-y;
        sum=next;
    }
    return values[0]+sum/subcells_per_cell;
}
UNITIGER_HD inline void subcell_reconstruct(const double* values,double* modal,std::size_t stride) {
    const double mean=subcell_mean(values);
    modal[0]=mean;
    for (int m=1;m<modes;++m) {
        double sum=0;
        for (int s=0;s<subcells_per_cell;++s)
            sum+=(values[s]-mean)*subcell_dual(m,s/49,s/7%7,s%7);
        modal[m*stride]=sum/subcells_per_cell;
    }
}

// Persson & Peraire's excess highest-mode energy criterion in a modal mass
// norm. The well-balanced sensor measures deviations from hydrostatic data.
UNITIGER_HD inline bool subcell_sensed(const double* modal,const double* reference,
        std::size_t stride) {
    double all=0,highest=0;
    for (int m=0;m<modes;++m) {
        const double x=modal[m*stride]-(reference ? reference[m*stride] : 0.0);
        const double e=(x*x)/inv_mass(m);
        all+=e;
        if (degree(m,0)+degree(m,1)+degree(m,2)==3) highest+=e;
    }
    return highest>all/(3.0*3*3*3);
}

struct subcell_layout {
    std::vector<int> index,selected;
    std::vector<double> reference_scale;
    // Inputs use [field][mode][cell] layout; thermal energy is separate
    // when the conserved energy contains a gravitational contribution.
    void choose(const double* gas,const double* energy,const double* rho_eq,const double* energy_eq,
        int cells,double gamma,bool force);
};
// Populate a compact selected-cell block. The five conserved fields may use
// gravitational total energy; thermal positivity uses the gas-energy field.
UNITIGER_HD inline double subcell_limit_density(double* u);

inline bool subcell_initialize(const double* state,const double* energy,int cells,
        const subcell_layout& layout,double gamma,double* sub,const int* retained=nullptr,bool dual_energy=false) {
    const int nf=fields+int(dual_energy);
    bool limited=false;
    for (std::size_t id=0;id<layout.selected.size();++id) {
        const int cell=layout.selected[id];
        if (retained && retained[cell]>=0) continue;
        auto* u=sub+id*nf*subcells_per_cell;
        if (dual_energy) {
            for (int f=0;f<nf;++f)
                subcell_project(state+f*modes*cells+cell,cells,u+f*subcells_per_cell);
            const double density_scale=subcell_limit_density(u);
            const double tau_scale=subcell_limit_density(u+fields*subcells_per_cell);
            if (!(density_scale>=0 && tau_scale>=0))
                throw std::domain_error("Inadmissible density or entropy mean before Pan FV fallback");
            limited|=density_scale<1 || tau_scale<1;
            continue;
        }
        double thermal[subcells_per_cell],mean[fields];
        for (int f=0;f<fields;++f) {
            const auto* modal=state+f*modes*cells+cell;
            subcell_project(modal,cells,u+f*subcells_per_cell);
            mean[f]=f==4 ? energy[cell] : modal[0];
        }
        subcell_project(energy+cell,cells,thermal);
        if (!admissible_mean(mean,gamma)) throw std::domain_error("Nonpositive cell mean before Pan FV fallback");
        double theta=1;
        for (int s=0;s<subcells_per_cell;++s) {
            double point[fields];
            for (int f=0;f<fields;++f) {
                point[f]=f==4 ? thermal[s] : u[f*subcells_per_cell+s];
                if (!std::isfinite(point[f])) throw std::domain_error("Nonfinite Pan subcell projection");
            }
            theta=std::min(theta,positivity_point(mean,point,gamma));
        }
        if (theta<1) {
            limited=true;
            for (int f=0;f<fields;++f) {
                const double center=state[f*modes*cells+cell];
                for (int s=0;s<subcells_per_cell;++s) {
                    auto& a=u[f*subcells_per_cell+s];
                    a=::fma(theta,a-center,center);
                }
            }
        }
    }
    return limited;
}
inline void subcell_restore(const subcell_layout& layout,const double* sub,double* state,int cells,int nf=fields,int state_fields=fields) {
    for (std::size_t id=0;id<layout.selected.size();++id)
        for (int f=0;f<nf;++f) subcell_reconstruct(sub+(id*state_fields+f)*subcells_per_cell,
            state+f*modes*cells+layout.selected[id],cells);
}

UNITIGER_HD inline double subcell_interval(int k,int i,int half) {
    if (half<0) return subcell_basis(k,i);
    const double x=(2*i+1+2*subcell_width*(half-1))/double(2*subcell_width);
    constexpr double variance=1.0/(12*subcell_width*subcell_width);
    return k==0?1:k==1?x:k==2?0.5*(3*(x*x+variance)-1):0.5*x*(5*(x*x+3*variance)-3);
}
UNITIGER_HD inline double fv_test(int m,int axis,bool high,int i,int j,int child) {
    const double sign=high || !(degree(m,axis)&1) ? 1.0 : -1.0;
    return sign*subcell_interval(degree(m,(axis+1)%3),i,child<0?-1:child/2)
        *subcell_interval(degree(m,(axis+2)%3),j,child<0?-1:child%2);
}
UNITIGER_HD inline double modal_subface(const double* p,int cells,int c,int axis,bool high,
        int i,int j,int child) {
    double value=p[c];
    for (int m=1;m<modes;++m) value+=p[m*cells+c]*fv_test(m,axis,high,i,j,child);
    return value;
}
UNITIGER_HD constexpr double subcell_bernstein(int degree,int control) {
    constexpr double transform[4][4]={
        {1,1,1,1},{-1,-1.0/3,1.0/3,1},{1,-1,-1,1},{-1,3,-3,1}};
    return transform[degree][control];
}
UNITIGER_HD inline bool subcell_troubled(const double* gas,const double* energy,const double* rho_eq,
        const double* energy_eq,int cells,int c,double gamma) {
    bool troubled=subcell_sensed(gas+c,rho_eq ? rho_eq+c : nullptr,cells)
        || subcell_sensed(energy+c,energy_eq ? energy_eq+c : nullptr,cells);
    // |P_j|<=1 also bounds every subcell average. Smooth fields can
    // certify all 343 states with a single pass over their coefficients.
    for (int f=1;f<4 && !troubled;++f) troubled=subcell_sensed(gas+f*modes*cells+c,nullptr,cells);
    if (troubled) return true;
    double lo[fields];
    for (int f=0;f<fields;++f) {
        const auto* u=(f==4 ? energy : gas+f*modes*cells)+c;
        double radius=0;
        for (int m=1;m<modes;++m) radius+=::fabs(u[m*cells]);
        lo[f]=(f==0 || f==4) ? u[0]-radius : ::fabs(u[0])+radius;
    }
    const bool certified=admissible_mean(lo,gamma);
    if (certified) return false;
    // The physical Euler domain is convex. Positive Bernstein control
    // states certify the complete polynomial, including every mortar trace.
    bool bernstein=true;
    for (int q=0;q<64 && bernstein;++q) {
        double point[fields];
        for (int f=0;f<fields;++f) point[f]=f==4?energy[c]:gas[f*modes*cells+c];
        for (int m=1;m<modes;++m) {
            const double b=subcell_bernstein(degree(m,0),q/16)*subcell_bernstein(degree(m,1),q/4%4)
                *subcell_bernstein(degree(m,2),q%4);
            for (int f=0;f<fields;++f)
                point[f]+=b*(f==4?energy[m*cells+c]:gas[(f*modes+m)*cells+c]);
        }
        bernstein=admissible_mean(point,gamma);
    }
    if (bernstein) return false;
    for (int s=0;s<subcells_per_cell && !troubled;++s) {
        double point[fields];
        for (int f=0;f<fields;++f)
            point[f]=subcell_average((f==4 ? energy : gas+f*modes*cells)+c,cells,s);
        troubled=!admissible_mean(point,gamma);
    }
    // DG neighbors of a selected cell supply *averaged* subface states to
    // HLLC. Check their 1/7 traces including both halves of a 2:1 mortar.
    // Certified fields cover all of these points without a quadrature loop.
    if (!troubled) {
        for (int side=0;side<6;++side) for (int child=-1;child<4;++child)
            for (int i=0;i<7;++i) for (int j=0;j<7;++j) {
                double point[fields];
                for (int f=0;f<fields;++f) point[f]=modal_subface(f==4?energy:gas+f*modes*cells,
                    cells,c,side/2,side&1,i,j,child);
                if (!admissible_mean(point,gamma)) return true;
            }
    }
    return troubled;
}
UNITIGER_HD inline double subcell_equilibrium_scale(const double* rho,const double* thermal,
        int cells,int c,double gamma,bool reference_is_pressure=false) {
    const double factor=reference_is_pressure ? 1/(gamma-1) : 1;
    const double mean[fields]={rho[c],0,0,0,thermal[c]*factor};
    double lower_rho=mean[0],lower_e=mean[4];
    for (int m=1;m<modes;++m) {
        lower_rho-=::fabs(rho[m*cells+c]);
        lower_e-=::fabs(thermal[m*cells+c]*factor);
    }
    if (lower_rho>0 && lower_e>0) return 1;
    double theta=1;
    for (int sub=0;sub<343;++sub) {
        const double point[fields]={subcell_average(rho+c,cells,sub),0,0,0,
            factor*subcell_average(thermal+c,cells,sub)};
        theta=::fmin(theta,positivity_point(mean,point,gamma));
    }
    return theta;
}
inline void subcell_layout::choose(const double* gas,const double* energy,const double* rho_eq,
        const double* energy_eq,int cells,double gamma,bool force) {
    index.assign(cells,-1);
    selected.clear();
    reference_scale.clear();
    for (int c=0;c<cells;++c) {
        const bool troubled=force || subcell_troubled(gas,energy,rho_eq,energy_eq,cells,c,gamma);
        if (troubled) {
            index[c]=int(selected.size());
            selected.push_back(c);
            if (rho_eq && energy_eq)
                reference_scale.push_back(subcell_equilibrium_scale(rho_eq,energy_eq,cells,c,gamma));
        }
    }
}

// The DG LDG operator defines the binding-energy polynomial. Applying its
// subcell averages retains exactly the same total-energy convention, including
// the periodic mean or supplied hydrostatic reference used by the caller.
inline void subcell_thermal(const subcell_layout& layout,const double* total_modal,
        const double* gas_modal,int cells,const double* sub,double* gas,int state_fields=fields) {
    for (std::size_t id=0;id<layout.selected.size();++id) {
        const int c=layout.selected[id];
        double correction[modes];
        for (int m=0;m<modes;++m) correction[m]=gas_modal[m*cells+c]-total_modal[m*cells+c];
        for (int s=0;s<subcells_per_cell;++s)
            gas[id*subcells_per_cell+s]=sub[(id*state_fields+4)*subcells_per_cell+s]
                +subcell_average(correction,1,s);
    }
}
// A negative return denotes a nonphysical conserved cell mean. The caller
// may retry the step. A value below one denotes a conservative rescaling.
UNITIGER_HD inline double subcell_limit_density(double* u) {
    double least=u[0];
    for (int s=0;s<343;++s) {
        if (!std::isfinite(u[s])) return -1;
        least=::fmin(least,u[s]);
    }
    if (least>0) return 1;
    const double mean=subcell_mean(u);
    if (!(mean>0) || !std::isfinite(mean)) return -1;
    const double theta=(1.0-64*std::numeric_limits<double>::epsilon())*mean/(mean-least);
    for (int s=0;s<343;++s) u[s]=::fma(theta,u[s]-mean,mean);
    return theta;
}
UNITIGER_HD inline double subcell_limit_thermal(double* u,double* gas,double gamma) {
    bool good=true;
    for (int s=0;s<343;++s) {
        double point[fields];
        for (int f=0;f<fields;++f) {
            point[f]=f==4?gas[s]:u[f*343+s];
            if (!std::isfinite(point[f])) return -1;
        }
        if (!(point[0]>0)) return -1;
        good&=admissible_mean(point,gamma);
    }
    if (good) return 1;
    double mean[fields];
    for (int f=0;f<fields;++f) mean[f]=subcell_mean(f==4?gas:u+f*343);
    if (!admissible_mean(mean,gamma)) return -1;
    double theta=1;
    for (int s=0;s<343;++s) {
        const double ratio=u[s]/mean[0];
        double anchor[fields],point[fields];
        anchor[0]=point[0]=u[s];
        for (int f=1;f<fields;++f) {
            anchor[f]=mean[f]*ratio;
            point[f]=f==4?gas[s]:u[f*343+s];
        }
        theta=::fmin(theta,positivity_point(anchor,point,gamma));
    }
    if (!(theta>=0)) return -1;
    for (int s=0;s<343;++s) {
        const double ratio=u[s]/mean[0];
        for (int f=1;f<4;++f) {
            const double anchor=mean[f]*ratio;
            u[f*343+s]=::fma(theta,u[f*343+s]-anchor,anchor);
        }
        const double anchor=mean[4]*ratio,old=gas[s];
        gas[s]=::fma(theta,old-anchor,anchor);
        if (gas!=u+4*343) u[4*343+s]+=gas[s]-old;
    }
    return theta;
}
struct subcell_view {
    const int* index=nullptr;
    const int* selected=nullptr;
    int count=0;
    // [compact cell][field][subcell]; gas_energy is [compact cell][subcell].
    const double* conserved=nullptr;
    const double* gas_energy=nullptr;
    double* rhs=nullptr;
    const double* reference_scale=nullptr;
};
}
