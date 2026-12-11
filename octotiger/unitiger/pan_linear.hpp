// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/unitiger/pan_dg_numerics.hpp"
#include "octotiger/unitiger/pan_dual_energy.hpp"
#include <cstddef>

namespace octotiger::pan_dg {
struct linear_state {
    double* state;
    double* gas_energy;
    const double* rho_eq;
    const double* gas_eq;
    std::size_t cells;
    double gamma;
    bool cell_major=false;
    bool dual_energy=false;
    double sw1=0.001;
    UNITIGER_HD std::size_t index(int f,int m,std::size_t c) const {
        return cell_major ? c*(fields+int(dual_energy))*modes+f*modes+m : (f*modes+m)*cells+c;
    }
    UNITIGER_HD double value(int f,int m,std::size_t c) const {
        return (f==4 && gas_energy) ? gas_energy[m*cells+c] : state[index(f,m,c)];
    }
    UNITIGER_HD double reference(int f,int m,std::size_t c) const {
        const double* eq=f==0 ? rho_eq : f==4 ? gas_eq : nullptr;
        return eq ? eq[m*cells+c] : 0.0;
    }
    UNITIGER_HD void store(int f,int m,std::size_t c,double v) const {
        double& total=state[index(f,m,c)];
        if (f==4 && gas_energy && gas_energy!=state+4*modes*cells) {
            double& gas=gas_energy[m*cells+c];
            total+=v-gas;
            gas=v;
        } else total=v;
    }
};
UNITIGER_HD inline bool linear_troubled(const linear_state& v,std::size_t c) {
    // Persson sensor from dg4. Use the hydrostatic perturbation when supplied.
    constexpr double noise=128*2.2204460492503131e-16;
    for (int f=0;f<fields;++f) {
        const double scale=f==0 || f==4 ? v.value(f,0,c)*v.value(f,0,c) :
            v.value(0,0,c)*v.value(4,0,c);
        double total=0,highest=0;
        for (int m=0;m<modes;++m) {
            const double a=v.value(f,m,c)-v.reference(f,m,c);
            const double energy=a*a/inv_mass(m);
            total+=energy;
            if (m>=10) highest+=energy;
        }
        if (highest>(total+noise*noise*scale)/81.0) return true;
    }
    return false;
}

UNITIGER_HD inline void linear_primitive(const linear_state& v,std::size_t c,double* w) {
    const double rho=v.value(0,0,c);
    w[0]=rho;
    double thermal=v.value(4,0,c);
    for (int i=1;i<=3;++i) {
        const double mom=v.value(i,0,c);
        w[i]=mom/rho;
        thermal-=0.5*mom*w[i];
    }
    if (v.dual_energy) {
        const double kinetic=0.5*rho*(w[1]*w[1]+w[2]*w[2]+w[3]*w[3]);
        thermal=dual_internal_energy(v.value(4,0,c),kinetic,v.value(fields,0,c),v.gamma,v.sw1);
    }
    w[4]=(v.gamma-1)*thermal;
}
UNITIGER_HD inline void linear_mean(const linear_state& v,std::size_t c,double* w) {
    linear_primitive(v,c,w);
    w[0]-=v.reference(0,0,c);
    w[4]-=(v.gamma-1)*v.reference(4,0,c);
}

UNITIGER_HD inline double linear_minmod(double a,double b,double c) {
    constexpr double theta=4./3;
    if (a>0 && b>0 && c>0) return ::fmin(theta*a,::fmin(b,theta*c));
    if (a<0 && b<0 && c<0) return ::fmax(theta*a,::fmax(b,theta*c));
    return 0;
}

// Neighbors supplies primitive mean perturbations and the center spacing in
// units of this cell's width. All writes target nonconstant modes.
template<class Neighbor>
UNITIGER_HD inline void linear_cell(const linear_state& v,std::size_t c,Neighbor neighbor) {
    if (!linear_troubled(v,c)) return;
    double w[fields],mean[fields];
    linear_primitive(v,c,w);
    linear_mean(v,c,mean);
    const double ke=0.5*(w[1]*w[1]+w[2]*w[2]+w[3]*w[3]);
    const bool cold=v.dual_energy && dual_uses_tau(v.value(4,0,c),w[0]*ke,v.sw1);
    for (int axis=0;axis<3;++axis) {
        const int m=axis+1;
        double left[fields],right[fields],delta[fields];
        const double dl=neighbor(axis,0,left),dr=neighbor(axis,1,right);
        const double rho_slope=v.value(0,m,c);
        delta[0]=rho_slope-v.reference(0,m,c);
        delta[4]=v.value(4,m,c)+ke*rho_slope-v.reference(4,m,c);
        for (int j=1;j<=3;++j) {
            const double mom=v.value(j,m,c);
            delta[j]=(mom-w[j]*rho_slope)/w[0];
            delta[4]-=w[j]*mom;
        }
        delta[4]*=v.gamma-1;
        if (cold) delta[4]=v.gamma*w[4]*v.value(fields,m,c)/v.value(fields,0,c);
        for (int f=0;f<fields;++f)
            delta[f]=linear_minmod((mean[f]-left[f])/(2*dl),delta[f],(right[f]-mean[f])/(2*dr));
        if (cold) v.store(fields,m,c,(delta[4]/w[4])*v.value(fields,0,c)/v.gamma);
        const double density=delta[0]+v.reference(0,m,c);
        v.store(0,m,c,density);
        double energy=delta[4]/(v.gamma-1)+v.reference(4,m,c)+ke*density;
        for (int j=1;j<=3;++j) {
            v.store(j,m,c,w[0]*delta[j]+w[j]*density);
            energy+=w[0]*w[j]*delta[j];
        }
        v.store(4,m,c,energy);
    }
    for (int f=0;f<fields+int(v.dual_energy);++f) for (int m=4;m<modes;++m)
        v.store(f,m,c,v.reference(f,m,c));
}
UNITIGER_HD inline std::size_t periodic_linear_neighbor(std::size_t c,int n,int d,int side) {
    const std::size_t stride=d==0 ? std::size_t(n)*n : d==1 ? n : 1;
    const int index=int(c/stride%n);
    return side ? (index==n-1 ? c-(n-1)*stride : c+stride)
                : (index==0 ? c+(n-1)*stride : c-stride);
}
inline void limit_linear_periodic(double* state,int n,double gamma,int threads,
        const double* rho_eq=nullptr,const double* gas_eq=nullptr,double* gas_energy=nullptr) {
    const std::size_t cells=std::size_t(n)*n*n;
    const linear_state v{state,gas_energy,rho_eq,gas_eq,cells,gamma};
#pragma omp parallel for schedule(static) num_threads(threads) if(threads>1)
    for (std::size_t c=0;c<cells;++c)
        linear_cell(v,c,[&](int d,int side,double* w) {
            linear_mean(v,periodic_linear_neighbor(c,n,d,side),w);
            return 1.0;
        });
}
struct linear_leaf_faces {
    const double* ghost[6]{};
    bool finer[6]{},coarser[6]{},outflow=false;
};
struct linear_leaf_neighbor {
    linear_state view;
    const double* means;
    const linear_leaf_faces& faces;
    int n,c;
    UNITIGER_HD double operator()(int d,int high,double* w) const {
        const int stride[]={n*n,n,1};
        const int coordinate=c/stride[d]%n;
        const int side=2*d+high;
        if (coordinate!=(high ? n-1 : 0)) {
            const int other=c+(high ? 1 : -1)*stride[d];
            for (int f=0;f<fields;++f) w[f]=means[f*view.cells+other];
        } else if (const double* ghost=faces.ghost[side]) {
            const int ij=(c/stride[(d+1)%3]%n)*n+c/stride[(d+2)%3]%n;
            for (int f=0;f<fields;++f) w[f]=ghost[f*n*n+ij];
            return faces.finer[side] ? 0.75 : faces.coarser[side] ? 1.5 : 1.0;
        } else {
            for (int f=0;f<fields;++f) w[f]=means[f*view.cells+c];
            if (!faces.outflow) w[1+d]=-w[1+d];
        }
        return 1;
    }
};
void limit_linear_leaf_cuda(linear_state,const double* means,const linear_leaf_faces&,int n);
void limit_linear_periodic_cuda(double* state,double* scratch,int n,double gamma,bool cell_major,
    int* invalid,const double* rho_eq=nullptr,const double* gas_eq=nullptr,double* gas_energy=nullptr);
}
