// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_dg_oe.hpp"
#include "octotiger/unitiger/pan_dg.hpp"

#include <algorithm>
#include <stdexcept>

namespace octotiger::pan_dg {

namespace {
struct limiter_basis {
    alignas(64) double phi[modes-1][quadrature_points];
    constexpr limiter_basis(node_rule rule) : phi{} {
        for (int q=0; q<quadrature_points; ++q) {
            double x[3]{};
            quadrature_position(q,x,rule);
            for (int m=1; m<modes; ++m) phi[m-1][q]=basis(m,x[0],x[1],x[2]);
        }
    }
};
constexpr limiter_basis quadrature{node_rule::legendre},lobatto{node_rule::lobatto};

// Consecutive points occupy a SIMD vector. Modal sums retain their original
// order and zero modes have no work on locally constant solution components.
bool sample_field(const double* u, std::size_t stride, double constant, double* values,const limiter_basis& points=quadrature) {
    int first=1;
    while (first<modes && u[first*stride]==0.0) ++first;
    if (first==modes) return false;
    const double initial=u[first*stride];
#pragma omp simd
    for (int q=0; q<quadrature_points; ++q) values[q]=constant+initial*points.phi[first-1][q];
    for (int m=first+1; m<modes; ++m) {
        const double coeff=u[m*stride];
        if (coeff==0.0) continue;
#pragma omp simd
        for (int q=0; q<quadrature_points; ++q) values[q]+=coeff*points.phi[m-1][q];
    }
    return true;
}

double maximum_deviation(const double* u, std::size_t stride, double global_mean) {
    alignas(64) double points[quadrature_points];
    const double constant=u[0]-global_mean;
    if (!sample_field(u,stride,constant,points)) return std::abs(constant);
    double maximum=0.0;
#pragma omp simd reduction(max:maximum)
    for (int q=0; q<quadrature_points; ++q) maximum=std::max(maximum,std::abs(points[q]));
    return maximum;
}

double positivity_factor(const double* cell, std::size_t count, double gamma,node_rule rule) {
    double mean[fields], variation[fields];
    for (int f=0; f<fields; ++f) {
        mean[f]=cell[f*modes*count];
        double sum=0.0;
        for (int m=1; m<modes; ++m) sum+=std::abs(cell[(f*modes+m)*count]);
        if (!std::isfinite(sum)) return -1.0;
        variation[f]=sum;
    }
    if (!admissible_mean(mean,gamma)) return -1.0;

    // |P_j| <= 1 gives inexpensive sufficient bounds everywhere on the cell.
    double bound[fields];
    bound[0]=mean[0]-variation[0];
    bound[4]=mean[4]-variation[4];
    for (int d=1; d<=3; ++d) bound[d]=std::abs(mean[d])+variation[d];
    if (bound[0] > 1.e-12*mean[0] &&
            pressure(bound,1.0/bound[0],gamma) > 1.e-12*pressure(mean,1.0/mean[0],gamma))
        return 1.0;

    alignas(64) double samples[fields][quadrature_points];
    double theta=1.0;
    for (int set=0;set<=(rule==node_rule::lobatto);++set) {
        const auto& table=set ? lobatto : quadrature;
        for (int f=0;f<fields;++f)
            if (!sample_field(cell+f*modes*count,count,mean[f],samples[f],table))
                std::fill_n(samples[f],quadrature_points,mean[f]);
        for (int q=0;q<quadrature_points;++q) {
            double u[fields];
            for (int f=0;f<fields;++f) u[f]=samples[f][q];
            theta=std::min(theta,positivity_point(mean,u,gamma));
        }
    }
    return theta;
}
}

double oe_deviation(const double* field,std::size_t stride,double global_mean) {
    return maximum_deviation(field,stride,global_mean);
}

void apply_positivity(double* state, int n, double gamma, int threads) {
    apply_periodic_positivity(state,n,gamma,threads,node_rule::legendre);
}
void apply_periodic_positivity(double* state,int n,double gamma,int threads,node_rule rule,
        const int* selected,int selected_count) {
    const auto count=cell_count(n);
    const auto size=selected ? std::size_t(selected_count) : count;
    auto theta=allocate_field(size);
    bool invalid=false, limited=false;
#pragma omp parallel for num_threads(threads) if(threads>1) schedule(static) reduction(||:invalid,limited)
    for (std::size_t i=0; i<size; ++i) {
        theta[i]=positivity_factor(state+(selected ? selected[i] : i),count,gamma,rule);
        invalid|=theta[i]<0.0;
        limited|=theta[i]<1.0;
    }
    if (invalid) throw std::domain_error("Pan DG positivity limiter requires finite data and a positive cell mean");
    if (!limited) return;
#pragma omp parallel for num_threads(threads) if(threads>1) schedule(static)
    for (std::size_t i=0; i<size; ++i) scale_modes(state+(selected ? selected[i] : i),count,theta[i]);
}

void apply_gravity_oe(double* state,double* scratch,const double* rho_eq,const double* total_eq,
        const double* gas,int n,double dx,double gamma,double dt,int threads) {
    const auto count=cell_count(n),length=modes*count;
    const double* perturb=state;
    if (rho_eq) {
        for (std::size_t i=0;i<length;++i) {
            scratch[i]=state[i]-rho_eq[i];
            scratch[4*length+i]=state[4*length+i]-total_eq[i];
        }
        std::copy_n(state+length,3*length,scratch+length);
        perturb=scratch;
    }
    const double* thermal=gas ? gas : state+4*length;
    auto wave=[&](std::size_t i,int axis) {
        const double u[]={state[i],state[length+i],state[2*length+i],state[3*length+i],thermal[i]};
        const double inv=1./u[0];
        return std::abs(u[axis+1]*inv)+std::sqrt(gamma*pressure(u,inv,gamma)*inv);
    };
    bool invalid=false;
#pragma omp parallel for num_threads(threads) if(threads>1) schedule(static) reduction(||:invalid)
    for (std::size_t i=0; i<count; ++i) {
        double mean[fields];
        for (int f=0; f<fields; ++f) mean[f]=state[f*modes*count+i];
        mean[4]=thermal[i];
        invalid|=!admissible_mean(mean,gamma);
    }
    if (invalid) throw std::domain_error("Pan DG damping requires positive finite cell means");
    double means[fields], physical[fields],inverse_scale[fields];
    for (int f=0; f<fields; ++f) {
        const double* values=perturb+f*length;
        const double* absolute=f==4 ? thermal : state+f*length;
        double sum=0.,gas_sum=0.;
        for (std::size_t i=0;i<count;++i) {
            sum+=values[i]-values[0];
            if (rho_eq) gas_sum+=absolute[i]-absolute[0];
        }
        means[f]=values[0]+sum/count;
        physical[f]=rho_eq ? absolute[0]+gas_sum/count : means[f];
    }
    for (int f=0;f<fields;++f) {
        double maximum=0;
#pragma omp parallel for num_threads(threads) if(threads>1) schedule(static) reduction(max:maximum)
        for (std::size_t i=0;i<count;++i)
            maximum=std::max(maximum,maximum_deviation(perturb+f*length+i,count,means[f]));
        inverse_scale[f]=inverse_deviation(maximum,oe_reference_scale(f,physical,gamma));
    }
    if (std::all_of(inverse_scale,inverse_scale+fields,[](double v) { return v==0.; })) return;

    // Accumulate both incident cells' damping contributions as each shared
    // face is visited. Independent lines within each axis write disjoint
    // cells. The axis barriers preserve the ordering of every cell's sum.
    auto rates=allocate_field(4*count);
    const std::size_t steps[3]={std::size_t(n)*n,std::size_t(n),1};
    const std::size_t lines=std::size_t(n)*n;
#pragma omp parallel num_threads(threads) if(threads>1)
    {
#pragma omp for schedule(static)
        for (std::size_t i=0; i<4*count; ++i) rates[i]=0.0;
        for (int axis=0; axis<3; ++axis) {
            const auto step=steps[axis];
#pragma omp for schedule(static)
            for (std::size_t line=0; line<lines; ++line) {
                const auto first=(line/step)*step*n+line%step;
                auto i=first;
                const double first_wave=mean_wave(state+i,count,axis,gamma);
                double left_wave=first_wave;
                for (int s=0; s<n; ++s) {
                    const bool wraps=s+1==n;
                    const auto j=wraps ? first : i+step;
                    double sigma[4];
                    face_sigma(perturb+i,perturb+j,count,axis,inverse_scale,sigma);
                    const double right_wave=wraps ? first_wave : wave(j,axis);
                    for (int k=0; k<=3; ++k) {
                        rates[4*i+k]+=left_wave*sigma[k];
                        rates[4*j+k]+=right_wave*sigma[k];
                    }
                    i=j;
                    left_wave=right_wave;
                }
            }
        }
#pragma omp for schedule(static)
        for (std::size_t i=0;i<count;++i) {
            if (!rho_eq) {
                damp_rates(state+i,count,dt/dx,rates.get()+4*i);
                continue;
            }
            double sum=rates[4*i];
            for (int d=1;d<=3;++d) {
                sum+=rates[4*i+d];
                const double change=std::expm1(-dt/dx*sum);
                for (int f=0;f<fields;++f)
                    for (int m=mode_index(d,0,0);m<mode_index(d+1,0,0);++m) {
                        const auto index=(f*modes+m)*count+i;
                        state[index]+=change*perturb[index];
                    }
            }
        }
    }
}

void apply_oe(double* state,int n,double dx,double gamma,double dt,int threads) {
    apply_gravity_oe(state,nullptr,nullptr,nullptr,nullptr,n,dx,gamma,dt,threads);
    apply_positivity(state,n,gamma,threads);
}

} // namespace octotiger::pan_dg
