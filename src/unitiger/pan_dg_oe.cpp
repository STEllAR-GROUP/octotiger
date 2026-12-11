// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_dg_oe.hpp"
#include "octotiger/unitiger/pan_dg.hpp"

#include <algorithm>
#include <stdexcept>

namespace octotiger::pan_dg {

namespace {
struct limiter_basis {
    alignas(64) double phi[modes-1][quadrature_points];
    constexpr limiter_basis() : phi{} {
        for (int q=0; q<quadrature_points; ++q) {
            double x[3]{};
            quadrature_position(q,x);
            for (int m=1; m<modes; ++m) phi[m-1][q]=basis(m,x[0],x[1],x[2]);
        }
    }
};
constexpr limiter_basis quadrature{};

// Consecutive points occupy a SIMD vector. Modal sums retain their original
// order and zero modes have no work on locally constant solution components.
bool sample_field(const double* u, std::size_t stride, double constant, double* values) {
    int first=1;
    while (first<modes && u[first*stride]==0.0) ++first;
    if (first==modes) return false;
    const double initial=u[first*stride];
#pragma omp simd
    for (int q=0; q<quadrature_points; ++q) values[q]=constant+initial*quadrature.phi[first-1][q];
    for (int m=first+1; m<modes; ++m) {
        const double coeff=u[m*stride];
        if (coeff==0.0) continue;
#pragma omp simd
        for (int q=0; q<quadrature_points; ++q) values[q]+=coeff*quadrature.phi[m-1][q];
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

double positivity_factor(const double* cell, std::size_t count, double gamma) {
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
    for (int f=0; f<fields; ++f) {
        if (!sample_field(cell+f*modes*count,count,mean[f],samples[f]))
            std::fill_n(samples[f],quadrature_points,mean[f]);
    }
    double theta=1.0;
    for (int point=0; point<quadrature_points; ++point) {
        double u[fields];
        for (int f=0; f<fields; ++f) u[f]=samples[f][point];
        theta=std::min(theta,positivity_point(mean,u,gamma));
    }
    return theta;
}
}

double oe_deviation(const double* field,std::size_t stride,double global_mean) {
    return maximum_deviation(field,stride,global_mean);
}

void apply_positivity(double* state, int n, double gamma, int threads) {
    const auto count=cell_count(n);
    auto theta=allocate_field(count);
    bool invalid=false, limited=false;
#pragma omp parallel for num_threads(threads) if(threads>1) schedule(static) reduction(||:invalid,limited)
    for (std::size_t i=0; i<count; ++i) {
        theta[i]=positivity_factor(state+i,count,gamma);
        invalid|=theta[i]<0.0;
        limited|=theta[i]<1.0;
    }
    if (invalid) throw std::domain_error("Pan DG positivity limiter requires finite data and a positive cell mean");
    if (!limited) return;
#pragma omp parallel for num_threads(threads) if(threads>1) schedule(static)
    for (std::size_t i=0; i<count; ++i) scale_modes(state+i,count,theta[i]);
}

void apply_oe(double* state, int n, double dx, double gamma, double dt, int threads) {
    const auto count=cell_count(n);
    bool invalid=false;
#pragma omp parallel for num_threads(threads) if(threads>1) schedule(static) reduction(||:invalid)
    for (std::size_t i=0; i<count; ++i) {
        double mean[fields];
        for (int f=0; f<fields; ++f) mean[f]=state[f*modes*count+i];
        invalid|=!admissible_mean(mean,gamma);
    }
    if (invalid) throw std::domain_error("Pan DG damping requires positive finite cell means");
    double means[fields], inverse_scale[fields];
    for (int f=0; f<fields; ++f) {
        const double* mean_modes=state+f*modes*count;
        // The global mean uses the same summation order for every thread count.
        double sum=0.0;
        for (std::size_t i=0; i<count; ++i) sum+=mean_modes[i]-mean_modes[0];
        means[f]=mean_modes[0]+sum/count;
    }
    for (int f=0; f<fields; ++f) {
        const double* mean_modes=state+f*modes*count;
        double maximum=0.0;
#pragma omp parallel for num_threads(threads) if(threads>1) schedule(static) reduction(max:maximum)
        for (std::size_t i=0; i<count; ++i)
            maximum=std::max(maximum,maximum_deviation(mean_modes+i,count,means[f]));
        inverse_scale[f]=inverse_deviation(maximum,oe_reference_scale(f,means,gamma));
    }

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
                    face_sigma(state+i,state+j,count,axis,inverse_scale,sigma);
                    const double right_wave=wraps ? first_wave : mean_wave(state+j,count,axis,gamma);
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
        for (std::size_t i=0; i<count; ++i)
            damp_rates(state+i,count,dt/dx,rates.get()+4*i);
    }
    rates.reset();
    apply_positivity(state,n,gamma,threads);
}

} // namespace octotiger::pan_dg
