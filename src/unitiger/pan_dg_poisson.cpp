// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/pan_dg_poisson.hpp"
#include "octotiger/unitiger/pan_dg.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace octotiger::pan_dg {

periodic_poisson::periodic_poisson(int n,double dx)
    : n_(n),cells_(cell_count(n)),inv_dx_(1/dx) {
    if (!(dx>0) || !std::isfinite(dx) || !std::isfinite(inv_dx_*inv_dx_))
        throw std::invalid_argument("invalid Pan DG Poisson mesh spacing");
    workspace_=allocate_field(4*modes*cells_);
    for (int m=0; m<modes; ++m) inverse_diagonal_[m]=ldg_inverse_diagonal(m,inv_dx_);
}

namespace {
// Split each row at its periodic faces. All mode streams then have unit
// stride in the innermost loop, including neighbor loads at a boundary.
template<class F>
void slabs(int n,std::size_t cells,int axis,F visit) {
    const std::size_t stride=axis==0 ? std::size_t(n)*n : (axis==1 ? n : 1);
    const auto span=n*stride;
    for (std::size_t base=0; base<cells; base+=span) {
        visit(base,stride,base+span-stride,n==1 ? base : base+stride);
        if (n>2) visit(base+stride,span-2*stride,base,base+2*stride);
        if (n>1) visit(base+span-stride,stride,base+span-2*stride,base);
    }
}
}

void periodic_poisson::gradient(const double* phi,double* output,int axis) const {
    for (int m=0; m<modes; ++m) {
        const auto column=ldg_modes(m,axis);
        const double factor=(2*column.order+1)*inv_dx_, parity=column.order&1 ? -1 : 1;
        slabs(n_,cells_,axis,[&](std::size_t begin,std::size_t count,std::size_t lower,std::size_t) {
            for (std::size_t i=0; i<count; ++i)
                output[m*cells_+begin+i]=factor*(ldg_interior(phi,column,cells_,begin+i)
                    +parity*ldg_jump(phi,column,cells_,lower+i,begin+i));
        });
    }
}

void periodic_poisson::apply(const double* phi,double* output) {
    auto grad=workspace_.get()+3*modes*cells_;
    for (int axis=0; axis<3; ++axis) {
        gradient(phi,grad,axis);
        for (int m=0; m<modes; ++m) {
            const auto column=ldg_modes(m,axis);
            const double factor=-(2*column.order+1)*inv_dx_, parity=column.order&1 ? -1 : 1;
            slabs(n_,cells_,axis,[&](std::size_t begin,std::size_t count,std::size_t lower,std::size_t upper) {
                for (std::size_t i=0; i<count; ++i) {
                    const auto c=begin+i, id=m*cells_+c;
                    const double action=factor*(ldg_interior(grad,column,cells_,c)
                        +ldg_jump(grad,column,cells_,c,upper+i)+ldg_jump(phi,column,cells_,c,upper+i)
                        -parity*ldg_jump(phi,column,cells_,lower+i,c));
                    output[id]=(axis ? output[id] : 0.0)+action;
                }
            });
        }
    }
}

void periodic_poisson::solve(const double* rhs,double* phi,double* grad) {
    const auto count=modes*cells_;
    auto residual=workspace_.get(), direction=residual+count, action=direction+count;
    // Subtract relative to a local reference so a constant source maps to
    // exactly zero even when the density is not exactly representable.
    const double reference=rhs[0];
    long double sum_offset=0;
    for (std::size_t i=0; i<cells_; ++i) sum_offset+=rhs[i]-reference;
    const double mean_offset=double(sum_offset/cells_);
    double norm=0;
    for (int m=0; m<modes; ++m) {
        double contribution=0;
        for (std::size_t c=0; c<cells_; ++c) {
            const auto i=m*cells_+c;
            const double r=m ? -rhs[i] : mean_offset-(rhs[i]-reference);
            residual[i]=r;
            direction[i]=r*inverse_diagonal_[m];
            contribution+=r*direction[i];
            phi[i]=0;
        }
        norm+=contribution/inv_mass(m);
    }
    if (!std::isfinite(norm)) throw std::domain_error("nonfinite Pan DG Poisson source");
    const double target=norm*1e-26;
    const int limit=128*n_+256;
    for (int iter=0; norm>target; ++iter) {
        if (iter==limit) throw std::runtime_error("Pan DG periodic Poisson solve did not converge");
        apply(direction,action);
        double inner=0;
        for (int m=0; m<modes; ++m) {
            double partial=0;
            for (std::size_t c=0; c<cells_; ++c) {
                const auto i=m*cells_+c;
                partial+=direction[i]*action[i];
            }
            inner+=partial/inv_mass(m);
        }
        if (!(inner>0) || !std::isfinite(inner))
            throw std::runtime_error("invalid Pan DG Poisson search direction");
        const double alpha=norm/inner;
        double next_norm=0;
        for (int m=0; m<modes; ++m) {
            double partial=0;
            for (std::size_t c=0; c<cells_; ++c) {
                const auto i=m*cells_+c;
                phi[i]+=alpha*direction[i];
                residual[i]-=alpha*action[i];
                if (m) partial+=residual[i]*residual[i];
            }
            // Roundoff in sums of the flux divergence can leak into the
            // constant null space. CG can reduce only the mean-free residual.
            if (m==0) {
                long double sum=0;
                for (std::size_t c=0; c<cells_; ++c) sum+=residual[c];
                const double offset=double(sum/cells_);
                for (std::size_t c=0; c<cells_; ++c) {
                    residual[c]-=offset;
                    partial+=residual[c]*residual[c];
                }
            }
            next_norm+=partial*(inverse_diagonal_[m]/inv_mass(m));
        }
        if (!std::isfinite(next_norm)) throw std::runtime_error("nonfinite Pan DG Poisson residual");
        if (next_norm<=target) break;
        const double beta=next_norm/norm;
        for (int m=0; m<modes; ++m)
            for (std::size_t c=0; c<cells_; ++c) {
                const auto i=m*cells_+c;
                direction[i]=residual[i]*inverse_diagonal_[m]+beta*direction[i];
            }
        norm=next_norm;
    }
    long double sum_phi=0;
    for (std::size_t c=0; c<cells_; ++c) sum_phi+=phi[c];
    const double mean_phi=double(sum_phi/cells_);
    for (std::size_t c=0; c<cells_; ++c) phi[c]-=mean_phi;
    if (grad) for (int axis=0; axis<3; ++axis) gradient(phi,grad+axis*count,axis);
}

} // namespace octotiger::pan_dg
