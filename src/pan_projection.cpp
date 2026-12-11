// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/gravity/pan_projection.hpp"
#include "octotiger/test_problems/polytropic_star.hpp"
#include "octotiger/unitiger/pan_dg_oe.hpp"
#include "octotiger/unitiger/pan_nodes.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace octotiger::pan_dg {
namespace {
using basis_row = std::array<double,modes>;
using euler = std::array<double,fields>;
constexpr double rel_floor = 1.e-12;
constexpr double retreat = 1.0 - 128*std::numeric_limits<double>::epsilon();
constexpr int volume = nq*nq*nq;
constexpr int points = quadrature_points + 2*6*4*nq*nq + volume + 1 + 8;

const auto& rows() {
    static const auto table = [] {
        std::array<basis_row,points> result;
        int q=0;
        auto append = [&](const std::array<double,3>& x) {
            for (int m=0; m<modes; ++m) result[q][m]=basis(m,x[0],x[1],x[2]);
            ++q;
        };
        for (int i=0; i<quadrature_points; ++i) {
            std::array<double,3> x;
            quadrature_position(i,x.data());
            append(x);
        }
        // On coarse-fine interfaces each child integrates its own quarter.
        auto add_mortars=[&](node_rule rule) {
          for (int face=0; face<6; ++face)
            for (int quarter=0; quarter<4; ++quarter)
                for (int i=0; i<nq; ++i)
                    for (int j=0; j<nq; ++j) {
                        int axis=face/2;
                        std::array<double,3> x;
                        x[axis]=face%2 ? 1.0 : -1.0;
                        x[(axis+1)%3]=0.5*(node(i,rule)+(quarter&1 ? 1 : -1));
                        x[(axis+2)%3]=0.5*(node(j,rule)+(quarter&2 ? 1 : -1));
                        append(x);
                    }
        };
        add_mortars(node_rule::legendre);
        // Also retain the tensor Lobatto points and center checked on dg4.
        constexpr double lobatto[]={-1.0,-0.44721359549995793928,0.44721359549995793928,1.0};
        for (double x:lobatto) for (double y:lobatto) for (double z:lobatto) append({x,y,z});
        append({0,0,0});
        // A child average is a linear functional just like evaluation at a
        // node. Check all eight before conservative octree prolongation.
        for (int child=0; child<8; ++child) {
            for (int m=0; m<modes; ++m) {
                double average=1;
                for (int d=0; d<3; ++d) {
                    const int sign=(child & (1<<d)) ? 1 : -1;
                    const double half_mean[]={1.0,0.5*sign,0.0,-0.125*sign};
                    average*=half_mean[degree(m,d)];
                }
                result[q][m]=average;
            }
            ++q;
        }
        add_mortars(node_rule::lobatto);
        return result;
    }();
    return table;
}

struct point_set {
    const basis_row* first;
    int size;
    const basis_row* begin() const { return first; }
    const basis_row* end() const { return first+size; }
};
point_set check_points(node_rule rule) {
    return {rows().data(),rule==node_rule::legendre ? points-6*4*nq*nq : points};
}

double eval(const double* u, std::size_t stride, const basis_row& row) {
    double v=u[0];
    for (int m=1; m<modes; ++m) v+=u[m*stride]*row[m];
    return v;
}

double variation(const double* u, std::size_t stride) {
    double sum=0;
    for (int m=1; m<modes; ++m) sum+=std::abs(u[m*stride]);
    if (!std::isfinite(sum) || !std::isfinite(u[0]))
        throw std::domain_error("Pan projection has nonfinite modal coefficients");
    return sum;
}

double scalar_factor(double mean, double value) {
    if (!std::isfinite(value)) throw std::domain_error("Nonfinite Pan projection sample");
    return value>rel_floor*mean ? 1.0 : retreat*((mean-rel_floor*mean)/(mean-value));
}

void scale(double* u, std::size_t stride, double t) {
    for (int m=1; m<modes; ++m) u[m*stride]*=t;
}

using columns = std::array<double*,fields>;

columns hydro_fields(double* u, double* gas, std::size_t stride) {
    return {u,u+modes*stride,u+2*modes*stride,u+3*modes*stride,gas};
}

euler value(const columns& u, std::size_t stride, const basis_row& row) {
    euler v;
    for (int f=0; f<fields; ++f) v[f]=eval(u[f],stride,row);
    return v;
}

// Since every basis function lies in [-1,1], a cheap whole-cell certificate
// avoids nodal synthesis for atmosphere cells and most of the smooth interior.
bool bounds_positive(const columns& u, std::size_t stride, double gamma, bool fixed_density) {
    euler mean,deviation;
    for (int f=0; f<fields; ++f) {
        mean[f]=*u[f];
        deviation[f]=variation(u[f],stride);
    }
    if (!admissible_mean(mean.data(),gamma))
        throw std::domain_error("Inadmissible Pan cell-mean density or gas pressure");
    const double rho_min=mean[0]-deviation[0];
    if (!(rho_min>rel_floor*mean[0])) return false;
    double max_momentum2=0;
    for (int d=1; d<4; ++d) {
        double bound=std::abs(mean[d])+deviation[d];
        max_momentum2+=bound*bound;
    }
    const double p_min=(gamma-1)*(mean[4]-deviation[4]-0.5*max_momentum2/rho_min);
    const double anchor_max=fixed_density ? (mean[0]+deviation[0])/mean[0] : 1.0;
    return p_min>rel_floor*anchor_max*pressure(mean.data(),1.0/mean[0],gamma);
}
} // namespace

double limit_positive_cell(double* state,std::size_t stride,double gamma,double* reference,node_rule nodes) {
    auto u=hydro_fields(state,state+4*modes*stride,stride);
    const bool hydro_good=bounds_positive(u,stride,gamma,false);
    if (reference && !(*reference>0))
        throw std::domain_error("Inadmissible Pan reference pressure mean");
    const bool ref_good=!reference || *reference-variation(reference,stride)>rel_floor * (*reference);
    if (hydro_good && ref_good) return 1.0;
    euler mean;
    for (int f=0; f<fields; ++f) mean[f]=*u[f];
    double total=1.0;
    for (;;) {
        double theta=1.0;
        for (const auto& row:check_points(nodes)) {
            if (!hydro_good) {
                const auto v=value(u,stride,row);
                const double t=positivity_point(mean.data(),v.data(),gamma);
                if (t<0) throw std::domain_error("Nonfinite Pan hydro sample");
                theta=std::min(theta,t);
            }
            if (!ref_good)
                theta=std::min(theta,scalar_factor(*reference,eval(reference,stride,row)));
        }
        if (theta==1.0) return total;
        // Recheck the actual synthesized modes against roundoff after scaling.
        // A second failure gets a larger safety margin, as on dg4.
        if (total<1.0) theta=std::min(0.5,theta);
        scale_modes(state,stride,theta);
        if (reference) scale(reference,stride,theta);
        total*=theta;
    }
}

void project_star_cell(const test_problems::polytropic_star& model,
        const std::array<double,3>& center,double dx,double mean_rho,double mean_egas,
        double* state,std::size_t stride,double gamma,double* reference,node_rule nodes,
        double* tracer,double mean_tracer) {
    for (int i=0; i<fields*modes; ++i) state[i*stride]=0;
    auto* gas=state+4*modes*stride;
    *state=mean_rho;
    *gas=mean_egas;
    if (tracer) {
        *tracer=mean_tracer;
        for (int m=1;m<modes;++m) tracer[m*stride]=0;
    }
    const auto& atmosphere=model.atmosphere();
    if (mean_rho!=atmosphere.density || mean_egas!=atmosphere.energy) {
        for (int q=0; q<volume; ++q) {
            int i=q/(nq*nq),j=q/nq%nq,k=q%nq;
            const auto sample=model.cell_average(center[0]+0.5*dx*node(i),
                center[1]+0.5*dx*node(j),center[2]+0.5*dx*node(k),0.0);
            const double w=0.125*weight(i)*weight(j)*weight(k);
            const auto& b=rows()[q];
            for (int m=1; m<modes; ++m) {
                const double projection=w*inv_mass(m)*b[m];
                state[m*stride]+=projection*(sample.density-mean_rho);
                gas[m*stride]+=projection*(sample.energy-mean_egas);
                if (tracer) tracer[m*stride]+=projection*(sample.tracer-mean_tracer);
            }
        }
        // All three bounds are linear in (rho,E). A common contraction
        // retains both means and the density/energy correlation.
        std::array<double,3> near,far;
        for (int d=0;d<3;++d) {
            near[d]=std::max(std::abs(center[d])-dx/2,0.);
            far[d]=std::abs(center[d])+dx/2;
        }
        const auto inner=model.cell_average(near[0],near[1],near[2],0);
        const auto outer=model.cell_average(far[0],far[1],far[2],0);
        // The polytropic E/rho decreases radially. Where the model sets
        // a constant energy floor, E/rho increases towards the atmosphere.
        const double maximum=std::max({inner.energy/inner.density,outer.energy/outer.density,
            mean_egas/mean_rho});
        const double rho_floor=std::min(mean_rho,atmosphere.density);
        const double energy_floor=std::min(mean_egas,atmosphere.energy);
        const double slack=std::max(0.,std::fma(maximum,mean_rho,-mean_egas));
        double rho_bound=mean_rho-rho_floor,energy_bound=mean_egas-energy_floor,envelope_bound=slack;
        for (int m=1;m<modes;++m) {
            const double r=state[m*stride],e=gas[m*stride];
            rho_bound-=std::abs(r);
            energy_bound-=std::abs(e);
            envelope_bound-=std::abs(std::fma(-maximum,r,e));
        }
        if (rho_bound<0 || energy_bound<0 || envelope_bound<0) {
            double theta=1;
            for (const auto& row:check_points(nodes)) {
                const double rho=eval(state,stride,row),energy=eval(gas,stride,row);
                if (rho<rho_floor) theta=std::min(theta,(mean_rho-rho_floor)/(mean_rho-rho));
                if (energy<energy_floor) theta=std::min(theta,(mean_egas-energy_floor)/(mean_egas-energy));
                const double excess=std::fma(-maximum,rho,energy);
                if (excess>0) theta=std::min(theta,slack/(slack+excess));
            }
            if (theta<1) {
                scale(state,stride,retreat*theta);
                scale(gas,stride,retreat*theta);
                if (tracer) scale(tracer,stride,retreat*theta);
            }
        }
    }
    if (reference)
        for (int m=0; m<modes; ++m) reference[m*stride]=(gamma-1)*gas[m*stride];
    const double theta=limit_positive_cell(state,stride,gamma,reference,nodes);
    if (tracer) {
        if (theta<1) scale(tracer,stride,theta);
        limit_density_cell(tracer,stride,nodes);
    }
}

double limit_density_cell(double* rho,std::size_t stride,node_rule nodes) {
    if (!(*rho>0)) throw std::domain_error("Inadmissible Pan cell-mean density");
    if (*rho-variation(rho,stride)>rel_floor * (*rho)) return 1;
    double total=1;
    for (;;) {
        double theta=1;
        for (const auto& row:check_points(nodes)) theta=std::min(theta,scalar_factor(*rho,eval(rho,stride,row)));
        if (theta==1) return total;
        if (total<1) theta=std::min(0.5,theta);
        scale(rho,stride,theta);
        total*=theta;
    }
}

bool limit_thermal_cell(double* conserved,double* gas,std::size_t stride,double gamma,node_rule nodes) {
    auto u=hydro_fields(conserved,gas,stride);
    if (bounds_positive(u,stride,gamma,true)) return false;
    euler specific;
    for (int f=1; f<fields; ++f) specific[f]=*u[f] / *u[0];
    bool changed=false;
    bool at_anchor=false;
    for (;;) {
        double theta=1;
        for (const auto& row:check_points(nodes)) {
            const auto v=value(u,stride,row);
            if (!(v[0]>0))
                throw std::domain_error("Pan thermal limiting requires positive density traces");
            euler anchor;
            anchor[0]=v[0];
            for (int f=1; f<fields; ++f) anchor[f]=specific[f]*v[0];
            double t=positivity_point(anchor.data(),v.data(),gamma);
            if (t<0) throw std::domain_error("Inadmissible Pan thermal anchor or sample");
            theta=std::min(theta,t);
        }
        if (theta==1) return changed;
        if (at_anchor)
            throw std::domain_error("Roundoff in the Pan constant-specific-energy profile");
        if (changed) theta=0; // Exact constant-specific-energy profile on a roundoff retry.
        for (int f=1; f<fields; ++f) {
            for (int m=1; m<modes; ++m) {
                auto& v=u[f][m*stride];
                const double anchor=specific[f]*u[0][m*stride];
                const double next=(1-theta)*anchor+theta*v;
                if (f==4 && gas!=conserved+4*modes*stride)
                    conserved[(4*modes+m)*stride]+=next-v;
                v=next;
            }
        }
        at_anchor=theta==0;
        changed=true;
    }
}
} // namespace octotiger::pan_dg
