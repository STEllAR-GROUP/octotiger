// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace gravity_reference {

// Dimensionless n=3/2 Lane-Emden solution for an isolated star.
// Integrating u=xi*theta removes the coordinate singularity at the origin.
// The enclosed mass in units of 4*pi*rho_c*alpha^3 is u-xi*u'.
class lane_emden_three_halves {
    struct state {
        double u, du;
    };
    double step_;
    std::vector<state> nodes_;
    double surface_, total_;

    static double curvature(double x, double u) {
        if (x==0) return 0;
        const double theta=std::max(0.0,u/x);
        return -x*theta*std::sqrt(theta);
    }

    static state advance(double x, state s, double h) {
        const double a=curvature(x,s.u);
        const double v2=s.du+h*a/2;
        const double b=curvature(x+h/2,s.u+h*s.du/2);
        const double v3=s.du+h*b/2;
        const double c=curvature(x+h/2,s.u+h*v2/2);
        const double v4=s.du+h*c;
        const double d=curvature(x+h,s.u+h*v3);
        return {s.u+h*(s.du+2*v2+2*v3+v4)/6,s.du+h*(a+2*b+2*c+d)/6};
    }

public:
    explicit lane_emden_three_halves(unsigned steps_per_xi=4096) {
        if (!steps_per_xi) throw std::invalid_argument("zero radial resolution");
        step_=1.0/steps_per_xi;
        nodes_.push_back({0,1});
        for (std::size_t i=0;;++i) {
            const double x=i*step_;
            const state s=nodes_.back(), next=advance(x,s,step_);
            if (next.u<=0) {
                double lo=0, hi=step_;
                for (int j=0;j<48;++j) {
                    const double mid=(lo+hi)/2;
                    if (advance(x,s,mid).u>0) lo=mid;
                    else hi=mid;
                }
                const double h=(lo+hi)/2;
                surface_=x+h;
                total_=-surface_*advance(x,s,h).du;
                break;
            }
            nodes_.push_back(next);
        }
    }

    double surface() const { return surface_; }
    double total_mass() const { return total_; }

    // Return theta and dimensionless enclosed mass. The exterior is vacuum.
    std::array<double,2> at(double xi) const {
        if (xi>=surface_) return {0,total_};
        if (xi<=0) return {1,0};
        const auto i=static_cast<std::size_t>(xi/step_);
        const auto s=advance(i*step_,nodes_[i],xi-i*step_);
        return {s.u/xi,s.u-xi*s.du};
    }
};
} // namespace gravity_reference
