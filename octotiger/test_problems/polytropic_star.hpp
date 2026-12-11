// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace octotiger::test_problems {

// Finite-volume mapping of a regular Lane-Emden sphere onto Cartesian cells.
class polytropic_star {
    struct knot { double theta, slope; };
    std::vector<knot> profile_;
    double radius2_, inv_dr_, h_, index_, rho_c_, energy_c_, theta_atm_;
    double gamma_inv_, energy_floor_, tracer_per_density_;

public:
    struct state { double density, energy, tracer; };

private:
    state atmosphere_;

    state sample(double r2) const {
        if (r2 >= radius2_) return atmosphere_;
        double const position = std::sqrt(r2) * inv_dr_;
        auto const i = std::min(static_cast<std::size_t>(position), profile_.size() - 2);
        double const s = position - i, t = 1.0 - s;
        auto const &a = profile_[i], &b = profile_[i + 1];
        double const theta = t*t * ((1 + 2*s)*a.theta + s*h_*a.slope)
            + s*s * ((3 - 2*s)*b.theta - t*h_*b.slope);
        if (theta <= theta_atm_) return atmosphere_;
        double const factor = std::pow(theta, index_);
        double const rho = rho_c_ * factor;
        double const energy = std::max(energy_floor_, energy_c_ * factor * theta);
        return {rho, energy, tracer_per_density_ > 0.0 ?
            tracer_per_density_ * rho : std::pow(energy, gamma_inv_)};
    }

public:
    polytropic_star(double index, double alpha, double radius, double dr, double rho_c,
            double rho_atm, double energy_floor, double gamma, double gravity) :
        radius2_(radius*radius), index_(index), rho_c_(rho_c),
        gamma_inv_(1.0/gamma), energy_floor_(energy_floor) {
        if (!(index > 0 && alpha > 0 && radius > 0 && dr > 0 && rho_c > rho_atm &&
              rho_atm > 0 && energy_floor >= 0 && gamma > 1 && gravity > 0))
            throw std::invalid_argument("Invalid parameters for cell-averaged polytropic STAR");
        auto const count = std::max<std::size_t>(8, static_cast<std::size_t>(std::ceil(radius/dr)));
        inv_dr_ = count/radius;
        h_ = radius/(count*alpha);
        // xi=r/alpha, theta(0)=1, theta'(0)=0. Use the regular central
        // series for the first interval, then advance the Lane-Emden ODE by RK4.
        profile_.reserve(count+1);
        profile_.push_back({1.0, 0.0});
        double const h2 = h_*h_;
        profile_.push_back({1 + h2*(-1.0/6 + index*h2/120),
            h_*(-1.0/3 + index*h2/30)});
        auto const curvature = [index](double x, double y, double v) {
            return -2*v/x - std::pow(std::max(0.0,y), index);
        };
        for (std::size_t i = 1; i < count; ++i) {
            auto const [y,v] = profile_.back();
            double const x = i*h_, d = 0.5*h_;
            double const k1 = curvature(x, y, v), v2 = v + d*k1;
            double const k2 = curvature(x + d, y + d*v, v2), v3 = v + d*k2;
            double const k3 = curvature(x + d, y + d*v2, v3), v4 = v + h_*k3;
            double const k4 = curvature(x + h_, y + h_*v3, v4);
            profile_.push_back({y + h_/6*(v + 2*(v2 + v3) + v4),
                v + h_/6*(k1 + 2*(k2 + k3) + k4)});
        }
        energy_c_ = 4*std::acos(-1.0)*gravity*alpha*alpha*rho_c*rho_c/((index+1)*(gamma-1));
        theta_atm_ = std::pow(rho_atm/rho_c, 1.0/index);
        double const e_atm = energy_c_*(rho_atm/rho_c)*theta_atm_;
        atmosphere_ = {rho_atm, std::max(e_atm,energy_floor),
            std::pow(std::max(e_atm,energy_floor), gamma_inv_)};
        tracer_per_density_ = std::abs(gamma - (1.0 + 1.0/index)) <=
            2*std::numeric_limits<double>::epsilon() && e_atm >= energy_floor ?
            std::pow(energy_c_,gamma_inv_)/rho_c : 0.0;
    }

    const state& atmosphere() const { return atmosphere_; }

    state cell_average(double x, double y, double z, double dx) const {
        if (dx == 0.0) return sample(x*x+y*y+z*z);
        double const half = 0.5*dx;
        std::array<double,3> c = {std::abs(x), std::abs(y), std::abs(z)};
        auto near2 = [half](double a) { double d = std::max(a-half,0.0); return d*d; };
        if (near2(c[0])+near2(c[1])+near2(c[2]) >= radius2_) return atmosphere_;
        // Canonical octant and coordinate order preserve all cubic symmetries.
        std::sort(c.begin(),c.end());
        // Integrate the excess over the uniform atmosphere. Clip each
        // Gauss-Legendre interval to the sphere, including subcell surface slivers.
        static constexpr double nodes[] = {-0.9324695142031521,-0.6612093864662645,
            -0.2386191860831969,0.2386191860831969,0.6612093864662645,0.9324695142031521};
        static constexpr double weights[] = {0.1713244923791704,0.3607615730481386,
            0.4679139345726910,0.4679139345726910,0.3607615730481386,0.1713244923791704};
        auto integrate = [&](double center,double limit,auto const& f) {
            double const lo = std::max(center-half,-limit), hi = std::min(center+half,limit);
            double const mid = 0.5*(hi+lo), width = 0.5*(hi-lo);
            for (int i=0; i<6; ++i) f(mid + width*nodes[i], width/dx*weights[i]);
        };
        state mean = atmosphere_;
        double const zmin2 = near2(c[2]);
        integrate(c[0],std::sqrt(radius2_ - near2(c[1]) - zmin2),[&](double a,double wa) {
            double const yz2 = radius2_ - a*a;
            integrate(c[1],std::sqrt(std::max(0.0,yz2-zmin2)),[&](double b,double wb) {
                double const xy2 = a*a+b*b, wxy = wa*wb;
                integrate(c[2],std::sqrt(std::max(0.0,radius2_-xy2)),[&](double d,double wd) {
                    state const s = sample(xy2 + d*d);
                    double const w = wxy*wd;
                    mean.density += w*(s.density-atmosphere_.density);
                    mean.energy += w*(s.energy-atmosphere_.energy);
                    mean.tracer += w*(s.tracer-atmosphere_.tracer);
                });
            });
        });
        return mean;
    }
};

} // namespace octotiger::test_problems
