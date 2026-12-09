// Test reference for a regular n=3 Lane-Emden sphere. Units: G = rho_c = 1.
#pragma once

#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

template <class Real = double, int radial_resolution = 1024> class Polytrope3 {
    struct Sample {
        Real theta, slope, curvature;
    };
    std::vector<Sample> samples_;
    static constexpr Real step = Real(1) / radial_resolution, four_pi = 12.56637061435917295385L;
    Real radius_, alpha_;

    static long double curvature(long double x, long double y, long double v) {
        return -2 * v / x - y * y * y;
    }
    static Real hermite(Real t, Real a, Real b, Real da, Real db) {
        const Real diff = b - a;
        return a + t * (step * da + t * ((3 - 2 * t) * diff + step * ((t - 2) * da + (t - 1) * db)));
    }
    Real theta(Real x) const {
        const auto i = static_cast<std::size_t>(x / step);
        const auto &a = samples_[i], &b = samples_[i + 1];
        return hermite(x / step - i, a.theta, b.theta, a.slope, b.slope);
    }
    Real slope(Real x) const {
        const auto i = static_cast<std::size_t>(x / step);
        const auto &a = samples_[i], &b = samples_[i + 1];
        return hermite(x / step - i, a.slope, b.slope, a.curvature, b.curvature);
    }

public:
    Real mass;
    explicit Polytrope3(Real radius) : radius_(radius) {
        // Tabulate once, independently of the 3D mesh. Start with the regular
        // central series, then integrate theta'' = -2 theta'/xi - theta^3.
        samples_.reserve(static_cast<std::size_t>(7 / step) + 1);
        samples_.push_back({1, 0, -1. / 3});
        constexpr long double h = step, h2 = h * h;
        long double x = h, y = 1 + h2 * (-1.L / 6 + h2 / 40), v = h * (-1.L / 3 + h2 / 10);
        for (;;) {
            const long double k1 = curvature(x, y, v);
            samples_.push_back({Real(y), Real(v), Real(k1)});
            if (y <= 0)
                break;
            if (x >= 7)
                throw std::runtime_error("Lane-Emden surface not found");
            const long double v2 = v + h * k1 / 2, k2 = curvature(x + h / 2, y + h * v / 2, v2);
            const long double v3 = v + h * k2 / 2, k3 = curvature(x + h / 2, y + h * v2 / 2, v3);
            const long double v4 = v + h * k3, k4 = curvature(x + h, y + h * v3, v4);
            y += (h / 6) * (v + 2 * v2 + 2 * v3 + v4);
            v += (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4);
            x += h;
        }
        Real xi1 = Real(x - h);
        for (int i = 0; i < 3; ++i)
            xi1 -= theta(xi1) / slope(xi1);
        const Real dimensionless_mass = -xi1 * xi1 * slope(xi1);
        if (std::abs(xi1 - 6.89684862) > 1.e-8 || std::abs(dimensionless_mass - 2.01823595) > 1.e-8)
            throw std::runtime_error("Lane-Emden surface or mass disagrees with the n=3 reference");
        alpha_ = radius_ / xi1;
        mass = four_pi * alpha_ * alpha_ * alpha_ * dimensionless_mass;
    }
    Real length_scale() const { return alpha_; }
    Real density(Real r2) const {
        if (r2 >= radius_ * radius_)
            return 0.;
        const Real y = theta(std::sqrt(r2) / alpha_);
        return y * y * y;
    }
    // Potential with zero at infinity, and g_r/r so that g = (g_r/r) x.
    std::array<Real, 2> field(Real r2) const {
        const Real r = std::sqrt(r2);
        if (r >= radius_)
            return {-mass / r, -mass / (r * r2)};
        const Real xi = r / alpha_;
        return {-mass / radius_ - four_pi * alpha_ * alpha_ * theta(xi),
                xi == 0 ? -four_pi / 3 : four_pi * slope(xi) / xi};
    }
};
