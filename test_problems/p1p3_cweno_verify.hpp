#pragma once

#include <cstring>

// Manufacture smooth primitive data, then integrate conserved variables without
// using any reconstruction formulas. Each integrand is a polynomial of degree
// at most eleven in either direction, including the linear moment test function.
inline V manufactured_state(double x,double y) {
    const double xx=x*x, yy=y*y, xy=x*y;
    const double rho=1.2+0.11*x-0.08*y+0.09*xy+0.4*xx*xx-0.15*yy*yy;
    const double vx=0.35+0.17*x+0.13*y+0.07*xy-0.09*yy+0.12*x*xx;
    const double vy=-0.22+0.14*x-0.15*y+0.08*xx+0.10*x*yy;
    const double p=1.1+0.20*x-0.10*y+0.08*xy-0.19*x*xx+0.20*yy*yy;
    return cweno_cases::conserved(rho,vx,vy,p);
}

inline V manufactured_error(double h,double& moment_error) {
    constexpr double q[]={-0.9324695142031521,-0.6612093864662645,-0.2386191860831969,
                           0.2386191860831969, 0.6612093864662645, 0.9324695142031521};
    constexpr double w[]={0.1713244923791704,0.3607615730481386,0.4679139345726910,
                          0.4679139345726910,0.3607615730481386,0.1713244923791704};
    auto get=[&](int i,int j) {
        if (std::abs(i)>1 || std::abs(j)>1) throw std::runtime_error("reconstruction exceeded one ring");
        Cell c{V{},V{},V{}};
        for (int y=0;y<6;++y) for (int x=0;x<6;++x) {
            const V state=manufactured_state(h*(i+0.5*q[x]),h*(j+0.5*q[y]));
            for (int k=0;k<4;++k) {
                const double value=0.25*w[x]*w[y]*state[k];
                c.a[k]+=value;
                c.bx[k]+=3.0*q[x]*value;
                c.by[k]+=3.0*q[y]*value;
            }
        }
        return c;
    };
    double weight;
    const Poly poly=reconstruct(get,0,0,h,false,weight);
    const Cell target=get(0,0);
    for (int k=0;k<4;++k) {
        for (double diff : {poly.c[0][k]-target.a[k],poly.c[1][k]-target.bx[k],poly.c[2][k]-target.by[k]}) {
            if (!std::isfinite(diff)) throw std::runtime_error("nonfinite central conserved moment");
            moment_error=std::max(moment_error,std::abs(diff));
        }
    }
    V worst{};
    for (double y : {-1.0,-0.53,0.0,0.39,1.0}) for (double x : {-1.0,-0.41,0.0,0.62,1.0}) {
        const V actual=eval(poly,x,y), exact=manufactured_state(0.5*h*x,0.5*h*y);
        for (int k=0;k<4;++k) {
            const double err=std::abs(actual[k]-exact[k]);
            if (!std::isfinite(err)) throw std::runtime_error("nonfinite manufactured reconstruction");
            worst[k]=std::max(worst[k],err);
        }
    }
    return worst;
}

inline void verify_scheme() {
    // Construct moments by integration of an ordinary monomial expansion,
    // independently of the Legendre reconstruction and its neighbor formulas.
    const auto field = [](double x, double y, bool cubic) {
        double f = 0.02 * x - 0.014 * y;
        if (cubic) f += 0.025 * x * x - 0.04 * x * y + 0.013 * y * y
            - 0.003 * x * x * x + 0.002 * x * x * y
            + 0.007 * x * y * y - 0.004 * y * y * y;
        return cweno_cases::conserved(2.0+f,0.37,-0.21,1.2);
    };
    const auto reproduction_error = [&](bool cubic) {
        const double t = std::sqrt(3.0 / 5.0);
        const double q[] = {-t, 0.0, t};
        const double w[] = {5.0 / 18.0, 4.0 / 9.0, 5.0 / 18.0};
        auto get = [&](int i, int j) {
            Cell c{V{}, V{}, V{}};
            for (int iy = 0; iy < 3; ++iy) {
                for (int ix = 0; ix < 3; ++ix) {
                    const V v = field(2 * i + q[ix], 2 * j + q[iy], cubic);
                    for (int k = 0; k < 4; ++k) {
                        const double u = w[ix] * w[iy] * v[k];
                        c.a[k] += u;
                        c.bx[k] += 3.0 * q[ix] * u;
                        c.by[k] += 3.0 * q[iy] * u;
                    }
                }
            }
            return c;
        };
        double central;
        const Poly p = reconstruct(get, 0, 0, 0.125, !cubic, central);
        double worst = 0.0;
        for (int j = 0; j <= 5; ++j) {
            for (int i = 0; i <= 5; ++i) {
                const double x = 0.4 * i - 1.0;
                const double y = 0.4 * j - 1.0;
                const V observed = eval(p, x, y);
                const V exact = field(x, y, cubic);
                for (int k = 0; k < 4; ++k) {
                    const double err = std::abs(observed[k] - exact[k]);
                    if (!std::isfinite(err)) throw std::runtime_error("nonfinite reproduction");
                    worst = std::max(worst, err);
                }
            }
        }
        return worst;
    };
    const double cubic_error = reproduction_error(true);
    const double affine_error = reproduction_error(false);

    // Equal pressure across opposite velocities. A finite primitive jump
    // across this interface and a derivative about its left end differ.
    const V left=cweno_cases::conserved(1.3,0.7,-0.21,0.9);
    const V right=cweno_cases::conserved(1.3,-0.7,0.21,0.9);
    V jump;
    for (int k=0;k<4;++k) jump[k]=right[k]-left[k];
    const double finite_dp=prim_of(right)[3]-prim_of(left)[3];
    const double tangent_dp=prim_differential(left,jump)[3];
    const double expected_dp=2*(gamma_gas-1)*1.3*(0.7*0.7+0.21*0.21);
    const V perturbation{0.17,-0.29,0.34,-0.43};
    const V back=cons_differential(left,prim_differential(left,perturbation));
    double differential_error=0.0;
    for (int k=0;k<4;++k) {
        if (!std::isfinite(back[k])) throw std::runtime_error("nonfinite differential");
        differential_error=std::max(differential_error,std::abs(back[k]-perturbation[k]));
    }
    double moment_error=0;
    const V coarse=manufactured_error(0.125,moment_error);
    const V medium=manufactured_error(0.0625,moment_error);
    const V fine=manufactured_error(0.03125,moment_error);
    double min_order_coarse=INFINITY, min_order_fine=INFINITY;
    for (int k=0;k<4;++k) {
        if (!(coarse[k]>0 && medium[k]>0 && fine[k]>0)) throw std::runtime_error("missing test truncation error");
        min_order_coarse=std::min(min_order_coarse,std::log2(coarse[k]/medium[k]));
        min_order_fine=std::min(min_order_fine,std::log2(medium[k]/fine[k]));
    }

    constexpr int n = 14, mid = n / 2;
    constexpr double h = 1.0 / n;
    std::vector<Cell> input(n * n), base, deriv;
    const Cell uniform{V{1.1, 0.13, -0.21, 3.05}, V{}, V{}};
    std::fill(input.begin(), input.end(), uniform);
    auto run_rhs = [&] {
        Stats stats{};
        rhs(input, n, n, h, true, true, true, true, base, deriv, stats);
    };
    run_rhs();
    double constant_error = 0.0;
    for (const Cell& r : deriv) {
        for (const V* row : {&r.a, &r.bx, &r.by}) {
            for (double v : *row) {
                if (!std::isfinite(v)) throw std::runtime_error("nonfinite constant residual");
                constant_error = std::max(constant_error, std::abs(v));
            }
        }
    }
    const double tau = 2.0 * std::acos(-1.0);
    const V amplitude{0.08, 0.035, -0.023, 0.06};
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            auto& c = input[i + n * j];
            const double phase = tau * h * (i + 2 * j);
            for (int k = 0; k < 4; ++k) {
                c.a[k] = uniform.a[k] + amplitude[k] * std::sin(phase);
                c.bx[k] = 0.5 * h * tau * amplitude[k] * std::cos(phase);
                c.by[k] = 2.0 * c.bx[k];
            }
        }
    }
    run_rhs();
    const Cell center_base = base[mid + n * mid], center_deriv = deriv[mid + n * mid];
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            if (std::max(std::abs(i - mid), std::abs(j - mid)) <= 2) continue;
            auto& c = input[i + n * j];
            for (int k = 0; k < 4; ++k) {
                c.a[k] += 0.01 * (k + 1);
                c.bx[k] -= 0.007 * (k + 1);
                c.by[k] += 0.005 * (k + 1);
            }
        }
    }
    run_rhs();
    const auto identical = [](const Cell& l, const Cell& r) {
        const auto same = [](const V& a, const V& b) {
            return std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
        };
        return same(l.a, r.a) && same(l.bx, r.bx) && same(l.by, r.by);
    };
    const bool outside_same = identical(center_base, base[mid + n * mid])
        && identical(center_deriv, deriv[mid + n * mid]);
    input[mid + 2 + mid * n].a[0] += 0.07;
    run_rhs();
    double radius_two_change = 0.0;
    const auto& after = deriv[mid + n * mid];
    for (int k = 0; k < 4; ++k) {
        radius_two_change = std::max({radius_two_change, std::abs(center_deriv.a[k] - after.a[k]),
            std::abs(center_deriv.bx[k] - after.bx[k]), std::abs(center_deriv.by[k] - after.by[k])});
    }
    std::cout << "cubic_error=" << cubic_error << " affine_error=" << affine_error
              << " finite_dp=" << finite_dp << " tangent_dp=" << tangent_dp
              << " differential_error=" << differential_error << " moment_error=" << moment_error
              << " min_order_coarse=" << min_order_coarse << " min_order_fine=" << min_order_fine
              << " constant_rhs=" << constant_error << " outside_two_identical=" << outside_same
              << " radius_two_rhs_change=" << radius_two_change << '\n';
    if (cubic_error > 1e-13 || affine_error > 1e-13 || constant_error > 1e-11
        || !(std::abs(finite_dp)<1e-14 && std::abs(tangent_dp-expected_dp)<1e-14)
        || differential_error>1e-14 || moment_error>1e-14
        || !(min_order_coarse>3.65 && min_order_fine>3.65)
        || !outside_same || !(radius_two_change > 1e-10))
        throw std::runtime_error("P1P3-CWENO verification failed");
}
