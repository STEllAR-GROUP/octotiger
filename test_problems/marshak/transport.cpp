// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include <hpx/hpx_init.hpp>

#include "octotiger/grid.hpp"
#include "octotiger/options.hpp"
#include "octotiger/physcon.hpp"
#include "octotiger/radiation/rad_grid.hpp"
#include "octotiger/unitiger/radiation/radiation_physics_impl.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <vector>

namespace {
using radiation = radiation_physics<NDIM>;

bool near(double a, double b) {
    return std::abs(a - b) < 1.e-13;
}

// Inputs and references use unit energy and light speed. Test dimensional
// scaling on a moving face as well as the orientation of the pressure tensor.
bool check_flux(double fn, double ft, double pnn, double pnt, double lower, double upper) {
    constexpr double energy = 2.;
    constexpr double velocity = 0.125;
    for (double c : {0.5, 1., 2.}) {
        radiation::set_clight(c);
        for (int d = 0; d < NDIM; ++d) {
            const int n = radiation::fx_i + d;
            const int t = radiation::fx_i + (d + 1) % NDIM;
            std::vector<safe_real> state(NRF, 0.), flux(NRF);
            state[radiation::er_i] = energy;
            state[n] = c * energy * fn;
            state[t] = c * energy * ft;
            std::array<safe_real, NDIM> x{}, grid_velocity{};
            grid_velocity[d] = velocity;
            safe_real am, ap;
            radiation::physical_flux<INX>(state, flux, d, am, ap, x, grid_velocity);
            if (!near(flux[radiation::er_i], state[n] - velocity * energy) ||
                !near(flux[n], c * c * energy * pnn - velocity * state[n]) ||
                !near(flux[t], c * c * energy * pnt - velocity * state[t]) ||
                !near(am, c * lower - velocity) || !near(ap, c * upper - velocity)) {
                std::cerr << "Incorrect M1 flux or wave speeds for reduced flux ("
                          << fn << ", " << ft << "), c=" << c << ", dim=" << d
                          << ", speeds=(" << am << ", " << ap << ")\n";
                return false;
            }
        }
    }
    return true;
}

bool check_reconstruction() {
    physcon().c = 1.;
    opts().clight_retard = 2.;
    radiation::set_clight(0.5);
    hydro_computer<NDIM, INX, radiation> solver;
    hydro::state_type u(NRF, std::vector<safe_real>(RAD_N3, 0.));
    hydro::x_type x(NDIM, std::vector<safe_real>(H_N3));
    rad_grid block(1.);
    const int mid = H_BW + INX / 2;
    // Each plane has |F|/(cE) = 0.99. Scalar PPM alone reconstructs
    // (Fx,Fy) = (0.99,-0.66) at the center cell's left face.
    for (int i = 0; i < H_NX; ++i) {
        for (int j = 0; j < H_NX; ++j) {
            for (int k = 0; k < H_NX; ++k) {
                const auto q = hindex(i, j, k);
                x[0][q] = i;
                x[1][q] = j;
                x[2][q] = k;
                u[radiation::er_i][q] = 2.;
                u[radiation::fx_i][q] = i == mid ? 0.99 : 0.;
                u[radiation::fy_i][q] = i < mid ? -0.99 : (i > mid ? 0.99 : 0.);
                for (int f = 0; f < NRF; ++f) {
                    block.set_field(u[f][q], f, i, j, k);
                }
            }
        }
    }

    const auto& faces = solver.reconstruct(u, x, 0.);
    const auto d = solver.face_pts()[0][0];
    const auto q = hindex(mid, mid, mid);
    const double fx = faces[radiation::fx_i][d][q];
    const double fy = faces[radiation::fy_i][d][q];
    const double mag = std::hypot(fx, fy);
    if (faces[radiation::er_i][d][q] != 2. || mag > 1. || !near(mag, 1.) ||
        !near(2. * fx + 3. * fy, 0.) || fx <= 0.) {
        std::cerr << "Invalid reconstructed radiation flux (" << fx << ", " << fy << ")\n";
        return false;
    }

    block.set_X(x);
    block.store();
    block.compute_flux(0.);
    block.advance(0.01, 1.);
    for (int f = radiation::er_i; f <= radiation::fz_i; ++f) {
        if (!std::isfinite(block.get_field(f, mid, mid, mid))) {
            std::cerr << "Non-finite radiation field " << f << " after transport\n";
            return false;
        }
    }
    return true;
}

bool check_amr() {
    // Upper x child, lower y and z. The four coarse x planes have
    // (E,Fx) = (1,0.9), (2,1.95), (4,1.95), (4,1.95) at unit speed.
    physcon().c = 1.;
    opts().clight_retard = 1.;
    rad_grid fine(1.), coarse(2.);
    hydro::x_type x(NDIM, std::vector<safe_real>(H_N3));
    constexpr int edge = RAD_BW + INX;
    for (int i = 0; i < RAD_NX; ++i)
        for (int j = 0; j < RAD_NX; ++j)
            for (int k = 0; k < RAD_NX; ++k) {
                const auto q = rindex(i, j, k);
                x[0][q] = i;
                x[1][q] = j;
                x[2][q] = k;
                for (int f = 0; f < NRF; ++f) {
                    const auto e = i < edge ? 1. : (i == edge ? 2. : 4.);
                    const auto fx = i < edge ? 0.9 : 1.95;
                    fine.set_field(f == rad_grid::er_i ? 1. : f == rad_grid::fx_i ? 0.9 : 0., f, i, j, k);
                    coarse.set_field(f == rad_grid::er_i ? e : f == rad_grid::fx_i ? fx : 0., f, i, j, k);
                }
            }

    fine.set_X(x);
    fine.clear_amr();
    geo::direction dir;
    dir.set(1, 0, 0);
    constexpr int upper = RAD_BW + INX / 2 + 1;
    fine.set_rad_amr_boundary(coarse.get_subset({edge - 1, 2, 2}, {RAD_NX, upper, upper}), dir);
    fine.complete_rad_amr_boundary();
    const int mid = RAD_BW + INX / 2;
    const double e = fine.get_field(rad_grid::er_i, edge, mid, mid);
    const double fx = fine.get_field(rad_grid::fx_i, edge, mid, mid);
    const double outer_e = fine.get_field(rad_grid::er_i, edge + 1, mid, mid);
    const double outer_fx = fine.get_field(rad_grid::fx_i, edge + 1, mid, mid);

    // Fx has zero slope. Per-cell limiting clips only the inner flux.
    // Conservative AMR instead scales both energy slopes about the parent
    // energy 2, preserving the flux and the mean energy of the siblings.
    const bool clipped = near(e, 1.625) && near(fx, e) && near(outer_e, 2.375);
    const bool conservative = near(e, 1.95) && near(fx, 1.95) && near(outer_e, 2.05);
    if ((!clipped && !conservative) || !near(outer_fx, 1.95) || fx > e || outer_fx > outer_e) {
        std::cerr << "Invalid AMR ghosts (E, Fx) = (" << e << ", " << fx
                  << ") and (" << outer_e << ", " << outer_fx << ")\n";
        return false;
    }
    fine.store();
    fine.compute_flux(0.);
    fine.advance(0.01, 1.);
    for (int f = rad_grid::er_i; f <= rad_grid::fz_i; ++f) {
        if (!std::isfinite(fine.get_field(f, edge - 1, mid, mid))) {
            std::cerr << "Non-finite field next to AMR boundary\n";
            return false;
        }
    }
    return true;
}
}

int hpx_main() {
    const double a = 1. / std::sqrt(3.);
    // Reference wave speeds are the extreme eigenvalues of the Jacobian
    // of (Fx, Pxx, Pxy) with respect to (E, Fx, Fy) at unit light speed.
    const bool ok = check_flux(0., 0., 1. / 3., 0., -a, a) &&
        check_flux(1., 0., 1., 0., 1., 1.) &&
        check_flux(0., 0.9, 0.08433213620472224, 0., -0.3668906426828734, 0.3668906426828734) &&
        check_flux(0.6, 0.3, 0.5069883721820136, 0.14884717615601167,
            -0.08980427599348773, 0.8269584161942292) &&
        check_reconstruction() && check_amr();
    hpx::finalize();
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    return hpx::init(argc, argv);
}
