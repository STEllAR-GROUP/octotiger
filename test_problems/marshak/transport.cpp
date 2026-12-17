// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include <hpx/hpx_init.hpp>

#include "octotiger/options.hpp"
#include "octotiger/physcon.hpp"
#include "octotiger/radiation/rad_grid.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <vector>

namespace {
bool near(double a, double b) {
    return std::abs(a - b) < 1.e-13;
}

std::vector<std::vector<real>> coordinates() {
    std::vector<std::vector<real>> x(NDIM);
    for (auto& axis : x) axis.reserve(H_N3);
    for (int i = 0; i < H_NX; ++i)
        for (int j = 0; j < H_NX; ++j)
            for (int k = 0; k < H_NX; ++k) {
                x[0].push_back(i);
                x[1].push_back(j);
                x[2].push_back(k);
            }
    return x;
}

// Use the production PLM flux on two constant plateaus. The left plateau
// gives the physical flux. At the jump the right state is a tangential
// beam, with zero normal flux, pressure column and wave speeds at rest.
// This makes the HLL result sensitive to the left state's M1 eigenvalues.
bool check_flux(double fn, double ft, double pnn, double pnt, double lower, double upper) {
    constexpr int mid = RAD_BW + INX / 2;
    constexpr double omega = 0.125 / H_BW;
    rad_grid block(1.);
    block.set_X(coordinates());
    opts().clight_retard = 1.;
    for (double c : {0.5, 1., 2.}) {
        physcon().c = c;
        // Components in local coordinates (E, F_normal, F_tangent, F_other).
        const double left[] = {2., 2. * c * fn, 2. * c * ft, 0.};
        const double right[] = {1., 0., c, 0.};
        const double flux[] = {left[1], 2. * c * c * pnn, 2. * c * c * pnt, 0.};
        for (int d = 0; d < NDIM; ++d) {
            const integer field[] = {rad_grid::er_i, rad_grid::fx_i + d,
                rad_grid::fx_i + (d + 1) % NDIM, rad_grid::fx_i + (d + 2) % NDIM};
            for (int i = 0; i < RAD_NX; ++i)
                for (int j = 0; j < RAD_NX; ++j)
                    for (int k = 0; k < RAD_NX; ++k) {
                        const int normal = d == 0 ? i : d == 1 ? j : k;
                        const auto* u = normal < mid ? left : right;
                        for (int f = 0; f < NRF; ++f)
                            block.set_field(u[f], field[f], i, j, k);
                    }
            block.compute_flux(omega);
            for (const int face : {mid - 1, mid}) {
                // One 2x2 face patch. Rotation gives two distinct normal
                // velocities on x and y faces and zero velocity along z.
                std::array<integer, NDIM> lo, hi;
                lo.fill(RAD_BW);
                hi.fill(RAD_BW + 2);
                lo[d] = face;
                hi[d] = face + 1;
                const auto actual = block.get_flux_restrict(lo, hi, d);
                for (int f = 0; f < NRF; ++f) {
                    double expected = 0.;
                    for (int row = 0; row < 2; ++row) {
                        const double v = (d == 0 ? -omega : d == 1 ? omega : 0.) * (H_BW + row);
                        const double fl = flux[f] - v * left[f];
                        if (face < mid) {
                            expected += 0.5 * fl;
                        } else {
                            const double am = std::min({0., c * lower - v, -v});
                            const double ap = std::max({0., c * upper - v, -v});
                            const double fr = -v * right[f];
                            expected += 0.5 * (ap * fl - am * fr + ap * am * (right[f] - left[f])) / (ap - am);
                        }
                    }
                    if (!near(actual[field[f]], expected)) {
                        std::cerr << "Incorrect M1 " << (face < mid ? "physical" : "HLL")
                                  << " flux for (" << fn << ", " << ft << "), c=" << c
                                  << ", dim=" << d << ", field=" << field[f]
                                  << ": got " << actual[field[f]] << ", expected " << expected << '\n';
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

bool check_reconstruction() {
    // A beam with all wave speeds positive isolates the upwind state.
    // Left cell E=2, neighbors 1,4. Its right trace is 2+2/3. For
    // Fx/E = .8,.9,.95 the trace is .9+1/30. The opposite face has
    // zero slope on the upstream plateau. Check the energy divergence.
    physcon().c = 2.;
    opts().clight_retard = 2.;
    constexpr int mid = RAD_BW + INX / 2;
    rad_grid block(1.);
    block.set_X(coordinates());
    for (int i = 0; i < RAD_NX; ++i)
        for (int j = 0; j < RAD_NX; ++j)
            for (int k = 0; k < RAD_NX; ++k) {
                const double e = i < mid ? 1. : (i == mid ? 2. : 4.);
                const double fn = i < mid ? 0.8 : (i == mid ? 0.9 : 0.95);
                block.set_field(e, rad_grid::er_i, i, j, k);
                block.set_field(e * fn, rad_grid::fx_i, i, j, k);
                block.set_field(0., rad_grid::fy_i, i, j, k);
                block.set_field(0., rad_grid::fz_i, i, j, k);
            }
    block.store();
    block.compute_flux(0.);
    block.advance(0.125, 1.);
    const double actual = block.get_field(rad_grid::er_i, mid, mid, mid);
    const double expected = 2. - 0.125 * ((2. + 2./3.) * (0.9 + 1./30.) - 0.8);
    if (!near(actual, expected)) {
        std::cerr << "van Leer E and F/E reconstruction gave " << actual << " instead of " << expected << '\n';
        return false;
    }
    return true;
}

// Unit beams point in -y, +x and +y in successive columns. PLM gives
// the middle beam a transverse slope. The raw HLL update leaves it
// outside the M1 cone even though its reconstructed trace is causal.
bool check_face_split() {
    constexpr int mid = RAD_BW + INX / 2;
    constexpr double dt = 1. / 3.; // S = dx/(3 dt) = c = 1
    physcon().c = opts().clight_retard = 1.;
    rad_grid block(1.);
    block.set_X(coordinates());
    const auto face = [&](double step) {
        block.compute_flux(0., 0., nullptr, step);
        return block.get_flux_restrict({mid, RAD_BW, RAD_BW}, {mid + 1, RAD_BW + 2, RAD_BW + 2}, 0);
    };
    for (bool outward : {false, true}) {
        for (int i = 0; i < RAD_NX; ++i) {
            const double e = outward && i < mid ? 49. : 1.;
            const double fx = outward ? (i < mid ? -e : e) : (i == mid - 1 ? 1. : 0.);
            const double fy = outward ? 0. : (i < mid - 1 ? -1. : i == mid - 1 ? 0. : 1.);
            for (int j = 0; j < RAD_NX; ++j)
                for (int k = 0; k < RAD_NX; ++k) {
                    block.set_field(e, rad_grid::er_i, i, j, k);
                    block.set_field(fx, rad_grid::fx_i, i, j, k);
                    block.set_field(fy, rad_grid::fy_i, i, j, k);
                    block.set_field(0., rad_grid::fz_i, i, j, k);
                }
        }
        if (outward) {
            // Oppositely directed beams recede from the face. Both
            // incident packets have zero energy, even at unequal E.
            for (double h : face(dt)) {
                if (h != 0.) {
                    std::cerr << "Nonzero flux between receding beams: " << h << '\n';
                    return false;
                }
            }
            continue;
        }
        block.store();
        const auto raw = face(0.);
        const auto h = face(dt);
        // The two incident packets are (1,1,0)*2 and (1,0,1).
        // The split keeps the energy transfer and returns a fraction
        // theta of their sum to the left cell.
        const double theta = (2. - 2.*raw[0]) / 3.;
        if (!(std::hypot(1. - dt*raw[1], dt*raw[2]) > 1. - dt*raw[0] &&
              near(h[0], raw[0]) && near(h[1], 1. - theta) && near(h[2], -0.5*theta) && near(h[3], 0.))) {
            std::cerr << "Incorrect beam split at the shared face\n";
            return false;
        }
        block.advance(dt, 1.);
        // The two outer faces have zero physical and numerical flux.
        for (int i : {mid - 1, mid}) {
            const auto u = [&](int f) { return block.get_field(f, i, mid, mid); };
            const bool left = i < mid;
            const double sign = left ? -1. : 1.;
            if (!(std::hypot(u(1), u(2), u(3)) <= u(0) &&
                  near(u(0), 1. + sign*dt*h[0]) && near(u(1), (left ? 1. : 0.) + sign*dt*h[1]) &&
                  near(u(2), (left ? 0. : 1.) + sign*dt*h[2]) && near(u(3), 0.))) {
                std::cerr << "Noncausal or nonconservative beam update at i=" << i << '\n';
                return false;
            }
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
    constexpr int edge = RAD_BW + INX;
    for (int i = 0; i < RAD_NX; ++i)
        for (int j = 0; j < RAD_NX; ++j)
            for (int k = 0; k < RAD_NX; ++k) {
                for (int f = 0; f < NRF; ++f) {
                    const auto e = i < edge ? 1. : (i == edge ? 2. : 4.);
                    const auto fx = i < edge ? 0.9 : 1.95;
                    fine.set_field(f == rad_grid::er_i ? 1. : f == rad_grid::fx_i ? 0.9 : 0., f, i, j, k);
                    coarse.set_field(f == rad_grid::er_i ? e : f == rad_grid::fx_i ? fx : 0., f, i, j, k);
                }
            }

    fine.set_X(coordinates());
    fine.clear_amr();
    geo::direction dir;
    dir.set(1, 0, 0);
    constexpr int upper = RAD_BW + INX / 2 + 1;
    fine.set_rad_amr_boundary(coarse.get_subset({edge - 1, RAD_BW - 1, RAD_BW - 1}, {edge + 2, upper, upper}), dir);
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
    fine.compute_flux(0., 0., nullptr, 0.01);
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

int hpx_main(int argc, char** argv) {
    if (argc == 2) opts().rad_kernel = argv[1];
    const double a = 1. / std::sqrt(3.);
    // Reference wave speeds are the extreme eigenvalues of the Jacobian
    // of (Fx, Pxx, Pxy) with respect to (E, Fx, Fy) at unit light speed.
    const bool ok = check_flux(0., 0., 1. / 3., 0., -a, a) &&
        check_flux(1., 0., 1., 0., 1., 1.) &&
        check_flux(-1., 0., 1., 0., -1., -1.) &&
        check_flux(0., 0.9, 0.08433213620472224, 0., -0.3668906426828734, 0.3668906426828734) &&
        check_flux(0.6, 0.3, 0.5069883721820136, 0.14884717615601167,
            -0.08980427599348773, 0.8269584161942292) &&
        check_reconstruction() && check_face_split() && check_amr();
    hpx::finalize();
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    return hpx::init(argc, argv);
}
