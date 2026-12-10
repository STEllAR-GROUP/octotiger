#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "octotiger/unitiger/dg4_step.hpp"

namespace {

using namespace unitiger_dg4;
constexpr double gamma_gas = 1.4;

void require(bool value, char const *name) {
    if (!value) {
        std::fprintf(stderr, "DG4 check failed: %s\n", name);
        std::exit(EXIT_FAILURE);
    }
}

void close(double actual, double expected, char const *name) {
    if (!(std::abs(actual - expected) <= 4.0e-12 * (1.0 + std::abs(expected)))) {
        std::fprintf(stderr, "DG4 %s: %.17g, expected %.17g\n", name, actual, expected);
        std::exit(EXIT_FAILURE);
    }
}

double legendre(int degree, double x) {
    switch (degree) {
    case 0:
        return 1.;
    case 1:
        return x;
    case 2:
        return (3. * x * x - 1.) / 2.;
    default:
        return (5. * x * x - 3.) * x / 2.;
    }
}

void check_basis() {
    std::array<double, 4> const lobatto{{-1., -1. / std::sqrt(5.), 1. / std::sqrt(5.), 1.}};
    constexpr std::array<double, 4> w{{1. / 6., 5. / 6., 5. / 6., 1. / 6.}};
    // Enumerate independently of the transform's indexing and node tables.
    int mode = 0;
    for (int t = 0; t <= 3; ++t) {
        for (int z = 0; z <= 3 - t; ++z) {
            for (int y = 0; y <= 3 - t - z; ++y) {
                for (int x = 0; x <= 3 - t - z - y; ++x, ++mode) {
                    SpaceTime input{};
                    int const f = mode % 5;
                    input[mode][f] = 1.;
                    auto const output = synthesis(input);
                    Nodes spatial{};
                    for (int i = 0; i < 256; ++i) {
                        double const basis = legendre(x, lobatto[i % 4]) *
                            legendre(y, lobatto[i / 4 % 4]) * legendre(z, lobatto[i / 16 % 4]) *
                            legendre(t, lobatto[i / 64]);
                        close(output[i][f], basis, "space-time synthesis");
                        if (t == 0 && i < 64) {
                            spatial[i][f] = basis;
                        }
                    }
                    if (t == 0) {
                        Modal coeff{};
                        coeff[mode][f] = 1.;
                        auto const vals = synthesis(coeff);
                        for (int i = 0; i < 64; ++i) {
                            close(vals[i][f], spatial[i][f], "space synthesis");
                        }
                        auto const recovered = analysis(spatial);
                        for (int i = 0; i < 20; ++i) {
                            close(recovered[i][f], i == mode ? 1. : 0., "space analysis");
                        }
                        int const node = (7 * mode + 1) % 64;
                        Nodes impulse{};
                        impulse[node][f] = 1.;
                        auto const moments = weighted_test(impulse);
                        double const weight = w[node % 4] * w[node / 4 % 4] * w[node / 16] *
                            (x + 0.5) * (y + 0.5) * (z + 0.5);
                        close(moments[mode][f], weight * spatial[node][f], "weak moment");
                    }
                }
            }
        }
    }
}

// An exact unsteady Euler solution is u = v (k.x)/(1+s), rho = 1/(1+s),
// p = p0/(1+s)^gamma, s = (k.v)*t. Its total-degree cubic Taylor polynomial
// contains all six quadratic-space / linear-time mixed coefficients.
void check_predictor() {
    constexpr std::array<double, 3> v{{.25, -.375, .5}}, k{{.1, .4, -.2}};
    constexpr double p0 = 1.3;
    constexpr double dt = .2;
    double const rate = v[0] * k[0] + v[1] * k[1] + v[2] * k[2];
    double const speed_squared = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    auto const reference = [&](double x, double y, double z, double time) {
        double const s = rate * time;
        double const h = k[0] * x + k[1] * y + k[2] * z;
        State u{};
        u[0] = 1. - s + s * s - s * s * s;
        for (int a = 0; a < 3; ++a) {
            u[a + 1] = v[a] * h * (1. - 2. * s + 3. * s * s);
        }
        double const pressure_factor = 1. - gamma_gas * s +
            .5 * gamma_gas * (gamma_gas + 1.) * s * s -
            gamma_gas * (gamma_gas + 1.) * (gamma_gas + 2.) * s * s * s / 6.;
        u[4] = p0 / (gamma_gas - 1.) * pressure_factor + .5 * speed_squared * h * h * (1. - 3. * s);
        return u;
    };
    Nodes data{};
    for (int i = 0; i < 64; ++i) {
        data[i] = reference(nodes[i % 4], nodes[i / 4 % 4], nodes[i / 16], 0.);
    }
    auto const output = synthesis(predict(analysis(data), dt / 2., gamma_gas));
    for (int i = 0; i < 256; ++i) {
        auto const exact = reference(
            nodes[i % 4], nodes[i / 4 % 4], nodes[i / 16 % 4], dt * (1. + nodes[i / 64]) / 2.);
        for (int f = 0; f < 5; ++f) {
            close(output[i][f], exact[f], "affine Euler CK predictor");
        }
    }
}

void check_limiter() {
    Modal cell{};
    cell[0] = conserved({1., 0., 0., 0., 1.}, gamma_gas);
    std::array<State, 3> minus{{cell[0], cell[0], cell[0]}}, plus = minus;
    minus[0][0] = .9;
    plus[0][0] = 1.3;
    cell[index(1, 0, 0)][0] = .8;
    cell[index(0, 2, 0)][1] = .3;
    cell[index(1, 1, 1)][0] = .7;
    require(troubled(cell), "cubic modal sensor");
    auto const mean = cell[0];
    limit_linear(cell, minus, plus, gamma_gas);
    close(cell[index(1, 0, 0)][0], 1. / 15., "theta slope on reference cell");
    for (int i = 0; i < 20; ++i) {
        auto const p = exponents(i);
        for (int f = 0; f < 5; ++f) {
            if (i == 0) {
                close(cell[0][f], mean[f], "limiter mean");
            } else if (p[0] + p[1] + p[2] > 1) {
                close(cell[i][f], 0., "post-hoc mode truncation");
            }
        }
    }
    require(!troubled(cell), "linear modal sensor");
}

State center_value(Modal const &cell) {
    State value{};
    for (int m = 0; m < 20; ++m) {
        auto const a = exponents(m);
        double const w = legendre(a[0], 0.) * legendre(a[1], 0.) * legendre(a[2], 0.);
        for (int f = 0; f < 5; ++f) {
            value[f] += w * cell[m][f];
        }
    }
    return value;
}

void check_rescaling(Modal cell) {
    auto const initial = cell;
    double theta = 1.;
    require(limit_positive(cell, gamma_gas, theta), "admissible mean can be rescaled");
    require(0. < theta && theta < 1., "nontrivial positivity factor");
    require(cell[0] == initial[0], "positivity preserves mean");
    for (int m = 1; m < 20; ++m) {
        for (int f = 0; f < 5; ++f) {
            close(cell[m][f], theta * initial[m][f],
                "common positivity factor for all modes and fields");
            if (initial[m][f] != 0.) {
                require(cell[m][f] != 0., "positivity retains nonzero high modes");
            }
        }
    }
    for (auto const &node : synthesis(cell)) {
        require(admissible(node, gamma_gas), "positive Lobatto state after rescaling");
    }
    require(admissible(center_value(cell), gamma_gas), "positive expansion center after rescaling");
}

void check_positivity() {
    Modal smooth{};
    smooth[0] = conserved({1., 0., 0., 0., 1.}, gamma_gas);
    smooth[index(1, 1, 1)][4] = .05;
    auto identity = smooth;
    double theta = 0.;
    require(limit_positive(identity, gamma_gas, theta) && theta == 1. && identity == smooth,
        "positive smooth cubic is unchanged");

    auto density = smooth;
    density[index(3, 0, 0)][0] = 1.5;
    auto const density_node = synthesis(density)[0];
    require(density_node[0] < 0. && pressure(density_node, gamma_gas) > 0., "density-only fixture");
    check_rescaling(density);

    auto press = smooth;
    press[index(0, 3, 0)][1] = 4.;
    auto const pressure_node = synthesis(press)[0];
    require(
        pressure_node[0] > 0. && pressure(pressure_node, gamma_gas) < 0., "pressure-only fixture");
    check_rescaling(press);

    auto bad_mean = smooth;
    bad_mean[0][4] = -1.;
    require(!limit_positive(bad_mean, gamma_gas, theta), "reject inadmissible mean");

    // Every Lobatto density is positive but the density at the CK expansion
    // center is -1/2. A stationary constant-pressure contact preserves all
    // surviving quadratic density modes after rescaling.
    Modal bad_center{};
    bad_center[0] = smooth[0];
    bad_center[index(2, 0, 0)][0] = 1.;
    bad_center[index(0, 2, 0)][0] = 1.;
    bad_center[index(0, 0, 2)][0] = 1.;
    for (auto const &node : synthesis(bad_center)) {
        require(admissible(node, gamma_gas), "center-only fixture positive at every Lobatto node");
    }
    require(center_value(bad_center)[0] < 0., "center-only fixture negative at centroid");
    check_rescaling(bad_center);
    std::vector<Modal> mesh(8, bad_center);
    size_t limited = 0;
    require(step(mesh, 2, .001, gamma_gas, true, limited), "positivity before CK prediction");
    for (auto const &cell : mesh) {
        require(cell[index(2, 0, 0)][0] > 0., "positive predictor retained quadratic contact");
        close(cell[0][0], 1., "rescaled stationary mean density");
        require(admissible(center_value(cell), gamma_gas), "updated positive centroid");
    }
}

void check_faces_and_step() {
    State const state = conserved({1., .12, -.23, .04, .9}, gamma_gas);
    for (int d = 0; d < 3; ++d) {
        auto const equal_flux = hllc(state, state, d, gamma_gas);
        auto const physical_flux = flux(state, d, gamma_gas);
        auto const contact = hllc(conserved({.5, 0., 0., 0., .9}, gamma_gas),
            conserved({1., 0., 0., 0., .9}, gamma_gas), d, gamma_gas);
        for (int f = 0; f < 5; ++f) {
            close(equal_flux[f], physical_flux[f], "HLLC consistency");
            close(contact[f], f == d + 1 ? .9 : 0., "stationary contact");
        }
    }
    constexpr int n = 3;
    std::vector<Modal> cells(n * n * n);
    for (auto &c : cells) {
        c[0] = state;
    }
    size_t limited = 0;
    require(step(cells, n, .002, gamma_gas, true, limited), "uniform DG step");
    require(limited == 0, "uniform Persson mask");
    for (auto const &c : cells) {
        for (int m = 0; m < 20; ++m) {
            for (int f = 0; f < 5; ++f) {
                close(c[m][f], m == 0 ? state[f] : 0., "free stream");
            }
        }
    }
    cells[0][index(3, 0, 0)][0] = .65;
    cells[1][0] = conserved({1.2, -.1, .3, 0., 1.}, gamma_gas);
    State before{};
    for (auto const &c : cells) {
        for (int f = 0; f < 5; ++f) {
            before[f] += c[0][f];
        }
    }
    require(step(cells, n, .002, gamma_gas, true, limited), "periodic step with clipping");
    require(limited > 0 && limited < cells.size(), "localized clipping mask");
    State after{};
    for (auto const &c : cells) {
        for (int f = 0; f < 5; ++f) {
            after[f] += c[0][f];
        }
    }
    for (int f = 0; f < 5; ++f) {
        close(after[f], before[f], "periodic conservation after clipping");
    }
}

}    // namespace

int main() {
    check_basis();
    check_predictor();
    check_limiter();
    check_positivity();
    check_faces_and_step();
    return EXIT_SUCCESS;
}
