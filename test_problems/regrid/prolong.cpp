// Copyright (c) 2026 AUTHORS
// Distributed under the Boost Software License, Version 1.0.

#include "octotiger/grid.hpp"
#include "octotiger/options.hpp"

#include <cmath>
#include <stdexcept>

namespace {
void check_close(real actual, real expected, const char *message) {
    if (!(std::abs(actual - expected) <= 1.e-13)) {
        throw std::runtime_error(message);
    }
}
}

void test_prolongation() {
    // Exercise the high octant so the parent coordinate offsets are nonzero.
    grid parent(2.0 / INX, {-1, -1, -1});
    grid child(1.0 / INX, {0, 0, 0});
    constexpr int first = H_BW + INX / 2;
    constexpr integer lo = 2 * first;
    constexpr integer hi = lo + INX;
    const auto gradient = [](real x, real y, real z) {
        return (x + 2 * y - 3 * z) / (16 * INX);
    };

    enum Profile { mixture, degenerate, linear, dual_energy, vacuum };
    for (auto profile : {mixture, degenerate, linear, dual_energy, vacuum}) {
        opts().eos = profile == degenerate ? WD : IDEAL;
        const auto cold = [profile](real rho) {
            return profile == degenerate ? ztwd_energy(rho) : 0.0;
        };
        for (int i = 0; i < H_NX; ++i) {
            for (int j = 0; j < H_NX; ++j) {
                for (int k = 0; k < H_NX; ++k) {
                    const int c = hindex(i, j, k);
                    for (int f = 0; f < opts().n_fields; ++f) {
                        parent.get_field(f)[c] = 0;
                    }
                    if (profile == vacuum) {
                        continue;
                    }
                    // The individual species have zero limited slope at x = 0,
                    // while independently limiting their sum gives slope 1.
                    const real g = gradient(i - first, j - first, k - first);
                    const real a = profile == linear ? 1 + g : (i < first ? 1 : 2);
                    const real b = profile == linear ? 1 + 2 * g : (i > first ? 2 : 1);
                    const real p = profile == linear ? 0.5 + g : a + b - 2;
                    const real thermal = profile == dual_energy ? -0.01 : 0.01;
                    parent.get_field(spc_i)[c] = a;
                    parent.get_field(spc_i + 1)[c] = b;
                    parent.get_field(rho_i)[c] = a + b;
                    parent.get_field(sx_i)[c] = p;
                    parent.get_field(egas_i)[c] = profile == linear ? 2 + g :
                        cold(a + b) + thermal + 0.5 * p * p / (a + b);
                    parent.get_field(tau_i)[c] = 0.1;
                }
            }
        }

        child.set_prolong(parent.get_prolong({lo, lo, lo}, {hi, hi, hi}), parent.get_outflows_raw());
        for (int i = 0; i < INX; ++i) {
            for (int j = 0; j < INX; ++j) {
                for (int k = 0; k < INX; ++k) {
                    const int c = hindex(H_BW + i, H_BW + j, H_BW + k);
                    const real rho = child.get_field(rho_i)[c];
                    const real p = child.get_field(sx_i)[c];
                    const real E = child.get_field(egas_i)[c];
                    check_close(rho, child.get_field(spc_i)[c] + child.get_field(spc_i + 1)[c],
                        "Prolonged density disagrees with the species sum");
                    if (profile == vacuum) {
                        check_close(rho, 0, "Prolongation added mass to a vacuum");
                    } else if (profile == dual_energy) {
                        check_close(child.get_field(tau_i)[c], 0.1, "Lost dual-energy tracer");
                        check_close(p, i < 2 ? 1 : 2, "Invalid parent did not fall back to constant momentum");
                    } else if (!(rho > 0 && E - 0.5 * p * p / rho > cold(rho))) {
                        throw std::runtime_error("Prolongation produced an inadmissible fine cell");
                    }
                    if (profile == linear) {
                        const real g = gradient(i * 0.5 - 0.25, j * 0.5 - 0.25, k * 0.5 - 0.25);
                        check_close(rho, 2 + 3 * g, "Changed linear density");
                        check_close(p, 0.5 + g, "Changed linear momentum");
                        check_close(E, 2 + g, "Changed linear energy");
                    }
                }
            }
        }

        const auto restricted = child.get_restrict();
        std::size_t index = 0;
        for (int f = 0; f < opts().n_fields; ++f) {
            for (int i = first; i < H_BW + INX; ++i) {
                for (int j = first; j < H_BW + INX; ++j) {
                    for (int k = first; k < H_BW + INX; ++k) {
                        check_close(restricted[index++], parent.get_field(f)[hindex(i, j, k)],
                            "Restriction after prolongation changed a parent average");
                    }
                }
            }
        }
    }
}
