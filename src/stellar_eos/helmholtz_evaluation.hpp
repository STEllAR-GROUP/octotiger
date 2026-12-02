// Scalar and four-lane evaluation of the Timmes Helmholtz free-energy table.
// Distributed under the Boost Software License, Version 1.0 (see LICENSE).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include "octotiger/stellar_eos/helmholtz_eos.hpp"

namespace helmholtz_detail {

constexpr double kTemperatureFloor = 3000.0;  // K
constexpr double kBoltzmann = 1.380650424e-16;  // erg/K
constexpr double kAvogadro = 6.0221417930e23;  // 1/mol
constexpr int kMaximumIterations = 160;

inline int cellIndex(double coordinate, double minimumLog, double inverseStep, int nodes) {
    int const cell = int((std::log10(coordinate) - minimumLog) * inverseStep) + 1;
    return std::max(1, std::min(cell, nodes - 1)) - 1;
}

struct TemperatureBracket {
    double target;    // Specific internal energy in code units.
    double lower;     // Lower bracket temperature in K.
    double upper;     // Upper bracket temperature in K.
    double lastStep;  // Magnitude of the previous step in K.

    bool start(double &temperature, double energy, double conversion, double abar, double zbar) const {
        if (target <= energy) {
            return true;
        }
        double const guess = lower + (2.0 / 3.0) * (target - energy) * conversion * abar / (zbar + 1.0);
        temperature = std::min(guess, upper);
        return false;
    }

    bool advance(double &temperature, double energy, double cv, double tableMaximum) {
        double const residual = energy - target;
        double const tolerance = 1.0e-9 * temperature;
        if (residual < 0.0 && upper == tableMaximum && upper - temperature <= tolerance) {
            if (temperature < upper) {
                temperature = upper;
                return false;
            }
            if (target <= energy * (1.0 + 2.0 * std::numeric_limits<double>::epsilon())) {
                return true;
            }
            throw std::out_of_range("Helmholtz energy exceeds the upper table boundary");
        }
        if (residual == 0.0 || (cv > 0.0 && std::abs(residual) <= cv * tolerance)) {
            return true;
        }
        if (residual < 0.0) {
            lower = temperature;
        } else {
            upper = temperature;
        }
        if (upper - lower <= tolerance) {
            return true;
        }
        double next = std::sqrt(lower * upper);
        if (cv > 0.0) {
            double const step = residual / cv;
            double const trial = temperature - step;
            if (trial > lower && trial < upper && std::abs(step) < 0.5 * lastStep) {
                next = trial;
            }
        }
        lastStep = std::abs(next - temperature);
        temperature = next;
        return false;
    }
};

}  // namespace helmholtz_detail

template<class Lanes>
void helm_eos::evaluate(EosValues<typename Lanes::Value> &state) const {
    using Value = typename Lanes::Value;
    auto const den = state.rho * densityToCgs_;
    auto const temp = Lanes::maximum(state.T, Lanes::splat(helmholtz_detail::kTemperatureFloor));
    auto const ytot1 = 1.0 / state.abar;
    auto const ye = Lanes::maximum(Lanes::splat(1.0e-16), ytot1 * state.zbar);
    auto const deni = 1.0 / den;
    auto const kt = helmholtz_detail::kBoltzmann * temp;
    auto const xni = helmholtz_detail::kAvogadro * ytot1 * den;
    auto const pion = xni * kt;
    auto const dpiondt = xni * helmholtz_detail::kBoltzmann;
    auto const eion = 1.5 * pion * deni;
    auto const deiondt = 1.5 * dpiondt * deni;
    auto const din = ye * den;

    auto const iat = Lanes::index(din, dlo, dstpi, IMAX);
    auto const jat = Lanes::index(temp, tlo, tstpi, JMAX);
    auto const indices = Lanes::offsets(iat, jat, JMAX);
    std::array<Value, 36> fi;
    auto const loadCorners = [&](auto const &table, size_t first) {
        fi[first]     = Lanes::loadNode(table, iat,     jat,     indices);
        fi[first + 1] = Lanes::loadNode(table, iat + 1, jat,     indices + JMAX);
        fi[first + 2] = Lanes::loadNode(table, iat,     jat + 1, indices + 1);
        fi[first + 3] = Lanes::loadNode(table, iat + 1, jat + 1, indices + JMAX + 1);
    };
    loadCorners(f, 0);
    loadCorners(ft, 4);
    loadCorners(ftt, 8);
    loadCorners(fd, 12);
    loadCorners(fdd, 16);
    loadCorners(fdt, 20);
    loadCorners(fddt, 24);
    loadCorners(fdtt, 28);
    loadCorners(fddtt, 32);

    auto const psi0 = [](Value z) {
        return (z * z * z * (z * (-6.0 * z + 15.0) - 10.0) + 1.0);
    };

    auto const dpsi0 = [](Value z) {
        return (z * z * (z * (-30.0 * z + 60.0) - 30.0));
    };

    auto const ddpsi0 = [](Value z) {
        return (z * (z * (-120.0 * z + 180.0) - 60.0));
    };

    auto const psi1 = [](Value z) {
        return (z * (z * z * (z * (-3.0 * z + 8.0) - 6.0) + 1.0));
    };

    auto const dpsi1 = [](Value z) {
        return (z * z * (z * (-15.0 * z + 32.0) - 18.0) + 1.0);
    };

    auto const ddpsi1 = [](Value z) {
        return (z * (z * (-60.0 * z + 96.0) - 36.0));
    };

    auto const psi2 = [](Value z) {
        return (0.5 * z * z * (z * (z * (-z + 3.0) - 3.0) + 1.0));
    };

    auto const dpsi2 = [](Value z) {
        return (0.5 * z * (z * (z * (-5.0 * z + 12.0) - 9.0) + 2.0));
    };

    auto const ddpsi2 = [](Value z) {
        return (0.5 * (z * (z * (-20.0 * z + 36.0) - 18.0) + 2.0));
    };

    auto const h5 = [&fi](Value w0t, Value w1t, Value w2t, Value w0mt, Value w1mt, Value w2mt,
            Value w0d, Value w1d, Value w2d, Value w0md, Value w1md, Value w2md) {
        return fi[0] * w0d * w0t + fi[1] * w0md * w0t + fi[2] * w0d * w0mt + fi[3] * w0md * w0mt + fi[4] * w0d * w1t + fi[5] * w0md * w1t + fi[6] * w0d * w1mt
                + fi[7] * w0md * w1mt + fi[8] * w0d * w2t + fi[9] * w0md * w2t + fi[10] * w0d * w2mt + fi[11] * w0md * w2mt + fi[12] * w1d * w0t
                + fi[13] * w1md * w0t + fi[14] * w1d * w0mt + fi[15] * w1md * w0mt + fi[16] * w2d * w0t + fi[17] * w2md * w0t + fi[18] * w2d * w0mt
                + fi[19] * w2md * w0mt + fi[20] * w1d * w1t + fi[21] * w1md * w1t + fi[22] * w1d * w1mt + fi[23] * w1md * w1mt + fi[24] * w2d * w1t
                + fi[25] * w2md * w1t + fi[26] * w2d * w1mt + fi[27] * w2md * w1mt + fi[28] * w1d * w2t + fi[29] * w1md * w2t + fi[30] * w1d * w2mt
                + fi[31] * w1md * w2mt + fi[32] * w2d * w2t + fi[33] * w2md * w2t + fi[34] * w2d * w2mt + fi[35] * w2md * w2mt;
    };

    auto const xt = Lanes::maximum((temp - Lanes::load(t, jat)) * Lanes::load(dti_sav, jat), Lanes::splat(0.0));
    auto const xd = Lanes::maximum((din - Lanes::load(d, iat)) * Lanes::load(ddi_sav, iat), Lanes::splat(0.0));
    auto const mxt = 1.0 - xt;
    auto const mxd = 1.0 - xd;

    auto const si0t = psi0(xt);
    auto const si1t = psi1(xt) * Lanes::load(dt_sav, jat);
    auto const si2t = psi2(xt) * Lanes::load(dt2_sav, jat);
    auto const si0mt = psi0(mxt);
    auto const si1mt = -psi1(mxt) * Lanes::load(dt_sav, jat);
    auto const si2mt = psi2(mxt) * Lanes::load(dt2_sav, jat);
    auto const dsi0t = dpsi0(xt) * Lanes::load(dti_sav, jat);
    auto const dsi1t = dpsi1(xt);
    auto const dsi2t = dpsi2(xt) * Lanes::load(dt_sav, jat);
    auto const dsi0mt = -dpsi0(mxt) * Lanes::load(dti_sav, jat);
    auto const dsi1mt = dpsi1(mxt);
    auto const dsi2mt = -dpsi2(mxt) * Lanes::load(dt_sav, jat);
    auto const si0d = psi0(xd);
    auto const si1d = psi1(xd) * Lanes::load(dd_sav, iat);
    auto const si2d = psi2(xd) * Lanes::load(dd2_sav, iat);
    auto const si0md = psi0(mxd);
    auto const si1md = -psi1(mxd) * Lanes::load(dd_sav, iat);
    auto const si2md = psi2(mxd) * Lanes::load(dd2_sav, iat);
    auto const ddsi0t = ddpsi0(xt) * Lanes::load(dt2i_sav, jat);
    auto const ddsi1t = ddpsi1(xt) * Lanes::load(dti_sav, jat);
    auto const ddsi2t = ddpsi2(xt);
    auto const ddsi0mt = ddpsi0(mxt) * Lanes::load(dt2i_sav, jat);
    auto const ddsi1mt = -ddpsi1(mxt) * Lanes::load(dti_sav, jat);
    auto const ddsi2mt = ddpsi2(mxt);
    auto const dsi0d = dpsi0(xd) * Lanes::load(ddi_sav, iat);
    auto const dsi1d = dpsi1(xd);
    auto const dsi2d = dpsi2(xd) * Lanes::load(dd_sav, iat);
    auto const dsi0md = -dpsi0(mxd) * Lanes::load(ddi_sav, iat);
    auto const dsi1md = dpsi1(mxd);
    auto const dsi2md = -dpsi2(mxd) * Lanes::load(dd_sav, iat);

    auto const df_d = h5(si0t, si1t, si2t, si0mt, si1mt, si2mt, dsi0d, dsi1d, dsi2d, dsi0md, dsi1md, dsi2md);
    auto const df_dt = h5(dsi0t, dsi1t, dsi2t, dsi0mt, dsi1mt, dsi2mt, dsi0d, dsi1d, dsi2d, dsi0md, dsi1md, dsi2md);
    auto x = din * din;
    auto const pele = x * df_d;
    auto const dpepdt = x * df_dt;
    auto const free = h5(si0t, si1t, si2t, si0mt, si1mt, si2mt, si0d, si1d, si2d, si0md, si1md, si2md);
    auto const df_t = h5(dsi0t, dsi1t, dsi2t, dsi0mt, dsi1mt, dsi2mt, si0d, si1d, si2d, si0md, si1md, si2md);
    auto const df_tt = h5(ddsi0t, ddsi1t, ddsi2t, ddsi0mt, ddsi1mt, ddsi2mt, si0d, si1d, si2d, si0md, si1md, si2md);
    auto const sele = -df_t * ye;
    auto const dsepdt = -df_tt * ye;
    auto const eele = ye * free + temp * sele;
    auto const deepdt = temp * dsepdt;
    state.p = pele + pion;
    state.e = eele + eion;
    state.cv = deiondt + deepdt;
    auto const densitySlope = Lanes::pack([&](size_t lane) {
        return pressureDensitySlope(Lanes::element(din, lane), Lanes::element(temp, lane),
                Lanes::element(ytot1, lane), Lanes::element(ye, lane),
                Lanes::element(iat, lane), Lanes::element(jat, lane));
    });
    auto const dpgasdt = dpiondt + dpepdt;
    auto const pressureSlopePerDensity = dpgasdt * deni;
    x = densitySlope + temp * pressureSlopePerDensity * pressureSlopePerDensity / state.cv;
    state.cs = Lanes::soundSpeed(x);
    state.p /= dyne_to_code / std::pow(cm_to_code, 2);
    state.e /= erg_to_code / g_to_code;
    state.cs /= cm_to_code / s_to_code;
    state.cv /= erg_to_code / g_to_code;
}
