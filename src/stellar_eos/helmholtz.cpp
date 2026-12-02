#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>

#include "helmholtz_evaluation.hpp"
#include "octotiger/stellar_eos/helmholtz_eos.hpp"

helm_eos &get_helmholtz_eos() {
	static auto const eos = std::make_unique<helm_eos>();
	return *eos;
}

helm_eos::State helm_eos::state_from_energy(double rho, double ene, double abar, double zbar) {
	eos_t eos;
	eos.rho = rho;
	eos.abar = abar;
	eos.zbar = zbar;
	eos.e = ene / rho;
	compute_T(&eos);
	return {eos.T, eos.p, eos.cs};
}

double helm_eos::pressure_from_energy(double rho, double ene, double abar, double zbar) {
	return state_from_energy(rho, ene, abar, zbar).pressure;
}

std::pair<double, double> helm_eos::pressure_and_soundspeed(double rho, double ene, double abar, double zbar) {
	auto const state = state_from_energy(rho, ene, abar, zbar);
	return {state.pressure, state.soundSpeed};
}

double helm_eos::T_from_energy(double rho, double ene, double abar, double zbar) {
	return state_from_energy(rho, ene, abar, zbar).temperature;
}

namespace {

struct ScalarLane {
    using Value = double;
    static double splat(double value) { return value; }
    static double maximum(double a, double b) { return std::max(a, b); }
    static double soundSpeed(double square) { return square < 0.0 ? 0.0 : std::sqrt(square); }
    static int index(double value, double low, double step, int nodes) {
        return helmholtz_detail::cellIndex(value, low, step, nodes);
    }
    static int offsets(int i, int j, int stride) { return i * stride + j; }
    template<class T>
    static T element(T value, size_t) { return value; }
    template<class F>
    static double pack(F const &f) { return f(0); }
    template<size_t N>
    static double load(std::array<double, N> const &values, int i) { return values[i]; }
    template<class Table>
    static double loadNode(Table const &table, int i, int j, int) { return table[i][j]; }
};

struct PressureDerivativePoint {
    double value;             // dP_e/dD at fixed T [cm^2/s^2], D = rho * Ye [g/cm^3].
    double densitySlope;      // d(value)/dD [cm^5/(g s^2)].
    double temperatureSlope;  // d(value)/dT [cm^2/(s^2 K)].
    double mixedSlope;        // d^2(value)/(dD dT) [cm^5/(g s^2 K)].
};

constexpr int kPressureDensities = 541;
constexpr int kPressureTemperatures = 201;
constexpr int kPressureStride = 2;  // Free-energy grid intervals per pressure grid interval.
constexpr PressureDerivativePoint kPressureDerivatives[kPressureTemperatures][kPressureDensities] = {
#include "helmholtz_pressure_table.inc"
};

struct CubicHermiteWeights {
    double left;        // Weight of the value at the lower end of the interval.
    double right;       // Weight of the value at the upper end of the interval.
    double leftSlope;   // Weight of the lower-end derivative, in coordinate units.
    double rightSlope;  // Weight of the upper-end derivative, in coordinate units.

    double interpolate(double v0, double v1, double slope0, double slope1) const {
        return left * v0 + right * v1 + leftSlope * slope0 + rightSlope * slope1;
    }
};

CubicHermiteWeights cubicWeights(double coordinate, double lower, double upper) {
    double const width = upper - lower;
    double const x = std::max(0.0, std::min(1.0, (coordinate - lower) / width));
    double const y = 1.0 - x;
    return {y * y * (1.0 + 2.0 * x), x * x * (1.0 + 2.0 * y),
            width * x * y * y, -width * y * x * x};
}

// Timmes's helmeos interpolates dP_e/dD independently of the free energy to preserve
// isothermal compressibility when pairs dominate. See Timmes & Swesty (2000), ApJS 126, 501.
template<size_t DensityNodes, size_t TemperatureNodes>
double electronPressureDerivative(double electronDensity, double temperature, int densityCell,
        int temperatureCell, std::array<double, DensityNodes> const &densityGrid,
        std::array<double, TemperatureNodes> const &temperatureGrid) {
    static_assert(DensityNodes == kPressureStride * (kPressureDensities - 1) + 1,
            "free energy and pressure grids must have coincident density nodes");
    static_assert(TemperatureNodes == kPressureStride * (kPressureTemperatures - 1) + 1,
            "free energy and pressure grids must have coincident temperature nodes");
    int const i = densityCell / kPressureStride;
    int const j = temperatureCell / kPressureStride;
    auto const d = cubicWeights(electronDensity, densityGrid[kPressureStride * i],
            densityGrid[kPressureStride * (i + 1)]);
    auto const t = cubicWeights(temperature, temperatureGrid[kPressureStride * j],
            temperatureGrid[kPressureStride * (j + 1)]);
    auto const &p00 = kPressureDerivatives[j][i];
    auto const &p10 = kPressureDerivatives[j][i + 1];
    auto const &p01 = kPressureDerivatives[j + 1][i];
    auto const &p11 = kPressureDerivatives[j + 1][i + 1];
    return t.interpolate(
            d.interpolate(p00.value, p10.value, p00.densitySlope, p10.densitySlope),
            d.interpolate(p01.value, p11.value, p01.densitySlope, p11.densitySlope),
            d.interpolate(p00.temperatureSlope, p10.temperatureSlope, p00.mixedSlope, p10.mixedSlope),
            d.interpolate(p01.temperatureSlope, p11.temperatureSlope, p01.mixedSlope, p11.mixedSlope));
}

}  // namespace

helm_eos::helm_eos() {
	read_helm_table();
}

void helm_eos::read_helm_table() {
	int i, j;
	double tsav, dsav, dth, dt2, dti, dt2i, dt3i, dd, dd2, ddi;
	FILE *fp;
	fp = fopen("helmholtz.table.dat", "rt");
#ifdef OCTOTIGER_HELMHOLTZ_INSTALL_TABLE
    if (!fp) {
        fp = fopen(OCTOTIGER_HELMHOLTZ_INSTALL_TABLE, "rt");
    }
    if (!fp) {
        fp = fopen(OCTOTIGER_HELMHOLTZ_BUILD_TABLE, "rt");
    }
#endif
	if (fp == NULL) {
		printf("Unable to load helmholtz.table.dat\n");
		abort();
	}

// read the helmholtz free energy and its derivatives
	for (j = 0; j < JMAX; j++) {
		tsav = tlo + j * tstp;
		t[j] = pow(10.0, tsav);
		for (i = 0; i < IMAX; i++) {
			dsav = dlo + i * dstp;
			d[i] = pow(10.0, dsav);
			if (fscanf(fp, "%le %le %le %le %le %le %le %le %le\n", &f[i][j], &fd[i][j], &ft[i][j], &fdd[i][j], &ftt[i][j], &fdt[i][j], &fddt[i][j], &fdtt[i][j],
					&fddtt[i][j]) != 9) {
                fclose(fp);
                throw std::runtime_error("Incomplete Helmholtz free-energy table");
            }

			//		fddtt[i][j] = fddt[i][j] = fdtt[i][j] = 0.0;
		}
	}

	fclose(fp);

// construct the temperature and density deltas and their inverses
	for (j = 0; j < JMAX - 1; j++) {
		dth = t[j + 1] - t[j];
		dt2 = dth * dth;
		dti = 1.0 / dth;
		dt2i = 1.0 / dt2;
		dt3i = dt2i * dti;
		dt_sav[j] = dth;
		dt2_sav[j] = dt2;
		dti_sav[j] = dti;
		dt2i_sav[j] = dt2i;
		dt3i_sav[j] = dt3i;
	}
	for (i = 0; i < IMAX - 1; i++) {
		dd = d[i + 1] - d[i];
		dd2 = dd * dd;
		ddi = 1.0 / dd;
		dd_sav[i] = dd;
		dd2_sav[i] = dd2;
		ddi_sav[i] = ddi;
	}
}

void helm_eos::set_units(double g, double cm, double s) {
//	printf("Setting cgs units cm = %e g = %e s = %e K = %e\n", cm, g, s, K);
	stellar_eos::set_units(g, cm, s);
	densityToCgs_ = g / std::pow(cm, 3);
	erg_to_code = g * cm * cm / s / s;
	dyne_to_code = g * cm / s / s;
}

double helm_eos::pressureDensitySlope(double density, double temperature, double ionAbundance,
        double electronFraction, int densityCell, int temperatureCell) const {
    double const dpiondd = (helmholtz_detail::kAvogadro * ionAbundance)
            * (helmholtz_detail::kBoltzmann * temperature);
    double const dpepdd = std::max(electronFraction * electronPressureDerivative(
            density, temperature, densityCell, temperatureCell, d, t), 1.0e-30);
    double const dpgasdd = dpiondd + dpepdd;
    return dpgasdd;
}

void helm_eos::helmholtz_eos(eos_t *eos) {
    evaluate<ScalarLane>(*eos);
}

void helm_eos::compute_T(eos_t *eos) {
    using namespace helmholtz_detail;
    TemperatureBracket bracket{eos->e, kTemperatureFloor, t.back(), t.back() - kTemperatureFloor};
    eos->T = kTemperatureFloor;
    helmholtz_eos(eos);
    if (bracket.start(eos->T, eos->e, amu / kb, eos->abar, eos->zbar)) {
        return;
    }
    for (int iteration = 0; iteration < kMaximumIterations; ++iteration) {
        helmholtz_eos(eos);
        if (bracket.advance(eos->T, eos->e, eos->cv, t.back())) {
            return;
        }
    }
    throw std::runtime_error("Helmholtz temperature inversion failed to converge");
}

std::array<helm_eos::State, 4> helm_eos::states_from_energy(std::array<double, 4> const &rho,
        std::array<double, 4> const &internal, std::array<double, 4> const &abar,
        std::array<double, 4> const &zbar) {
#ifdef OCTOTIGER_HAVE_HELMHOLTZ_AVX2
    if (__builtin_cpu_supports("avx2")) {
        return statesFromEnergyAvx2(rho, internal, abar, zbar);
    }
#endif
    std::array<State, 4> result;
    for (size_t lane = 0; lane < result.size(); ++lane) {
        result[lane] = state_from_energy(rho[lane], internal[lane], abar[lane], zbar[lane]);
    }
    return result;
}

std::array<std::pair<double, double>, 4> helm_eos::pressure_and_soundspeed_batch(
        std::array<double, 4> const &rho, std::array<double, 4> const &internal,
        std::array<double, 4> const &abar, std::array<double, 4> const &zbar) {
    auto const states = states_from_energy(rho, internal, abar, zbar);
    std::array<std::pair<double, double>, 4> result;
    for (size_t lane = 0; lane < result.size(); ++lane) {
        result[lane] = {states[lane].pressure, states[lane].soundSpeed};
    }
    return result;
}
