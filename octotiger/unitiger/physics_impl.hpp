/*
 * physics_impl.hpp
 *
 *  Created on: Sep 30, 2019
 *      Author: dmarce1
 */

//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
#ifndef OCTOTIGER_UNITIGER_PHYSICS_HPP12443_
#define OCTOTIGER_UNITIGER_PHYSICS_HPP12443_

#include "octotiger/unitiger/safe_real.hpp"
#include "octotiger/unitiger/eos_thermo.hpp"
#include "octotiger/test_problems/blast.hpp"
#include "octotiger/test_problems/exact_sod.hpp"
#include "octotiger/profiler.hpp"

#include <stdexcept>

template<int NDIM>
int physics<NDIM>::field_count() {
	return nf_;
}

template<int NDIM>
safe_real physics<NDIM>::deg_pres(safe_real x) {
	safe_real p;
	if (x < 0.001) {
		p = 1.6 * A_ * std::pow(x, 5);
	} else {
		p = A_ * (x * (2 * x * x - 3) * std::sqrt(x * x + 1) + 3 * asinh(x));
	}
	return p;
}

template<int NDIM>
safe_real physics<NDIM>::pres_IPR(safe_real t, const safe_real a0, const safe_real a1, const safe_real a2, int &iter_num, const safe_real tol, const int max_iter) {
//	printf("%i : %e + %e * %e + %e * %e^4 = %e\n", iter_num, a0, a1, t, a2, t, pres_IPR_ft(t, a0, a1, a2)); 
	if (std::abs(pres_IPR_ft(t, a0, a1, a2)) < tol) {
		return t;
	}
	if (iter_num > max_iter) {
		std::cout << "Exceeded number of Iteration in Newton-Rahpson method! aborting\n";
		std::cout << "Maximum number of iteration " << max_iter << ". Current iteration find: " << a0 << "+" << a1 << "*" << t << "+" << a2 << "*" << t << "^4=" << pres_IPR_ft(t, a0, a1, a2) << "\n";
		abort();
	}
	iter_num++;
	return pres_IPR(t - pres_IPR_ft(t, a0, a1, a2) / pres_IPR_dft(t, a0, a1, a2), a0, a1, a2, iter_num, tol, max_iter);
}

template<int NDIM>
safe_real physics<NDIM>::pres_IPR_ft(safe_real t, const safe_real a0, const safe_real a1, const safe_real a2) {
        return (-a0 + a1 * t + a2 * t * t * t * t);
}

template<int NDIM>
safe_real physics<NDIM>::pres_IPR_dft(safe_real t, const safe_real a0, const safe_real a1, const safe_real a2) {
        return (a1 + 4 * a2 * t * t * t);
}

template<int NDIM>
safe_real physics<NDIM>::get_mu_average(const std::vector<safe_real> &u) {
	safe_real mu_avg_inv = 0.0;
        for (int s = 0; s < n_species_; s++) {
                mu_avg_inv += (u[spc_i + s] / u[rho_i]) / mu_[s];
//		printf("mu %i = %e, X %i = %e\n", s+1, mu_[s], s+1, u[spc_i + s] / u[rho_i]);
        }
        return INVERSE(mu_avg_inv);
}

template<int NDIM>
void physics<NDIM>::to_prim_legacy(const std::vector<safe_real> &u, safe_real &p, safe_real &v, safe_real &cs, int dim) {
    const auto rho = u[rho_i];
    const auto rhoinv = INVERSE(rho);
    double hdeg = 0.0, pdeg = 0.0, edeg = 0.0, dpdeg_drho = 0.0;
    if (A_ != 0.0) {
        const auto x = std::pow(rho / B_, 1.0 / 3.0);
        hdeg = 8.0 * A_ / B_ * (std::sqrt(x * x + 1.0) - 1.0);
        pdeg = deg_pres(x);
        if (x > 0.001) {
            edeg = rho * hdeg - pdeg;
        } else {
            edeg = 2.4 * A_ * std::pow(x, 5);
        }
        dpdeg_drho = 8.0 / 3.0 * A_ / B_ * x * x / std::sqrt(x * x + 1.0);
    }
    safe_real ek = 0.0;
    for (int dim = 0; dim < NDIM; dim++) {
        ek += pow(u[sx_i + dim], 2) * rhoinv * safe_real(0.5);
    }
    auto ein = u[egas_i] - ek - edeg;
    safe_real z;
    if (IPR_RC_ != 0.0) {
        ein = std::max(IPR_eint_floor, ein);
        int it_num = 0;
        const auto mu_avg = get_mu_average(u); // get mu by specie weight fractions

        const auto t0 = mu_avg * ein * (fgamma_ - 1.0) / (IPR_IC_ * rho); // the first guess assumes only thermal pressure
        auto t = pres_IPR(t0, 1.0, IPR_IC_ * rho / (mu_avg * ein * (fgamma_ - 1.0)), IPR_RC_ / ein, it_num, IPR_NR_tol, IPR_NR_maxiter);
        p = IPR_IC_ * rho * t / mu_avg + IPR_RC_ * t * t * t * t / 3.0;

        if (IPR_test) {
            const auto t2 = pres_IPR(t0, 1.0, IPR_IC_ * rho / (mu_avg * p ), IPR_RC_ / 3.0 / p, it_num, IPR_NR_tol, IPR_NR_maxiter);
            const auto ein2 = IPR_IC_ * rho * t / (fgamma_ - 1.0) / mu_avg + IPR_RC_ * t * t * t * t;
            if (std::abs(ein2 - ein) > IPR_NR_tol) {
                printf("problem in eos: %e\n", ein - ein2);
            }
        }

        const auto pinv = INVERSE(p);
        const auto beta = IPR_IC_ * rho * t / mu_avg * pinv; //  pgas / p
        safe_real gamma1;
        if (beta <= 0.001) {
            gamma1 = 4.0/3.0 + beta / 6.0;
        } else {
            const auto alpha = INVERSE(beta); // dln(rho)/dln(P) at constant T
            const auto delta = (4.0 - 3.0 * beta) * alpha;  // -dln(rho)/dln(T) at constant P
            const auto invden = INVERSE(fgamma_ / (fgamma_ -1) + 4.0 * (1.0 - beta) * (4.0 + beta) * alpha * alpha);
            const auto nab_ad = (1.0 + (1.0 - beta) * (4.0 + beta) * alpha * alpha) * invden; // dln(T)/dln(P) at constant entropy
            gamma1 = INVERSE(alpha - delta * nab_ad); // dln(P)/dln(rho) at constant entropy
        }
        z = p * gamma1 * rhoinv;
        if( z < 0.0 ) {
            printf( "%e %e %e %e %e %e %e %e %e\n", p, rhoinv, gamma1, t, ein, beta, mu_avg, ek, edeg);
        }
    } else { // WD or ideal eos
        if (ein <= de_switch_1 * u[egas_i]) {
            ein = POWER(u[tau_i], fgamma_);
        }
        const double dp_drho = dpdeg_drho + (fgamma_ - 1.0) * ein * rhoinv;
        const double dp_deps = (fgamma_ - 1.0) * rho;
        auto const pthermal = (fgamma_ - 1.0) * ein;
        p = pthermal + pdeg;
        z = pthermal * rhoinv * rhoinv * dp_deps + dp_drho;
        if( z < 0.0 ) {
            printf( "%e %e %e %e %e %e %e %e %e\n", p, rhoinv, dpdeg_drho, dp_deps, ein, dp_drho, u[tau_i], ek, edeg);
        }
    }
    v = u[sx_i + dim] * rhoinv;
    cs = SQRT(z);
}

template<int NDIM>
void physics<NDIM>::to_prim(const std::vector<safe_real>& u, safe_real& p, safe_real& v,
        safe_real& cs, int dim) {
    if (legacy_eos_arithmetic) {
        to_prim_legacy(u,p,v,cs,dim);
        return;
    }
    const double rho=u[rho_i], inv_rho=1./rho;
    double kinetic=0.;
    for (int d=0; d<NDIM; ++d) kinetic+=u[sx_i+d]*u[sx_i+d]*inv_rho*0.5;
    const double internal=u[egas_i]-kinetic;
    v=u[sx_i+dim]*inv_rho;
    if (A_==0. && IPR_RC_==0.) {
        const double thermal=internal<=de_switch_1*u[egas_i] ? POWER(u[tau_i],fgamma_) : internal;
        p=(fgamma_-1.)*thermal;
        // Preserve the legacy ideal-gas arithmetic order for reference runs.
        cs=SQRT(p*inv_rho*inv_rho*((fgamma_-1.)*rho)+(fgamma_-1.)*thermal*inv_rho);
        return;
    }
    using phys=physics<NDIM>;
    const double q=unitiger_eos::gas_coefficient<phys>(u,u.size());
    const auto eos=unitiger_eos::recover<phys>(rho,internal,u[egas_i],u[tau_i],q);
    p=eos.p;
    cs=SQRT(eos.sound2);
    if (IPR_test && IPR_RC_!=0.) {
        double check, c2;
        if (!unitiger_eos::from_pressure<phys>(rho,p,q,check,c2)
                || std::abs(check-std::max(internal,IPR_eint_floor))>IPR_NR_tol*std::max(1.,std::abs(check)))
            throw std::domain_error("IPR pressure-to-energy self-test failed");
    }
}

template<int NDIM>
template<int INX>
void physics<NDIM>::physical_flux(const std::vector<safe_real> &U, std::vector<safe_real> &F, int dim, safe_real &am, safe_real &ap,
		std::array<safe_real, NDIM> &x, std::array<safe_real, NDIM> &vg) {
	static const cell_geometry<NDIM, INX> geo;
	static constexpr auto levi_civita = geo.levi_civita();
	safe_real p, v, v0, c;
	to_prim(U, p, v0, c, dim);
	v = v0 - vg[dim];
	am = v - c;
	ap = v + c;
#pragma ivdep
	for (int f = 0; f < nf_; f++) {
		F[f] = v * U[f];
	}
	F[sx_i + dim] += p;
	F[egas_i] += v0 * p;
	for (int n = 0; n < geo.NANGMOM; n++) {
#pragma ivdep
		for (int m = 0; m < NDIM; m++) {
			F[lx_i + n] += levi_civita[n][m][dim] * x[m] * p;
		}
	}
}

template<int NDIM>
template<int INX, int BW>
void physics<NDIM>::post_process(hydro::state_type &U, const hydro::x_type &X, safe_real dx) {
	static const cell_geometry<NDIM, INX, BW> geo;
	constexpr
	auto dir = geo.direction();
	const auto &is = geo.get_indexes(geo.H_BW, geo.NDIR / 2);
	for (auto i : is) {
        if (legacy_eos_arithmetic) {
            double hdeg = 0.0, pdeg = 0.0, edeg = 0.0;
            if (A_ != 0.0) {
                const auto x = std::pow(U[rho_i][i] / B_, 1.0 / 3.0);
                hdeg = 8.0 * A_ / B_ * (std::sqrt(x * x + 1.0) - 1.0);
                pdeg = deg_pres(x);
                edeg = U[rho_i][i] * hdeg - pdeg;
            }

            safe_real ek = 0.0;
            for (int dim = 0; dim < NDIM; dim++) {
                ek += U[sx_i + dim][i] * U[sx_i + dim][i];
            }
            ek *= 0.5 * INVERSE(U[rho_i][i]);
            auto egas_max = U[egas_i][i];
            for (int d = 0; d < geo.NDIR; d++) {
                egas_max = std::max(egas_max, U[egas_i][i + dir[d]]);
            }
            safe_real ein = U[egas_i][i] - ek - edeg;
            if (IPR_RC_ != 0.0) {
                ein = std::max(IPR_eint_floor, ein);
                safe_real mu_avg_inv = 0.0, rho =0.0;
                for (int s = 0; s < n_species_; s++) {
                    mu_avg_inv += U[spc_i + s][i] / mu_[s];
                    rho += U[spc_i + s][i];
                }
                const auto mu_avg = rho * INVERSE(mu_avg_inv); // get mu by specie weight fractions
                const auto t0 = mu_avg * ein * (fgamma_ - 1.0) / (IPR_IC_ * rho); // the first guess assumes only thermal pressure
                int it_num = 0;
                U[tau_i][i] = pres_IPR(t0, 1.0, IPR_IC_ * rho / (mu_avg * ein * (fgamma_ - 1.0)), IPR_RC_ / ein, it_num, IPR_NR_tol, IPR_NR_maxiter);
            } else if (ein > de_switch_2 * egas_max) {
                U[tau_i][i] = POWER(ein, 1.0 / fgamma_);
            }
        } else if (IPR_RC_!=0.) {
            U[tau_i][i]=unitiger_eos::cell_temperature<NDIM,physics<NDIM>>(
                [&](int f){ return U[f][i]; });
            if (!std::isfinite(U[tau_i][i]))
                throw std::domain_error("Invalid IPR energy or composition after hydro step");
        } else {
            const double cold=A_!=0. ? unitiger_eos::cold_curve<physics<NDIM>>(U[rho_i][i]).e : 0.;
            double momentum2=0.;
            for (int d=0; d<NDIM; ++d) momentum2+=U[sx_i+d][i]*U[sx_i+d][i];
            const double ein=U[egas_i][i]-momentum2*(0.5*INVERSE(U[rho_i][i]))-cold;
            double max_energy=U[egas_i][i];
            for (int d=0; d<geo.NDIR; ++d)
                max_energy=std::max(max_energy,U[egas_i][i+dir[d]]);
            if (ein>de_switch_2*max_energy && ein>0.) U[tau_i][i]=POWER(ein,1./fgamma_);
        }
		if (rho_sink_radius_ > 0.0) {
			double r = 0.0;
			for (int dim = 0; dim < NDIM; dim++) {
				r += X[dim][i] * X[dim][i];
			}
			r = std::sqrt(r);
			if (r < rho_sink_radius_) {
				for (int s = 0; s < n_species_; s++) {
					U[spc_i + s][i] = rho_sink_floor_ / n_species_;
				}
				U[rho_i][i] = rho_sink_floor_;
				U[tau_i][i] = std::pow(rho_sink_floor_, 1.0 / fgamma_);
				U[egas_i][i] = rho_sink_floor_;
				for (int dim = 0; dim < NDIM; dim++) {
					U[sx_i + dim][i] = 0.0;
				}

			}
		}
	}
}

template<int NDIM>
template<int INX, class Flux>
void physics<NDIM>::source(hydro::state_type &dudt, const hydro::state_type &U, const Flux &, const hydro::x_type &X, safe_real omega,
		safe_real dx) {
	static const cell_geometry<NDIM, INX> geo;
	if (omega == 0.0 && GM_ == 0.0) {
		return;
	}
	for (const auto i : geo.get_indexes(geo.H_BW, geo.NDIR / 2)) {
		if HOST_CONSTEXPR (NDIM == 3) {
			dudt[lx_i][i] += U[ly_i][i] * omega;
			dudt[ly_i][i] -= U[lx_i][i] * omega;
		}
		if HOST_CONSTEXPR (NDIM >= 2) {
			dudt[sx_i][i] += U[sy_i][i] * omega;
			dudt[sy_i][i] -= U[sx_i][i] * omega;
		}
		if (GM_ == 0.0) {
			continue;
		}
		safe_real r2 = 0.0;
		for (int dim = 0; dim < NDIM; ++dim) {
			r2 += X[dim][i] * X[dim][i];
		}
		if (r2 > 0.0) {
			const auto rho = U[rho_i][i];
			const auto active_density = std::max(rho - 1.0e-5, 0.0);
			const auto force = GM_ * active_density / (r2 * std::sqrt(r2));
			for (int dim = 0; dim < NDIM; ++dim) {
				const auto f = sx_i + dim;
				const auto momentum_source = X[dim][i] * force;
				dudt[f][i] -= momentum_source;
				dudt[egas_i][i] -= U[f][i] / rho * momentum_source;
			}
		}
	}

}

/*** Reconstruct uses this - GPUize****/

template<int NDIM>
template<int INX>
hydro::state_type const &physics<NDIM>::pre_recon(hydro::state_type const &U, hydro::x_type const &X, safe_real omega) {
	PROFILE();
	static const cell_geometry<NDIM, INX> geo;
	static thread_local hydro::state_type V;
	V = U;
	for (int j = 0; j < geo.H_NX_X; j++) {
		for (int k = 0; k < geo.H_NX_Y; k++) {
#pragma ivdep
			for (int l = 0; l < geo.H_NX_Z; l++) {
				const int i = geo.to_index(j, k, l);
				const auto rho = V[rho_i][i];
				const auto rhoinv = 1.0 / rho;
				for (int dim = 0; dim < NDIM; dim++) {
					auto &s = V[sx_i + dim][i];
					V[egas_i][i] -= 0.5 * s * s * rhoinv;
					s *= rhoinv;
				}
				for (int si = 0; si < n_species_; si++) {
					V[spc_i + si][i] *= rhoinv;
				}
				V[pot_i][i] *= rhoinv;
			}
		}
	}
	for (int n = 0; n < geo.NANGMOM; n++) {
		for (int j = 0; j < geo.H_NX_X; j++) {
			for (int k = 0; k < geo.H_NX_Y; k++) {
#pragma ivdep
				for (int l = 0; l < geo.H_NX_Z; l++) {
					const int i = geo.to_index(j, k, l);
					const auto rho = V[rho_i][i];
					const auto rhoinv = 1.0 / rho;
					V[lx_i + n][i] *= rhoinv;
				}
			}
		}
		static constexpr auto levi_civita = geo.levi_civita();
		for (int m = 0; m < NDIM; m++) {
			for (int q = 0; q < NDIM; q++) {
				const auto lc = levi_civita[n][m][q];
				if (lc != 0) {
					for (int j = 0; j < geo.H_NX_X; j++) {
						for (int k = 0; k < geo.H_NX_Y; k++) {
#pragma ivdep
							for (int l = 0; l < geo.H_NX_Z; l++) {
								const int i = geo.to_index(j, k, l);
								V[lx_i + n][i] -= lc * X[m][i] * V[sx_i + q][i];
							}
						}
					}
				}
			}
		}
	}
	if (NDIM >= 2) {
		for (int j = 0; j < geo.H_NX_X; j++) {
			for (int k = 0; k < geo.H_NX_Y; k++) {
#pragma ivdep
				for (int l = 0; l < geo.H_NX_Z; l++) {
					const int i = geo.to_index(j, k, l);
					V[sx_i][i] += omega * X[1][i];
					V[sy_i][i] -= omega * X[0][i];
				}
			}
		}
	}
	return V;
}

template<int NDIM>
void physics<NDIM>::set_degenerate_eos(safe_real a, safe_real b) {
	A_ = a;
	B_ = b;
}

template<int NDIM>
void physics<NDIM>::set_ideal_plus_rad_eos(safe_real ideal_coeff, safe_real rad_coeff, safe_real NR_tol, int NR_maxiter, bool eos_test, safe_real min_eint) {
        IPR_IC_ = ideal_coeff;
        IPR_RC_ = rad_coeff;
	IPR_NR_tol = NR_tol;
	IPR_NR_maxiter = NR_maxiter;
	IPR_test = eos_test;
	IPR_eint_floor = min_eint;
}


template<int NDIM>
void physics<NDIM>::set_dual_energy_switches(safe_real one, safe_real two) {
	de_switch_1 = one;
	de_switch_2 = two;
}

template<int NDIM>
void physics<NDIM>::set_fgamma(safe_real fg) {
	fgamma_ = fg;
}

template<int NDIM>
void physics<NDIM>::set_mu(std::vector<safe_real> atomic_mass, std::vector<safe_real> atomic_number) {
//	std::vector<safe_real> mu_temp(n_species_);
	mu_.resize(n_species_);
        for (int i = 0; i < n_species_; i++) {
                mu_[i] = atomic_mass[i] / (atomic_number[i] + 1.);
//		printf("A = %e, Z = %e, mu %i = %e\n", atomic_mass[i], atomic_number[i], i+1, mu_[i]);
	}
//	mu_ = mu_temp;
}

template<int NDIM>
template<int INX>
const std::vector<std::vector<safe_real>>& physics<NDIM>::find_contact_discs(const hydro::state_type &U) {
	PROFILE();
	static const cell_geometry<NDIM, INX> geo;
	auto dir = geo.direction();
	static thread_local std::vector<std::vector<safe_real>> disc(geo.NDIR / 2, std::vector<double>(geo.H_N3));
	static thread_local std::vector<safe_real> P(geo.H_N3);
	for (int j = 0; j < geo.H_NX_XM2; j++) {
		for (int k = 0; k < geo.H_NX_YM2; k++) {
#pragma ivdep
			for (int l = 0; l < geo.H_NX_ZM2; l++) {
				const int i = geo.to_index(j + 1, k + 1, l + 1);
				const auto rho = U[rho_i][i];
				const auto rhoinv = 1.0 / U[rho_i][i];
				double hdeg = 0.0, pdeg = 0.0, edeg = 0.0;
				if (A_ != 0.0) {
					const auto x = std::pow(rho / B_, 1.0 / 3.0);
					hdeg = 8.0 * A_ / B_ * (std::sqrt(x * x + 1.0) - 1.0);
					pdeg = deg_pres(x);
					edeg = rho * hdeg - pdeg;
				}
				safe_real ek = 0.0;
				for (int dim = 0; dim < NDIM; dim++) {
					ek += pow(U[sx_i + dim][i], 2) * rhoinv * safe_real(0.5);
				}
				auto ein = U[egas_i][i] - ek - edeg;
				if (ein < de_switch_1 * U[egas_i][i]) {
					//	printf( "%e\n", U[tau_i][i]);
					ein = pow(U[tau_i][i], fgamma_);
				}
				P[i] = (fgamma_ - 1.0) * ein + pdeg;
			}
		}
	}
	for (int d = 0; d < geo.NDIR / 2; d++) {
		const auto di = dir[d];
		for (int j = 0; j < geo.H_NX_XM4; j++) {
			for (int k = 0; k < geo.H_NX_YM4; k++) {
#pragma ivdep
				for (int l = 0; l < geo.H_NX_ZM4; l++) {
					constexpr auto K0 = 0.1;
					const int i = geo.to_index(j + 2, k + 2, l + 2);
					const auto P_r = P[i + di];
					const auto P_l = P[i - di];
					const auto tmp1 = fgamma_ * K0;
					const auto tmp2 = std::abs(P_r - P_l) / std::min(std::abs(P_r), std::abs(P_l));
					disc[d][i] = tmp2 / tmp1;
				}
			}
		}
	}
	return disc;
}
/*** Reconstruct uses this - GPUize****/

template<int NDIM>
template<int INX>
void physics<NDIM>::post_recon(std::vector<std::vector<std::vector<safe_real>>> &Q, hydro::x_type const &X, safe_real omega) {
	PROFILE();
	static const cell_geometry<NDIM, INX> geo;
	const auto dx = X[0][geo.H_DNX] - X[0][0];
	const auto xloc = geo.xloc();
	static constexpr auto levi_civita = geo.levi_civita();
	auto dir = geo.direction();

	for (int d = 0; d < geo.NDIR; d++) {
		if (d != geo.NDIR / 2) {
			if (NDIM >= 2) {
				for (int j = 0; j < geo.H_NX_XM4; j++) {
					for (int k = 0; k < geo.H_NX_YM4; k++) {
#pragma ivdep
						for (int l = 0; l < geo.H_NX_ZM4; l++) {
							const int i = geo.to_index(j + 2, k + 2, l + 2);
							Q[sx_i][d][i] -= omega * (X[1][i] + 0.5 * xloc[d][1] * dx);
							Q[sy_i][d][i] += omega * (X[0][i] + 0.5 * xloc[d][0] * dx);
						}
					}
				}
			}

			for (int n = 0; n < geo.NANGMOM; n++) {
				for (int q = 0; q < NDIM; q++) {
					for (int m = 0; m < NDIM; m++) {
						const auto lc = levi_civita[n][m][q];
						if (lc != 0) {
							for (int j = 0; j < geo.H_NX_XM4; j++) {
								for (int k = 0; k < geo.H_NX_YM4; k++) {
#pragma ivdep
									for (int l = 0; l < geo.H_NX_ZM4; l++) {
										const int i = geo.to_index(j + 2, k + 2, l + 2);
										const auto rho = Q[rho_i][d][i];
										Q[lx_i + n][d][i] += lc * (X[m][i] + 0.5 * xloc[d][m] * dx) * Q[sx_i + q][d][i];
									}
								}
							}
						}
					}
				}
				for (int j = 0; j < geo.H_NX_XM4; j++) {
					for (int k = 0; k < geo.H_NX_YM4; k++) {
#pragma ivdep
						for (int l = 0; l < geo.H_NX_ZM4; l++) {
							const int i = geo.to_index(j + 2, k + 2, l + 2);
							const auto rho = Q[rho_i][d][i];
							Q[lx_i + n][d][i] *= rho;
						}
					}
				}
			}
			for (int dim = 0; dim < NDIM; dim++) {
				for (int j = 0; j < geo.H_NX_XM4; j++) {
					for (int k = 0; k < geo.H_NX_YM4; k++) {
#pragma ivdep
						for (int l = 0; l < geo.H_NX_ZM4; l++) {
							const int i = geo.to_index(j + 2, k + 2, l + 2);
							const auto rho = Q[rho_i][d][i];
							auto &v = Q[sx_i + dim][d][i];
							Q[egas_i][d][i] += 0.5 * v * v * rho;
							v *= rho;
						}
					}
				}
			}
			for (int j = 0; j < geo.H_NX_XM4; j++) {
				for (int k = 0; k < geo.H_NX_YM4; k++) {
#pragma ivdep
					for (int l = 0; l < geo.H_NX_ZM4; l++) {
						const int i = geo.to_index(j + 2, k + 2, l + 2);
						const auto rho = Q[rho_i][d][i];
						Q[pot_i][d][i] *= rho;
					}
				}
			}
			for (int j = 0; j < geo.H_NX_XM4; j++) {
				for (int k = 0; k < geo.H_NX_YM4; k++) {
#pragma ivdep
					for (int l = 0; l < geo.H_NX_ZM4; l++) {
						const int i = geo.to_index(j + 2, k + 2, l + 2);
						const auto rho = Q[rho_i][d][i];
						safe_real w = 0.0;
						for (int si = 0; si < n_species_; si++) {
							w += Q[spc_i + si][d][i];
							Q[spc_i + si][d][i] *= rho;
						}
						if (w <= 0.0) {
							printf("NO SPECIES %i\n", i);
							abort();
						}
						w = 1.0 / w;
						for (int si = 0; si < n_species_; si++) {
							Q[spc_i + si][d][i] *= w;
						}
					}
				}
			}
		}
	}

}

template<int NDIM>
template<int INX>
void physics<NDIM>::analytic_solution(test_type test, hydro::state_type &U, const hydro::x_type &X, safe_real time) {
	static const cell_geometry<NDIM, INX> geo;
	static safe_real rmax = 0.0;
	static std::once_flag one;

	std::call_once(one, [&X]() {
		for (int i = 0; i < geo.H_N3; i++) {
			safe_real r = 0.0;
			for (int dim = 0; dim < NDIM; dim++) {
				r += X[dim][i] * X[dim][i];
			}
			r = sqrt(r);
			rmax = std::max(r, rmax);
		}
		rmax *= 2.0;
	});

	for (int f = 0; f < nf_; f++) {
		for (auto &u : U[f]) {
			u = 0.0;
		}
	}

	for (int i = 0; i < geo.H_N3; i++) {
		safe_real r = 0.0;
		safe_real rsum = 0.0;
		for (int dim = 0; dim < NDIM; dim++) {
			r += X[dim][i] * X[dim][i];
			rsum += X[dim][i];
		}
		r = sqrt(r);
		double den = 0, vel = 0, pre = 0;

		if (test == BLAST) {
#if defined(OCTOTIGER_HAVE_BLAST_TEST)
			sedov::solution(time + 7e-4, r, rmax, den, vel, pre, NDIM);
			for (int dim = 0; dim < NDIM; dim++) {
				U[sx_i + dim][i] = den * vel * X[dim][i] / r;
			}
#else
			std::cout << "ERROR! Octo-Tiger was not compiled with BLAST test support!" << std::endl;
			exit(EXIT_FAILURE);
#endif
		} else if (test == SOD) {
			sod_state_t sod_state;
			exact_sod(&sod_state, &sod_init, rsum / std::sqrt(NDIM), time, 1.0 / INX);
			den = sod_state.rho;
			vel = sod_state.v;
			for (int dim = 0; dim < NDIM; dim++) {
				U[sx_i + dim][i] = den * vel / std::sqrt(NDIM);
			}
		} else if (test == CONTACT) {
			pre = 1.0;
			vel = 10.0;
			den = 1.0 + 1.0e-6 * sin(2.0 * M_PI * (X[0][i] - vel * time));
		} else if (test == KEPLER) {
			vel = 1.0 / std::sqrt(r);
			pre = 1.0e-6;
			if (r > 0.25 && r < 0.75) {
				den = 1.0;
			} else {
				den = 1.0e-6;
			}
			U[sx_i][i] = -den * vel * X[1][i] / r;
			U[sy_i][i] = +den * vel * X[0][i] / r;
		}

		U[rho_i][i] = den;
		U[tau_i][i] = pow(pre / (fgamma_ - 1.0), 1.0 / fgamma_);
		U[egas_i][i] = pre / (fgamma_ - 1.0) + 0.5 * den * vel * vel;
		U[spc_i][i] = den;
	}
}

template<int NDIM>
void physics<NDIM>::set_n_species(int n) {
	n_species_ = n;
}

template<int NDIM>
void physics<NDIM>::update_n_field() {
	// nf_ = (4 + NDIM + (NDIM == 1 ? 0 : std::pow(3, NDIM - 2))) + n_species_;
	// ;
  nf_ = (4 + NDIM + (NDIM == 1 ? 0 : (NDIM == 3 ? 3 : (NDIM == 2 ? 1 : 0)) )) + n_species_;
}

template<int NDIM>
template<int INX>
std::vector<typename hydro_computer<NDIM, INX, physics<NDIM>>::bc_type> physics<NDIM>::initialize(physics<NDIM>::test_type t, hydro::state_type &U,
		hydro::x_type &X) {
	static const cell_geometry<NDIM, INX> geo;

	using computer = hydro_computer<NDIM, INX, physics<NDIM>>;
	if HOST_CONSTEXPR (NDIM == 1) {
		if (t == KEPLER || t == KH) {
			throw std::invalid_argument("Kepler and Kelvin-Helmholtz tests require at least two dimensions");
		}
	}
	const bool periodic = t == KH || t == CONTACT;
	std::vector<typename computer::bc_type> bc(2 * NDIM, periodic ? computer::PERIODIC : computer::OUTFLOW);
	rho_sink_radius_ = t == KEPLER ? 0.05 : 0.0;
	rho_sink_floor_ = t == KEPLER ? 1.0e-10 : 0.0;
	set_central_force(t == KEPLER ? 1.0 : 0.0);

	X.resize(NDIM);
	for (auto &coordinate : X) {
		coordinate.clear();
		coordinate.reserve(geo.H_N3);
	}
	U.resize(nf_);
	for (auto &field : U) {
		field.clear();
		field.reserve(geo.H_N3);
	}

	const safe_real dx = 1.0 / INX;
	const safe_real xhalf = (0.5 - 0.5 * dx) / 2.0;
	for (int i = 0; i < geo.H_N3; ++i) {
		const auto cell = index_to_dims<NDIM, geo.H_NX>(i);
		std::array<safe_real, NDIM> x;
		safe_real xsum = 0.0, r2 = 0.0;
		for (int dim = 0; dim < NDIM; ++dim) {
			x[dim] = (cell[dim] - geo.H_BW + 0.5) * dx - 0.5;
			X[dim].push_back(x[dim]);
			xsum += x[dim];
			r2 += x[dim] * x[dim];
		}
		safe_real rho, p;
		std::array<safe_real, NDIM> velocity{};
		int species = 0;
		switch (t) {
		case CONTACT:
			p = 1.0;
			velocity[0] = 10.0;
			rho = 1.0 + 1.0e-6 * sin(2.0 * M_PI * x[0]);
			break;
		case SOD:
			rho = xsum < -xhalf / 2.0 ? 1.0 : 0.125;
			p = xsum < -xhalf / 2.0 ? 1.0 : 0.1;
			species = (xsum >= -xhalf) + (xsum >= 0.0) + (xsum >= xhalf);
			break;
		case BLAST: {
#if defined(OCTOTIGER_HAVE_BLAST_TEST)
			const auto r = std::sqrt(r2);
			double v;
			sedov::solution(7e-4, r, std::sqrt(3) + 5.0 * dx, rho, v, p, NDIM);
			p = std::max((fgamma_ - 1.0) * 1.0e-20, p);
			if (r > 0.0) {
				for (int dim = 0; dim < NDIM; ++dim) {
					velocity[dim] = v * x[dim] / r;
				}
			}
			break;
#else
			std::cerr << "Unitiger requires BLAST test support for this problem.\n";
			std::exit(EXIT_FAILURE);
#endif
		}
		case KH:
			p = 1.0;
			rho = (x[1] < 0.0 ? 1.0 : 2.0) + (rand() + 0.5) / RAND_MAX * 1.0e-3;
			velocity[0] = x[1] < 0.0 ? -0.5 : 0.5;
			break;
		case KEPLER: {
			const auto r = std::sqrt(r2);
			p = 1.0e-12;
			rho = r > 0.1 && r < 0.4 ? 1.0 : 1.0e-10;
			if (r > 0.0) {
				const auto angular_velocity = std::pow(r, -1.5);
				velocity[0] = -x[1] * angular_velocity;
				velocity[1] = x[0] * angular_velocity;
			}
			break;
		}
		}
		U[rho_i].push_back(rho);
		const auto internal_energy = p / (fgamma_ - 1.0);
		auto energy = internal_energy;
		for (int dim = 0; dim < NDIM; ++dim) {
			U[sx_i + dim].push_back(rho * velocity[dim]);
			energy += 0.5 * rho * velocity[dim] * velocity[dim];
		}
		U[egas_i].push_back(energy);
		U[tau_i].push_back(std::pow(internal_energy, 1.0 / fgamma_));
		U[pot_i].push_back(0.0);
		static constexpr auto levi_civita = geo.levi_civita();
		for (int n = 0; n < geo.NANGMOM; ++n) {
			safe_real angular_momentum = 0.0;
			for (int m = 0; m < NDIM; ++m) {
				for (int l = 0; l < NDIM; ++l) {
					angular_momentum += levi_civita[n][m][l] * x[m] * U[sx_i + l][i];
				}
			}
			U[lx_i + n].push_back(angular_momentum);
		}
		for (int s = 0; s < n_species_; ++s) {
			U[spc_i + s].push_back(s == species ? rho : 0.0);
		}
	}

	return bc;
}

template<int NDIM>
template<int INX>
void physics<NDIM>::enforce_outflow(hydro::state_type &U, int dim, int dir) {
	static const cell_geometry<NDIM, INX> geo;
	int lb, ub;
	if (dir == 1) {
		lb = geo.H_NX - geo.H_BW;
		ub = geo.H_NX;
	} else {
		lb = 0;
		ub = geo.H_BW;
	}
	for (int j = 0; j < geo.H_NX_Y; j++) {
		for (int k = 0; k < geo.H_NX_Z; k++) {
			for (int l = lb; l < ub; l++) {
				int i;
				if (dim == 0) {
					i = geo.to_index(l, j, k);
				} else if (dim == 1) {
					i = geo.to_index(j, l, k);
				} else if (dim == 2) {
					i = geo.to_index(j, k, l);
				}
				auto &momentum = U[sx_i + dim][i];
				if (dir * momentum < 0.0) {
					// Removing inward motion must leave the gas pressure unchanged.
					const auto rho = U[rho_i][i];
					if (rho > 0.0) {
						U[egas_i][i] -= 0.5 * momentum * momentum / rho;
					}
					momentum = 0.0;
				}
			}
		}
	}
}

#endif /* OCTOTIGER_UNITIGER_PHYSICS_IMPL_HPP_ */
