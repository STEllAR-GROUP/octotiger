//  Copyright (c) 2019 AUTHORS
//
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef OCTOTIGER_UNITIGER_UTI1L_HPP_
#define OCTOTIGER_UNITIGER_UTI1L_HPP_

template<int NDIM, int NX>
std::array<int, NDIM> index_to_dims(int i) {
	std::array<int, NDIM> dims;
	for (int j = 0; j < NDIM; j++) {
		dims[NDIM - 1 - j] = i % NX;
		i /= NX;
	}
	return dims;
}

template<int a, int b>
static constexpr int int_pow() {
	int c = 1;
	for (int i = 0; i < b; i++) {
		c *= a;
	}
	return a;
}


template<class T>
static inline void make_monotone(T &ql, T q0, T &qr) {
	const T tmp1 = qr - ql;
	const T tmp2 = qr + ql;

	if (bool(qr < q0) != bool(q0 < ql)) {
		qr = ql = q0;
		return;
	}
	const T tmp3 = tmp1 * tmp1 / 6.0;
	const T tmp4 = tmp1 * (q0 - 0.5 * tmp2);
	constexpr auto eps = 1.0e-12;
	if (tmp4 > tmp3) {
		ql = (3.0 * q0 - 2.0 * qr);
	} else if (-tmp3 > tmp4) {
		qr = (3.0 * q0 - 2.0 * ql);
	}
}


static inline safe_real minmod(safe_real a, safe_real b) {
	return (std::copysign(0.5, a) + std::copysign(0.5, b)) * std::min(std::abs(a), std::abs(b));
}

static inline safe_real minmod_theta(safe_real a, safe_real b, safe_real c) {
	return minmod(c * minmod(a, b), 0.5 * (a + b));
}

// Contact steepening modifies the two traces of a single PPM parabola.
inline void steepen_ppm_contact(safe_real umm, safe_real um, safe_real u0,
		safe_real up, safe_real upp, safe_real pressure_jump, safe_real& qp, safe_real& qm) {
	const auto dif = up - um;
	const auto minimum = std::min(std::abs(up), std::abs(um));
	if (!(std::abs(dif) > pressure_jump * minimum &&
			minimum / std::max(std::abs(up), std::abs(um)) > 0.001)) return;
	const auto d2p = (1.0 / 6.0) * (upp + u0 - 2.0 * up);
	const auto d2m = (1.0 / 6.0) * (u0 + umm - 2.0 * um);
	if (!(d2p * d2m < 0.0 && std::abs(dif) > 0.01 * minimum)) return;
	const auto eta = std::max(0.0, std::min(20.0 * (-(d2p - d2m) / dif - 0.05), 1.0));
	if (eta > 0) {
		const auto ul = um + 0.5 * minmod_theta(u0 - um, um - umm, 2.0);
		const auto ur = up - 0.5 * minmod_theta(upp - up, up - u0, 2.0);
		qp += eta * (ur - qp);
		qm += eta * (ul - qm);
	}
}

#endif /* OCTOTIGER_UNITIGER_UTIL_HPP_ */
