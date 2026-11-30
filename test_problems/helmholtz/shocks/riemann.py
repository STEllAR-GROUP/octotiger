"""A left rarefaction, contact and right shock for an arbitrary material EOS in CGS."""

import contextlib
import functools
import json
import math
import os
import subprocess
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares


@dataclass(frozen=True)
class State:
    rho: float
    T: float
    p: float
    e: float  # specific internal energy, erg/g
    cv: float
    pT: float  # derivative at fixed mass density
    c: float
    eta: float  # electron degeneracy parameter
    pairs: float  # positrons per net electron


@contextlib.contextmanager
def timmes(reference_root):
    """Stream pure carbon states through the original Timmes Fortran executable."""
    keys = json.loads((reference_root / 'tests/reference_columns.json').read_text())
    environment = dict(os.environ, GFORTRAN_UNBUFFERED_PRECONNECTED='y')
    with subprocess.Popen(
        [reference_root / 'build/helmholtz_fortran_reference'], cwd=reference_root / 'data',
        env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as proc:
        @functools.lru_cache(maxsize=2048)
        def evaluate(rho, T):
            proc.stdin.write(f'{T:.17g} {rho:.17g} 12 6\n')
            proc.stdin.flush()
            row = dict(zip(keys, map(float, proc.stdout.readline().split()), strict=True))
            if row['eosfail']:
                raise ValueError(f'Timmes failed at rho={rho}, T={T}')
            p = row['pion_row'] + row['pele_row']
            e = row['eion_row'] + row['eele_row']
            cv = row['deiont_row'] + row['deept_row']
            pT = row['dpiont_row'] + row['dpept_row']
            pRho = row['dpiond_row'] + row['dpepd_row']
            c = math.sqrt(pRho + T * (pT / rho)**2 / cv)
            pairs = max(0.0, (row['xne_row'] / row['xnem_row'] - 1) / 2)
            return State(rho, T, p, e, cv, pT, c, row['etaele_row'], pairs)

        try:
            yield evaluate
        finally:
            proc.stdin.close()


def ideal(rho, T):
    """Fully ionized ideal carbon, gamma=5/3, used as an analytic solver control."""
    gas_constant = 8.31446261815324e7 * 7 / 12
    gamma = 5 / 3
    p = gas_constant * rho * T
    return State(rho, T, p, p / ((gamma - 1) * rho), gas_constant / (gamma - 1),
                 gas_constant * rho, math.sqrt(gamma * p / rho), 0, 0)


class Riemann:
    """Both initial velocities vanish and the initial pressure is higher on the left."""

    def __init__(self, eos, left, right):
        self.left, self.right = left, right

        def adiabat(log_p_ratio, fields):
            rho, T = np.exp(fields[:2])
            state = eos(rho, T)
            p = left.p * math.exp(log_p_ratio)
            dlogrho = p / (rho * state.c**2)
            dlogT = state.pT / (rho * state.cv) * dlogrho
            # The left acoustic characteristic obeys du = -dp/(rho*c).
            return [dlogrho, dlogT, -p / (rho * state.c * left.c)]

        fan = solve_ivp(adiabat, [0, math.log(right.p / left.p)],
                        [math.log(left.rho), math.log(left.T), 0], dense_output=True,
                        method='DOP853', rtol=2e-10, atol=1e-12)
        if not fan.success:
            raise RuntimeError(fan.message)

        def fan_state(log_p_ratio):
            log_rho, log_T, v_over_c = fan.sol(log_p_ratio)
            return eos(math.exp(log_rho), math.exp(log_T)), v_over_c * left.c

        def matching(log_ratios):
            p_ratio, rho_ratio, T_ratio = np.exp(log_ratios)
            p = right.p * p_ratio
            right_star = eos(right.rho * rho_ratio, right.T * T_ratio)
            invrho_jump = (1 - 1 / rho_ratio) / right.rho
            shock_u = math.sqrt((p - right.p) * invrho_jump)
            fan_u = fan.sol(math.log(p / left.p))[2] * left.c
            return [
                math.log(right_star.p / p),
                (right_star.e - right.e - 0.5 * (p + right.p) * invrho_jump)
                / (right.e + p * invrho_jump),
                (fan_u - shock_u) / left.c,
            ]

        log_pressure_jump = math.log(left.p / right.p)
        star = least_squares(matching, [0.5 * log_pressure_jump, math.log(2), math.log(2)],
                             bounds=([0, 0, 0], [log_pressure_jump, math.log(100),
                                                  math.log(1e12 / right.T)]),
                             ftol=1e-13, gtol=1e-13, xtol=1e-13)
        if not star.success or max(abs(star.fun)) > 2e-8:
            raise RuntimeError(f'Riemann matching failed, residuals {star.fun}')
        p_ratio, rho_ratio, T_ratio = np.exp(star.x)
        self.p = p_ratio * right.p
        self.right_star = eos(right.rho * rho_ratio, right.T * T_ratio)
        self.log_p_left_star = math.log(self.p / left.p)
        self.left_star, self.u = fan_state(self.log_p_left_star)
        self.head = -left.c
        self.tail = self.u - self.left_star.c
        self.speed = self.u / (1 - right.rho / self.right_star.rho)
        self.final_time = 0.38 / max(abs(self.head), self.speed)
        self.fan_state = fan_state
        self.residual = max(abs(star.fun))
        if not self.head < self.tail < self.u < self.speed:
            raise ValueError('Expected left rarefaction and right shock')

    def sample(self, xi):
        if xi < self.head:
            state, u = self.left, 0
        elif xi < self.tail:
            def characteristic(log_p_ratio):
                fan_state, fan_v = self.fan_state(log_p_ratio)
                return fan_v - fan_state.c - xi

            # DOP853 interpolates log(rho) and log(T). The EOS computes c.
            if characteristic(0) * characteristic(self.log_p_left_star) < 0:
                state, u = self.fan_state(brentq(characteristic, self.log_p_left_star, 0))
            else:
                # A wave edge can coincide with a sample to roundoff.
                state, u = self.fan_state(0 if xi - self.head < self.tail - xi
                                          else self.log_p_left_star)
        elif xi < self.u:
            state, u = self.left_star, self.u
        elif xi < self.speed:
            state, u = self.right_star, self.u
        else:
            state, u = self.right, 0
        return state.rho, u, state.p
