"""Run and check converging OctoTiger shock tubes against independent Riemann profiles."""

import argparse
import csv
import io
import math
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from riemann import Riemann, ideal, timmes


# Each state is (mass density in g/cm^3, temperature in K), pure carbon and at rest.
CASES = {
    'ideal_sod': ((1, 1e7), (0.125, 8e6)),
    'classical': ((1, 1e7), (0.125, 8e6)),
    'degeneracy': ((1e5, 7e8), (1e4, 1e7)),
    'pairs': ((2e4, 2e9), (1e4, 6e8)),
}


def analytic_ideal_check(solution):
    # Closed-form pressure wave curves for a gamma-law left fan and right shock.
    L, R, gamma = solution.left, solution.right, 5 / 3

    def waves(p):
        fan = (2 * L.c / (gamma - 1)) * ((p / L.p)**((gamma - 1) / (2 * gamma)) - 1)
        shock = (p - R.p) * (2 / (R.rho * ((gamma + 1) * p + (gamma - 1) * R.p)))**0.5
        return fan + shock

    p = brentq(waves, R.p, L.p)
    speed = R.c * (((gamma + 1) * (p / R.p) + gamma - 1) / (2 * gamma))**0.5
    if abs(solution.p / p - 1) > 1e-8 or abs(solution.speed / speed - 1) > 1e-8:
        raise RuntimeError('General-EOS Riemann solver failed closed-form ideal-gas control')


def run_case(driver, solution, eos, n, output):
    x = (np.arange(n) + 0.5) / n - 0.5
    data = []
    for pos in x:
        state = solution.left if pos < 0 else solution.right
        data.append(f'{state.rho:.17g} {state.rho * state.e:.17g} 0 0 1 0\n')
    run = subprocess.run([driver, eos, 'outflow', f'{solution.final_time:.17g}', '0.001', '0.1'],
                         input=''.join(data), capture_output=True, text=True)
    output.with_suffix('.log').write_text(run.stderr)
    if run.returncode:
        raise RuntimeError(f'{driver} exited with {run.returncode}, see {output.with_suffix(".log")}')
    csv_text = run.stdout[run.stdout.index('x,rho,'):]
    output.with_suffix('.csv').write_text(csv_text)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    cols = {key: np.array([float(row[key]) for row in rows]) for key in ('x', 'rho', 'v', 'p')}
    if len(rows) != n or not np.allclose(x, cols['x'], atol=1e-12, rtol=0):
        raise RuntimeError(f'Unexpected mesh from {driver}')
    if not all(np.isfinite(a).all() for a in cols.values()):
        raise RuntimeError(f'Nonfinite shock results in {output}')
    line, = (line for line in run.stderr.splitlines() if line.startswith('steps='))
    counts = dict(token.split('=') for token in line.split())
    if not math.isclose(float(counts['time']), solution.final_time, rel_tol=1e-12):
        raise RuntimeError('Driver stop time differs from exact solution')
    measurements = metrics(x, cols, solution)
    measurements.update(steps=int(counts['steps']), evolution_seconds=float(counts['wall']),
                        fallback_faces=int(counts['fallback']), face_states=int(counts['face_states']))
    return measurements


def metrics(x, cols, solution):
    t = solution.final_time
    dx = x[1] - x[0]
    shock = solution.speed * t
    contact = solution.u * t
    tail = solution.tail * t
    head = solution.head * t
    # Pressure has a single falling jump between the postshock region and the right state.
    midpoint = (solution.right.p + solution.p) / 2
    candidates = np.where((x[:-1] > (contact + shock) / 2 - dx)
                          & (cols['p'][:-1] >= midpoint) & (cols['p'][1:] < midpoint))[0]
    if not len(candidates):
        raise RuntimeError('Missing pressure half-height crossing for shock')
    i = candidates[np.argmin(abs(x[candidates] - shock))]
    measured = x[i] + dx * (cols['p'][i] - midpoint) / (cols['p'][i] - cols['p'][i + 1])
    exact = np.asarray([solution.sample(pos / t) for pos in x])
    fan = (x > head) & (x < tail)
    middle = (x > contact + 0.25 * (shock - contact)) & (x < shock - 0.25 * (shock - contact))
    if not np.any(fan) or not np.any(middle):
        raise ValueError('Mesh too coarse to resolve fan or shocked plateau')
    return dict(
        cells=len(x), shock_position_cm=measured, shock_speed_relative=abs(measured / shock - 1),
        shock_offset_cells=(measured - shock) / dx,
        plateau_p_relative=abs(np.median(cols['p'][middle]) / solution.p - 1),
        plateau_rho_relative=abs(np.median(cols['rho'][middle]) / solution.right_star.rho - 1),
        plateau_u_relative=abs(np.median(cols['v'][middle]) / solution.u - 1),
        density_L1=float(np.mean(abs(cols['rho'] - exact[:, 0])) / solution.left.rho),
        pressure_L1=float(np.mean(abs(cols['p'] - exact[:, 2])) / (solution.left.p - solution.right.p)),
        fan_density_L1=float(np.mean(abs(cols['rho'][fan] - exact[fan, 0]))
                             / (solution.left.rho - solution.left_star.rho)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timmes-root', type=Path, required=True)
    parser.add_argument('--driver', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cells', type=int, nargs='+', default=[128, 256, 512])
    parser.add_argument('--cases', choices=CASES, nargs='+', default=list(CASES))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    failed = []
    with timmes(args.timmes_root.resolve()) as fortran_eos:
        for name in args.cases:
            eos = ideal if name == 'ideal_sod' else fortran_eos
            solution = Riemann(eos, *(eos(*s) for s in CASES[name]))
            if name == 'ideal_sod':
                analytic_ideal_check(solution)
            if name == 'degeneracy' and not solution.right.eta > 1 > solution.right_star.eta:
                raise RuntimeError('Shock did not traverse electron degeneracy')
            if name == 'pairs' and not (solution.right.pairs < 1e-4 and solution.right_star.pairs > 0.1):
                raise RuntimeError('Shock did not traverse pair creation')
            result = {label: vars(getattr(solution, label)) for label in
                      ['left', 'right', 'left_star', 'right_star']}
            result.update(pressure=solution.p, velocity=solution.u, shock_speed=solution.speed,
                          head=solution.head, tail=solution.tail, final_time=solution.final_time,
                          matching_residual=solution.residual)
            if args.driver:
                rows = []
                for n in sorted(set(args.cells)):
                    row = run_case(args.driver.resolve(), solution,
                                   'IDEAL' if name == 'ideal_sod' else 'HELMHOLTZ',
                                   n, args.output / f'{name}-{n}')
                    rows.append(row)
                    print(name, row, flush=True)
                result['runs'] = rows
                finest = rows[-1]
                result['checks'] = {
                    'shock_within_two_cells': bool(abs(finest['shock_offset_cells']) < 2),
                    'plateau_within_three_percent': bool(max(finest[k] for k in
                            ('plateau_p_relative', 'plateau_rho_relative', 'plateau_u_relative')) < 0.03),
                }
                if len(rows) > 1:
                    for key in ('density_L1', 'pressure_L1', 'fan_density_L1'):
                        result['checks'][f'decreasing_{key}'] = bool(rows[-1][key] < rows[0][key])
                if not all(result['checks'].values()):
                    failed.append(name)
            results[name] = result
            (args.output / 'solutions.json').write_text(json.dumps(results, indent=2, default=float)
                                                        + '\n')
    if failed:
        raise SystemExit(f'Failed shock checks: {", ".join(failed)}')


if __name__ == '__main__':
    main()
