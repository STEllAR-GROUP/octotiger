# Copyright (c) 2026 AUTHORS. Distributed under the Boost Software License, Version 1.0.
"""Measure the internal-energy drift of paired Helmholtz white-dwarf checkpoints."""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

import numpy as np


def shell_totals(cells, log_energy, shells):
    """Add initial-mass-weighted absolute and signed errors to spherical shells."""
    radius, volume, rho0, u0, rho_old, u_old, rho_new, u_new = cells
    mass = rho0 * volume
    index = np.floor(radius * 20).astype(int)
    log_e0 = log_energy(np.log(rho0))
    e0 = np.exp(log_e0)
    columns = [mass]
    for rho, u in ((rho_old, u_old), (rho_new, u_new)):
        # expm1 retains precision for the small adiabatic energy change.
        adiabatic_change = e0 * np.expm1(log_energy(np.log(rho)) - log_e0)
        residual = (u - u0) - adiabatic_change
        columns.extend((mass * abs(residual), mass * residual))
    for i in np.unique(index):
        select = index == i
        shells[i] += [np.count_nonzero(select), *(np.sum(col[select]) for col in columns)]


def write_profile(stream, shells):
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(['r_min_over_Req', 'r_max_over_Req', 'cells', 'mass_g',
                     'mean_abs_before_erg_g', 'mean_signed_before_erg_g',
                     'mean_abs_after_erg_g', 'mean_signed_after_erg_g'])
    for i, (cells, mass, *energies) in sorted(shells.items()):
        writer.writerow([i / 20, (i + 1) / 20, int(cells), mass,
                         *(value / mass for value in energies)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('helmholtz_checkout', type=Path, help='Octo-Tiger Helmholtz model checkout')
    parser.add_argument('material', type=Path, help='material.npz from the stellar model generator')
    parser.add_argument('model', type=Path, help='stellar model.json')
    parser.add_argument('initial', type=Path, help='common initial Silo checkpoint')
    parser.add_argument('previous', type=Path, help='final checkpoint with the previous flux')
    parser.add_argument('corrected', type=Path, help='final checkpoint with the shared potential')
    parser.add_argument('--silo-library', type=Path)
    args = parser.parse_args()
    test_problems = args.helmholtz_checkout / 'test_problems'
    sys.path.insert(0, str(test_problems / 'wd_equilibrium'))
    sys.path.insert(0, str(test_problems / 'helmholtz/stars'))
    from model import Adiabat
    from validate import SiloReader, block_geometry, snapshot_paths

    model = json.loads(args.model.read_text())
    with np.load(args.material) as grid:
        log_energy = Adiabat(grid, model['central_rho_cgs']).energy
    reader = SiloReader(args.silo_library)
    streams = [reader.iter_blocks(snapshot_paths(path)[1])
               for path in (args.initial, args.previous, args.corrected)]
    shells = defaultdict(lambda: np.zeros(6))
    times = None
    for blocks in zip_longest(*streams):
        if any(block is None for block in blocks):
            raise ValueError('Checkpoints have different leaf counts')
        if len({key for key, _ in blocks}) != 1:
            raise ValueError('Checkpoints have different leaf IDs')
        leaf_times = tuple(block['time_s'] for _, block in blocks)
        if times is None:
            if leaf_times[0] != 0 or not all(0 < t < math.inf for t in leaf_times[1:]):
                raise ValueError(f'Expected a zero initial time and positive finite final times, got {leaf_times}')
            times = leaf_times
        elif leaf_times != times:
            raise ValueError(f'Inconsistent checkpoint times at leaf {blocks[0][0]}: {leaf_times}, expected {times}')
        initial = blocks[0][1]
        if any(not np.array_equal(axis, ref) for _, block in blocks[1:]
               for axis, ref in zip(block['axes'], initial['axes'])):
            raise ValueError('Checkpoints have different cell coordinates')
        _, volume, xyz = block_geometry(initial)
        select = initial['fields']['rho'] > model['floor_envelope_rho_cgs']
        radius = np.linalg.norm(xyz[select], axis=1) / model['R_eq_cm']
        cells = [radius, volume]
        for _, block in blocks:
            f = block['fields']
            rho = f['rho'][select]
            kinetic = 0.5 * sum((f[name][select] / rho)**2 for name in ('sx', 'sy', 'sz'))
            cells.extend((rho, f['egas'][select] / rho - kinetic))
        shell_totals(cells, log_energy, shells)
    if not shells:
        raise ValueError('No cells above the model envelope density')
    write_profile(sys.stdout, shells)
    print(json.dumps({'time_s': dict(zip(('initial', 'previous', 'corrected'), times))}), file=sys.stderr)


if __name__ == '__main__':
    main()
