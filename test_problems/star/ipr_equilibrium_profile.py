# Copyright (c) 2026 AUTHORS. Distributed under the Boost Software License, Version 1.0.
"""Compare the registered IPR star with a stationary n=4.1 Lane-Emden model.

Write 16 volume-weighted shell means to stdout and relative L1 errors to stderr.
Only leaf cells centered inside the truncation radius of 50 code units contribute.
Sample the equilibrium at the same centers. Use the configured density floor for
the target and its unfloored polytropic pressure and internal energy. The output
internal energy is egas minus kinetic energy. Its floor applies only when
reconstructing the output pressure.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wd_equilibrium"))
from validate import SiloReader, block_geometry, snapshot_paths


# star.ini gives the composition and stellar parameters. G = 1 in code units.
INDEX = 4.1
ALPHA = 3.024
CENTRAL_DENSITY = 0.025
RADIUS = 50.0
DENSITY_FLOOR = 1.7e-14
ENERGY_FLOOR = 3.28e-14
POLYTROPIC_K = 4 * math.pi * ALPHA**2 * CENTRAL_DENSITY**(1 - 1 / INDEX) / (INDEX + 1)
MU = 2.13 / (1 + 1.38)
GAS_CONSTANT = 1.380658e-16 / (1.6733e-24 * MU)  # erg/(g K)
HEAT_CAPACITY = GAS_CONSTANT / (5 / 3 - 1)
RADIATION_CONSTANT = 4 * 5.67051e-5 / 2.99792458e10  # erg/(cm^3 K^4)
SHELLS = 16
FIELDS = ("density", "internal_energy", "pressure")
FIELD_UNITS = ("g_cm3", "erg_cm3", "dyn_cm2")


def regular_lane_emden():
    """Integrate theta'' + 2 theta'/xi = -theta^n from the regular central series."""
    def derivative(xi, state):
        theta, slope = state
        return np.array([slope, -2 * slope / xi - max(theta, 0.0)**INDEX])

    step = 0.001
    xi = np.arange(0, RADIUS / ALPHA + 2 * step, step)
    theta = np.empty_like(xi)
    theta[0] = 1.0
    theta[1] = 1 - step**2 / 6 + INDEX * step**4 / 120
    state = np.array([theta[1], -step / 3 + INDEX * step**3 / 30])
    for i in range(1, len(xi) - 1):
        k1 = derivative(xi[i], state)
        k2 = derivative(xi[i] + step / 2, state + step * k1 / 2)
        k3 = derivative(xi[i] + step / 2, state + step * k2 / 2)
        k4 = derivative(xi[i] + step, state + step * k3)
        state += step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        theta[i + 1] = state[0]
    return xi, theta


def temperature(density, target, gas_coefficient, radiation_coefficient):
    """Invert target = gas_coefficient * rho * T + radiation_coefficient * T^4."""
    linear = gas_coefficient * density
    high = np.minimum(target / linear, (target / radiation_coefficient)**0.25)
    low = np.zeros_like(high)
    for _ in range(55):
        mid = (low + high) / 2
        above = linear * mid + radiation_coefficient * mid**4 >= target
        low = np.where(above, low, mid)
        high = np.where(above, mid, high)
    return (low + high) / 2


def equilibrium_fields(radius, model, density_unit, pressure_unit):
    theta = np.interp(radius / ALPHA, *model)
    code_density = np.maximum(CENTRAL_DENSITY * theta**INDEX, DENSITY_FLOOR)
    density = code_density * density_unit
    pressure = POLYTROPIC_K * code_density**(1 + 1 / INDEX) * pressure_unit
    temp = temperature(density, pressure, GAS_CONSTANT, RADIATION_CONSTANT / 3)
    energy = HEAT_CAPACITY * density * temp + RADIATION_CONSTANT * temp**4
    return density, energy, pressure


def measured_fields(fields, inside, energy_floor):
    density = fields["rho"][inside]
    kinetic = sum(fields[key][inside]**2 for key in ("sx", "sy", "sz")) / (2 * density)
    energy = fields["egas"][inside] - kinetic
    temp = temperature(density, np.maximum(energy, energy_floor), HEAT_CAPACITY, RADIATION_CONSTANT)
    pressure = GAS_CONSTANT * density * temp + RADIATION_CONSTANT / 3 * temp**4
    return density, energy, pressure


def shell_profile(reader, checkpoints):
    model = regular_lane_emden()
    geometry = {}
    volumes = np.zeros(SHELLS)
    radii = np.zeros(SHELLS)
    cells = np.zeros(SHELLS, dtype=int)
    integrals = {"equilibrium": np.zeros((len(FIELDS), SHELLS))}
    times = {}
    for phase, checkpoint in checkpoints.items():
        master, data = snapshot_paths(checkpoint)
        units = tuple(reader.scalar(master, key) for key in ("code_to_cm", "code_to_g", "code_to_s"))
        blocks = reader.snapshot(data)
        if phase == "initial":
            initial_units = units
        elif units != initial_units or blocks.keys() != geometry.keys():
            raise ValueError(f"Physical units or AMR leaves differ in {checkpoint}")
        leaf_times = {block["time_s"] for block in blocks.values()}
        if len(leaf_times) != 1:
            raise ValueError(f"Inconsistent leaf times in {checkpoint}")
        times[phase] = leaf_times.pop()
        length, mass, time = units
        pressure_unit = mass / (length * time**2)
        integrals[phase] = np.zeros((len(FIELDS), SHELLS))
        for name, block in blocks.items():
            if phase == "initial":
                _, volume, xyz = block_geometry(block)
                radius = np.linalg.norm(xyz, axis=1) / length
                inside = radius < RADIUS
                radius = radius[inside]
                bins = np.floor(radius * SHELLS / RADIUS).astype(int)
                geometry[name] = block["axes"], inside, volume, bins
                counts = np.bincount(bins, minlength=SHELLS)
                cells += counts
                volumes += volume * counts
                radii += volume * np.bincount(bins, weights=radius / RADIUS, minlength=SHELLS)
                reference = equilibrium_fields(radius, model, mass / length**3, pressure_unit)
                for total, field in zip(integrals["equilibrium"], reference):
                    total += volume * np.bincount(bins, weights=field, minlength=SHELLS)
            else:
                axes, inside, volume, bins = geometry[name]
                if any(not np.array_equal(a, b) for a, b in zip(axes, block["axes"])):
                    raise ValueError(f"Leaf coordinates differ in {checkpoint} at {name}")
            if bins.size:
                fields = measured_fields(block["fields"], inside, ENERGY_FLOOR * pressure_unit)
                for total, field in zip(integrals[phase], fields):
                    total += volume * np.bincount(bins, weights=field, minlength=SHELLS)
        del blocks

    if times["initial"] != 0 or times["before"] <= 0 or times["before"] != times["after"]:
        raise ValueError(f"Expected t=0 and two equal positive final times in seconds, got {times}")
    if np.any(cells == 0):
        raise ValueError("At least one radial shell contains no leaf-cell centers")
    return cells, volumes, radii / volumes, integrals, times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path, help="common initial Silo checkpoint")
    parser.add_argument("before", type=Path, help="matched final checkpoint with the previous flux")
    parser.add_argument("after", type=Path, help="matched final checkpoint with the shared potential")
    parser.add_argument("--silo-library", type=Path, help="path to the shared Silo library")
    args = parser.parse_args()
    checkpoints = {"initial": args.initial, "before": args.before, "after": args.after}
    cells, volumes, radii, totals, times = shell_profile(SiloReader(args.silo_library), checkpoints)

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["r_min_over_R", "r_max_over_R", "r_mean_over_R", "cells", "volume_cm3",
                     *(f"{field}_{phase}_{unit}" for phase in totals
                       for field, unit in zip(FIELDS, FIELD_UNITS))])
    for i in range(SHELLS):
        writer.writerow([i / SHELLS, (i + 1) / SHELLS, radii[i], cells[i], volumes[i],
                         *(v[i] / volumes[i] for profile in totals.values() for v in profile)])
    target = totals["equilibrium"]
    errors = {}
    for phase in checkpoints:
        # Each integral is V_shell * mean. Apply the absolute value before summing shells.
        l1 = np.abs(totals[phase] - target).sum(axis=1) / target.sum(axis=1)
        errors[phase] = dict(zip(FIELDS, l1))
    print(json.dumps({"time_s": times, "shell_relative_L1": errors}, indent=2, allow_nan=False),
          file=sys.stderr)


if __name__ == "__main__":
    main()
