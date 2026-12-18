# Copyright (c) 2026 AUTHORS. Distributed under the Boost Software License, Version 1.0.
"""Compare gas and thermal energy inside the cold one-solar-mass equilibrium star.

Write 25 volume-weighted spherical shell means (erg/cm^3) to standard output.
Report the cellwise integral of absolute raw thermal energy and the integral of
EOS-effective thermal energy (erg) to standard error. The equilibrium has zero heat.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from validate import SiloReader, block_geometry, degenerate_thermodynamics, snapshot_paths


N_SHELLS = 25


def shell_profile(checkpoints, reader):
    edges = np.arange(N_SHELLS + 1) / N_SHELLS
    volumes = np.zeros(N_SHELLS)
    radii = np.zeros(N_SHELLS)
    cells = np.zeros(N_SHELLS, dtype=int)
    geometry = {}
    means = {}
    diagnostics = {}
    times = []
    for phase, checkpoint in zip(("initial", "before", "after"), checkpoints):
        master, data = snapshot_paths(checkpoint)
        units = tuple(reader.scalar(master, key) for key in ("code_to_cm", "code_to_g", "code_to_s"))
        blocks = reader.snapshot(data)
        if phase == "initial":
            initial_units = units
        elif units != initial_units or blocks.keys() != geometry.keys():
            raise ValueError("Physical units or leaf inventories differ between checkpoints")
        block_times = {block["time_s"] for block in blocks.values()}
        if len(block_times) != 1:
            raise ValueError(f"Inconsistent leaf times in {checkpoint}")
        times.append(block_times.pop())
        totals = np.zeros((4, N_SHELLS))
        for name, block in sorted(blocks.items()):
            if phase == "initial":
                _, volume, xyz = block_geometry(block)
                r = np.linalg.norm(xyz, axis=1) / units[0]
                select = r < 1
                bins = np.searchsorted(edges, r[select], side="right") - 1
                geometry[name] = (block["axes"], volume, select, bins)
                count = np.bincount(bins, minlength=N_SHELLS)
                cells += count
                volumes += volume * count
                radii += volume * np.bincount(bins, weights=r[select], minlength=N_SHELLS)
            else:
                axes, volume, select, bins = geometry[name]
                if any(not np.array_equal(a, b) for a, b in zip(axes, block["axes"])):
                    raise ValueError(f"Leaf coordinates differ in {name} of {checkpoint}")
            if bins.size == 0:
                continue
            f = block["fields"]
            rho = f["rho"][select]
            gas = f["egas"][select]
            kinetic = 0.5 * sum(f[mom][select]**2 for mom in ("sx", "sy", "sz")) / rho
            cold = degenerate_thermodynamics(rho)[1]
            raw = gas - kinetic - cold
            # Same dual-energy switch and gamma as validate.effective_thermodynamics.
            effective = np.where(raw <= 0.001 * gas, f["tau"][select]**(5.0 / 3.0), raw)
            for total, field in zip(totals, (gas, raw, effective, abs(raw))):
                total += volume * np.bincount(bins, weights=field, minlength=N_SHELLS)
        del blocks
        if np.any(volumes == 0):
            raise ValueError("At least one radial shell contains no leaf-cell centers")
        means[phase] = totals / volumes
        diagnostics[phase] = {"time_s": times[-1], "absolute_raw_thermal_erg": totals[3].sum(),
                              "effective_thermal_erg": totals[2].sum()}
    if times[0] != 0 or times[1] <= 0 or times[1] != times[2]:
        raise ValueError(f"Expected t=0 and two equal positive final times in seconds, got {times}")
    return edges, radii / volumes, cells, volumes, means, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path, help="common t=0 Silo checkpoint")
    parser.add_argument("before", type=Path, help="final checkpoint with the previous potential flux")
    parser.add_argument("after", type=Path, help="final checkpoint with the shared potential flux")
    parser.add_argument("--silo-library", type=Path)
    args = parser.parse_args()
    edges, radii, cells, volumes, means, totals = shell_profile(
        (args.initial, args.before, args.after), SiloReader(args.silo_library))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    fields = ("gas", "raw_thermal", "effective_thermal", "absolute_raw_thermal")
    writer.writerow(["r_min_over_R", "r_max_over_R", "r_mean_over_R", "cells", "volume_cm3",
                     *(f"{name}_{phase}_erg_cm3" for phase in means for name in fields)])
    for i in range(N_SHELLS):
        writer.writerow([edges[i], edges[i + 1], radii[i], cells[i], volumes[i],
                         *(value for profile in means.values() for value in profile[:, i])])
    print(json.dumps(totals, indent=2, allow_nan=False), file=sys.stderr)


if __name__ == "__main__":
    main()
