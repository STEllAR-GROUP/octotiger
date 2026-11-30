"""Compare a 3-D Octo-Tiger shock profile with its planar Unitiger evolution."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from benchmark import CASES
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wd_equilibrium"))
from validate import SiloReader, block_geometry


def check(args):
    opts = dict(CASES["dilute_shock"], eos="HELMHOLTZ", hydro="on", radiation="off",
                hydro_host_kernel_type="LEGACY", hydro_device_kernel_type="OFF", max_level=1,
                min_level=1, unigrid="on", xscale=0.5, sod_theta=0, sod_phi=90, stop_step=2,
                n_species=1, atomic_mass=12, atomic_number=6, disable_diagnostics="on",
                disable_analytic="on", odt=1)
    env = dict(os.environ, HPX_USE_GUARD_PAGES="0")
    with (args.output / "octotiger.log").open("w") as log:
        subprocess.run([args.octotiger.resolve(), "--hpx:threads=1", "--hpx:use-process-mask", "--hpx:print-bind",
                        *(f"--{k}={v}" for k, v in opts.items())],
                       env=env, cwd=args.output, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    reader = SiloReader(args.silo_library)

    fields = ("rho", "sx", "egas", "T", "P")

    def slice_at(name):
        planes = {}
        times = set()
        max_momentum = np.zeros(3)
        for _, block in reader.iter_blocks(args.output / (name + ".silo.data/0.silo"),
                                           extra_fields=("T", "P")):
            times.add(block["time_s"])
            x = block_geometry(block)[2][:, 0]
            data = block["fields"]
            max_momentum = np.maximum(max_momentum, [np.max(abs(data[f])) for f in ("sx", "sy", "sz")])
            values = np.column_stack([data[f] for f in fields])
            for coord in np.unique(x):
                plane = values[x == coord]
                n, total, lo, hi = planes.get(coord, (0, 0., np.inf, -np.inf))
                planes[coord] = (n + len(plane), total + plane.sum(axis=0),
                                 np.minimum(lo, plane.min(axis=0)), np.maximum(hi, plane.max(axis=0)))
        if len(times) != 1:
            raise ValueError("inconsistent block times")
        if len(planes) != 16 or any(n != 16**2 for n, *_ in planes.values()):
            raise ValueError("expected a 16-cubed Cartesian mesh")
        positions = sorted(planes)
        ordered = [planes[x] for x in positions]
        means = np.array([total / n for n, total, _, _ in ordered])
        span = np.max([hi - lo for _, _, lo, hi in ordered], axis=0)
        return means, np.array(positions), times.pop(), span, max_momentum

    initial, x0, t0, _, initial_momentum = slice_at("X.0")
    final, x, t, span, max_momentum = slice_at("final")
    length = (x[-1] - x[0]) * 16 / 15
    if t0 != 0 or t <= 0 or not np.array_equal(x0, x) or np.any(initial_momentum):
        raise ValueError("incorrect initial conditions or output mesh")
    initial_rows = "".join(f"{rho:.17g} {energy:.17g} 0 0 1 0\n" for rho, _, energy, *_ in initial)
    result = subprocess.run([args.planar.resolve(), "HELMHOLTZ", "outflow", str(t / length),
                             "0.001", "0.1"], input=initial_rows, text=True, capture_output=True, env=env,
                            check=True)
    rows = list(csv.DictReader(io.StringIO(result.stdout[result.stdout.index("x,rho,"):])))
    planar = []
    for row in rows:
        rho, v, eint = (float(row[k]) for k in ("rho", "v", "eint"))
        planar.append((rho, rho * v, eint + 0.5 * rho * v**2, float(row["T"]), float(row["p"])))
    scale = np.max(abs(final), axis=0)
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("invalid 3-D profile scale")
    transverse = max_momentum[1:] / scale[1]
    error = np.max(abs(final - np.asarray(planar)), axis=0) / scale
    summary = dict(cgs_time_s=t, length_cm=length, fields=fields,
                   max_abs_sy_sz_over_peak_sx=transverse.tolist(),
                   max_scaled_error=error.tolist(), transverse_spread=(span / scale).tolist(),
                   planar_step_log=result.stderr.strip())
    print(json.dumps(summary, indent=2))
    (args.output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    # Allows the Silo output precision; transverse invariance and the cell profiles
    # are checked independently using the same initial conserved state.
    if not (np.all(np.isfinite(error) & (error < 1e-5)) and np.all(span / scale < 1e-5)
            and np.all(transverse < 1e-12)):
        raise SystemExit("3-D and planar evolution disagree")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("octotiger", type=Path)
    parser.add_argument("planar", type=Path)
    parser.add_argument("output", type=Path, nargs="?", help="new directory for retained snapshots")
    parser.add_argument("--silo-library", type=Path, help="Silo shared library")
    options = parser.parse_args()
    if options.output is None:
        with tempfile.TemporaryDirectory() as folder:
            options.output = Path(folder)
            check(options)
    else:
        options.output.mkdir(parents=True)
        check(options)
