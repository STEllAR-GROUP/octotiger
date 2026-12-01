#!/usr/bin/env python3
"""Run a manufactured-solution refinement study with real Octo-Tiger AMR blocks."""
# Distributed under the Boost Software License, Version 1.0.
import argparse
from datetime import datetime
import itertools
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time

FIELDS = ("density", "momentum", "momentum_x", "momentum_y", "momentum_z", "gas_energy")
REGIONS = ("global", "interface_strip", "interface_coarse", "interface_fine")


def validate(data, level, graded, order):
    if data["time"] != 1 or data["target_time"] != 1 or data["steps"] <= 0:
        raise ValueError("Run did not reach t=1")
    top = level + int(graded)
    if (data["reconstruct"], data["time_integrator"].lower(), data["riemann"]) != (f"weno{order}", f"rk{order}", "hllc"):
        raise ValueError("Run used a different numerical method")
    if (data["min_leaf_level"], data["max_leaf_level"]) != (level, top):
        raise ValueError("Expected adjacent coarse and fine leaf levels")
    nblocks = 2**level
    counts = data["leaf_counts"]
    expected = {str(level): nblocks**3 // 2, str(top): 4*nblocks**3} if graded else {str(level): nblocks**3}
    if counts != expected:
        raise ValueError(f"Unexpected coarse/fine leaf counts {counts}")
    faces = nblocks**2 if graded else 0
    if data["coarse_interface_faces"] != faces or data["fine_interface_faces"] != 4*faces:
        raise ValueError("Expected both sides of the planar coarse/fine interface")
    dx = 1 / (data["block_size"] * nblocks)
    volumes = {"global": 1, "interface_coarse": dx, "interface_fine": dx/2, "interface_strip": dx}
    for name, volume in volumes.items():
        region = data["regions"][name]
        if not graded and name != "global":
            if region is not None:
                raise ValueError("Uniform mesh reported a coarse/fine interface")
            continue
        if not math.isclose(region["volume"], volume, rel_tol=1e-12) or region["cells"] <= 0:
            raise ValueError(f"Unexpected {name} volume or cell count")
        for field in FIELDS:
            for key in ("absolute", "relative"):
                norms = region[field][key]
                if len(norms) != 3 or not all(math.isfinite(v) and v >= 0 for v in norms):
                    raise ValueError(f"Invalid norms for {name} {field} {key}")
    if not (data["min_density"] > 0 and data["min_internal_energy"] > 0):
        raise ValueError("Nonpositive cell density or internal energy")


def print_case(out, data, previous, label, seconds):
    l = data["min_leaf_level"]
    n = data["block_size"] * 2**l
    spacing = f"1/{n} coarse, 1/{2*n} fine" if data["max_leaf_level"] != l else f"1/{n} uniform"
    print(f"\n{label}    spacing {spacing}", file=out)
    print(f"Git {data['revision']}    {data['steps']} steps    t={data['time']:.17g}    "
          f"{seconds:.3f} s process wall time    leaf blocks {data['leaf_counts']}", file=out)
    print(f"Minimum density {data['min_density']:.9g}    minimum internal energy {data['min_internal_energy']:.9g}", file=out)
    for region_name in REGIONS:
        region = data["regions"][region_name]
        if region is None:
            continue
        print(f"\n{region_name}    volume {region['volume']:.9g}    {region['cells']} sampled cells", file=out)
        for family in ("absolute", "relative"):
            print(f"  {family:<12s} {'L1':>13} {'L2':>13} {'Linf':>13} {'p(L1)':>8} {'p(L2)':>8} {'p(Linf)':>8}", file=out)
            for field in FIELDS:
                norms = region[field][family]
                orders = ["-"] * 3
                if previous:
                    h_ratio = 2**(l - previous["min_leaf_level"])
                    old = previous["regions"][region_name][field][family]
                    orders = [f"{math.log(a/b)/math.log(h_ratio):.3f}" if a > 0 and b > 0 else "-" for a, b in zip(old, norms)]
                print(f"  {field:<12s}" + "".join(f" {v:13.6e}" for v in norms)
                      + "".join(f" {v:>8}" for v in orders), file=out)
    out.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("octotiger", type=Path)
    parser.add_argument("--levels", nargs="+", type=int, default=[1, 2], help="coarse octree levels; each fine level is L+1")
    parser.add_argument("--orders", nargs="+", type=int, choices=range(1, 5), default=[3],
                        help="matched WENO / SSPRK orders")
    parser.add_argument("--threads", type=int, default=1, help="HPX worker threads per run")
    parser.add_argument("--with-uniform", action="store_true", help="also run uniform controls at each coarse level")
    parser.add_argument("--output-dir", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.levels != sorted(set(args.levels)) or len(args.levels) < 2 or args.levels[0] < 1:
        parser.error("--levels needs at least two increasing positive coarse levels")
    if args.threads < 1 or len(set(args.orders)) != len(args.orders):
        parser.error("use a positive thread count and distinct method orders")
    binary = args.octotiger.resolve(strict=True)
    start = datetime.now().astimezone()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"octotiger-amr-mms-{start:%Y-%m-%d_%H%M%S}"
    index = 0
    while True:
        name = stem if index == 0 else f"{stem}-{index}"
        work = args.output_dir / name
        try:
            work.mkdir()
            break
        except FileExistsError:
            index += 1
    report = work.with_suffix(".txt")
    print(f"Writing {report.resolve()}", flush=True)
    with report.open("x", encoding="utf-8") as out:
        print(f"Octo-Tiger 3D manufactured-solution AMR convergence\n{start.isoformat(timespec='seconds')}", file=out)
        print(f"Host {platform.node()}   HPX workers {args.threads}   "
              f"allowed logical CPUs {sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else 'unknown'}", file=out)
        print("Fixed half-domain refined at x=0. Block interiors remain the same size on both levels.", file=out)
        print("Filtered 4-D Fourier profile, seed 519, exact cell averages at each RK stage and physical boundary.", file=out)
        print("Ideal gas, full-Davis HLLC, gas-only energy, base CFL 1/6; RK4 full-step CFL 1.", file=out)
        print("Absolute L1 is a volume-weighted mean and L2 is RMS. Linf is the largest cell error.", file=out)
        print("Relative errors divide by the matching exact norm. Momentum is the Euclidean vector error.", file=out)
        print("The combined interface strip is one fine-cell width on each side, with overlap-volume weighting.", file=out)
        print("The adjacent directory contains each run's numerical results in JSON. Re-running the driver also writes the solver logs.", file=out, flush=True)
        grids = (True, False) if args.with_uniform else (True,)
        for order, graded in itertools.product(args.orders, grids):
            previous = None
            for level in args.levels:
                mesh = "graded" if graded else "uniform"
                label = f"weno{order}-rk{order}-{mesh}-L{level}"
                case = work / label
                case.mkdir()
                command = [str(binary), "--problem=amr_mms", "--xscale=0.5", "--gravity=off",
                           "--disable_output=on", "--disable_diagnostics=on", "--disable_analytic=off",
                           "--stop_time=1", "--odt=2", "--cfl=0.16666666666666666",
                           f"--reconstruct=weno{order}", f"--time_integrator=rk{order}", "--hydro_riemann=hllc",
                           f"--min_level={level}", f"--max_level={level + int(graded)}", f"--hpx:threads={args.threads}", "--hpx:bind=none"]
                print(f"Running {label}", flush=True)
                begin = time.perf_counter()
                log = case / "run.log"
                with log.open("w") as stream:
                    result = subprocess.run(command, cwd=case, stdout=stream, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise SystemExit(f"{label} exited {result.returncode}; see {log}")
                seconds = time.perf_counter() - begin
                data = json.loads((case / "production-mms.json").read_text())
                validate(data, level, graded, order)
                if previous and (previous["revision"], previous["block_size"]) != (data["revision"], data["block_size"]):
                    raise ValueError("Cannot compare different binaries or block sizes")
                print_case(out, data, previous, label, seconds)
                previous = data
                print(f"Finished {label} in {seconds:.2f} s", flush=True)


if __name__ == "__main__":
    main()
