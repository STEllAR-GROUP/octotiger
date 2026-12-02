#!/usr/bin/env python3
"""Run a manufactured-solution refinement study with real Octo-Tiger AMR blocks."""
# Distributed under the Boost Software License, Version 1.0.
import argparse
from datetime import datetime
import itertools
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import platform
import subprocess
from statistics import median
import time

FIELDS = ("density", "momentum", "momentum_x", "momentum_y", "momentum_z", "gas_energy")
REGIONS = ("global", "interface_strip", "interface_coarse", "interface_fine")


def method(order):
    return (f"weno{order}", f"rk{order}", "hllc") if order else ("legacy", "rk3", "legacy")


def eos_flags(eos):
    if eos == "ipr":
        return ["--eos=ipr", "--code_to_cm=3e7", "--code_to_g=1.6e19", "--code_to_s=1",
                "--atomic_mass", "1", "4", "12", "16", "20", "--atomic_number", "1", "2", "6", "8", "10",
                "--ipr_nr_tol=1e-12", "--ipr_nr_maxiter=75", "--cdisc_detect=off",
                "--radiation=off", "--hydro_host_kernel_type=LEGACY", "--hydro_device_kernel_type=OFF"]
    return [f"--eos={eos}"]


@contextmanager
def benchmark_lock(path, exclusive):
    if path is None:
        yield
        return
    import fcntl
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield


def validate(data, level, graded, order, eos, target_time=1.):
    if data["time"] != target_time or data["target_time"] != target_time or data["steps"] <= 0:
        raise ValueError(f"Run did not reach t={target_time:g}")
    top = level + int(graded)
    if (data["reconstruct"], data["time_integrator"].lower(), data["riemann"]) != method(order):
        raise ValueError("Run used a different numerical method")
    if data.get("eos", "ideal").lower() != eos:
        raise ValueError("Run used a different EOS")
    if eos == "wd" and not (data["cold_a"] > 0 and data["cold_b"] > 0):
        raise ValueError("Cold WD coefficients must be positive")
    if eos == "ipr" and not (data["gas_constant"] > 0 and data["radiation_constant"] > 0
                            and len(set(data["inverse_mu"])) > 1):
        raise ValueError("IPR requires a mixed gas/radiation EOS with varying composition")
    if eos != "ideal":
        lo, hi = data["nonideal_pressure_fraction"]
        if not (0.05 < lo <= hi < 0.95):
            raise ValueError("The verification case must exercise both pressure contributions")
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


def print_case(out, data, previous, label, times, workers):
    l = data["min_leaf_level"]
    n = data["block_size"] * 2**l
    spacing = f"1/{n} coarse, 1/{2*n} fine" if data["max_leaf_level"] != l else f"1/{n} uniform"
    print(f"\n{label}    spacing {spacing}", file=out)
    print(f"Git {data['revision']}    {data['steps']} steps    t={data['time']:.17g}    "
          f"{median(times):.3f} s median process wall time    HPX workers {workers}    leaf blocks {data['leaf_counts']}", file=out)
    print("Individual wall seconds " + ", ".join(f"{t:.6f}" for t in times), file=out)
    print(f"Minimum density {data['min_density']:.9g}    minimum internal energy {data['min_internal_energy']:.9g}", file=out)
    if "nonideal_pressure_fraction" in data:
        lo, hi = data["nonideal_pressure_fraction"]
        component = "degeneracy" if data["eos"].lower() == "wd" else "radiation"
        print(f"{component.capitalize()} share of total pressure at t=1: {lo:.3%} to {hi:.3%}", file=out)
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


def run_trial(binary, work, args, key, trial, timed):
    eos, order, graded, level = key
    reconstruction, integrator, riemann = method(order)
    prefix = "" if args.eos == ["ideal"] else eos + "-"
    mesh = "graded" if graded else "uniform"
    label = f"{prefix}{reconstruction}-{integrator}-{mesh}-L{level}"
    case = work / label
    run = case if trial == 0 else case / f"repeat-{trial+1}"
    run.mkdir(parents=True)
    workers = 1 if timed else args.threads
    command = [str(binary), "--problem=amr_mms", "--xscale=0.5", "--gravity=off",
               "--disable_output=on", "--disable_diagnostics=on", "--disable_analytic=off",
               "--stop_time=1", "--odt=2", "--cfl=0.16666666666666666",
               f"--reconstruct={reconstruction}", f"--time_integrator={integrator}", f"--hydro_riemann={riemann}",
               f"--min_level={level}", f"--max_level={level + int(graded)}",
               f"--hpx:threads={workers}", "--hpx:use-process-mask", *eos_flags(eos)]
    if timed:
        command = ["taskset", "-c", str(args.timing_cpu), *command]
    print(f"Running {label} trial {trial+1} with {workers} HPX worker(s)", flush=True)
    with benchmark_lock(args.benchmark_lock, timed), (run / "run.log").open("w") as stream:
        begin = time.perf_counter()
        with subprocess.Popen(command, cwd=run, stdout=stream, stderr=subprocess.STDOUT) as proc:
            if timed:
                time.sleep(0.5)
                # HPX can rebind after process launch. Check its Linux threads.
                try:
                    tids = [int(tid.name) for tid in Path(f"/proc/{proc.pid}/task").iterdir()]
                    mask = set().union(*(os.sched_getaffinity(tid) for tid in tids))
                    if mask != {args.timing_cpu}:
                        raise ValueError(f"HPX affinity {mask} differs from requested CPU {args.timing_cpu}")
                except BaseException:
                    proc.terminate()
                    raise
            if proc.wait():
                raise SystemExit(f"{label} exited {proc.returncode}. See {run / 'run.log'}")
        seconds = time.perf_counter() - begin
    data = json.loads((run / "production-mms.json").read_text())
    validate(data, level, graded, order, eos)
    timing = dict(wall_seconds=seconds, workers=workers, pinned_cpu=args.timing_cpu if timed else None,
                  command=command, revision=data["revision"])
    (run / "timing.json").write_text(json.dumps(timing,indent=2)+"\n")
    print(f"Finished {label} trial {trial+1} in {seconds:.2f} s", flush=True)
    return label, data, seconds, workers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("octotiger", type=Path)
    parser.add_argument("--levels", nargs="+", type=int, default=[1, 2], help="coarse octree levels; each fine level is L+1")
    parser.add_argument("--orders", nargs="+", type=int, choices=range(1, 5), default=[3],
                        help="matched WENO / SSPRK orders")
    parser.add_argument("--eos", nargs="+", choices=("ideal", "wd", "ipr"), default=["ideal"])
    parser.add_argument("--legacy", action="store_true", help="also run the legacy PPM/RK3 baseline")
    parser.add_argument("--timing-cpu", type=int, help="pin a single HPX worker on this CPU for the coarsest graded mesh")
    parser.add_argument("--timing-repeats", type=int, default=1, help="number of pinned coarsest-graded repetitions")
    parser.add_argument("--benchmark-lock", type=Path, help="coordinate shared convergence and exclusive pinned timing windows")
    parser.add_argument("--threads", type=int, default=1, help="HPX worker threads per run")
    parser.add_argument("--with-uniform", action="store_true", help="also run uniform controls at each coarse level")
    parser.add_argument("--output-dir", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.levels != sorted(set(args.levels)) or len(args.levels) < 2 or args.levels[0] < 1:
        parser.error("--levels needs at least two increasing positive coarse levels")
    if args.threads < 1 or len(set(args.orders)) != len(args.orders):
        parser.error("use a positive thread count and distinct method orders")
    if args.timing_repeats < 1 or (args.timing_repeats != 1 and args.timing_cpu is None):
        parser.error("--timing-repeats > 1 requires --timing-cpu")
    if len(set(args.eos)) != len(args.eos):
        parser.error("use distinct EOS choices")
    if args.timing_cpu is not None and (not hasattr(os,"sched_getaffinity") or
                                       args.timing_cpu not in os.sched_getaffinity(0)):
        parser.error("--timing-cpu requires an allowed Linux logical CPU")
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
        print(f"EOS {', '.join(args.eos)}. Gas-only energy, base CFL 1/6 and RK4 full-step CFL 1.", file=out)
        for eos in args.eos:
            print("EOS options " + " ".join(eos_flags(eos)), file=out)
        if args.timing_cpu is not None:
            print(f"Single-worker timings on CPU {args.timing_cpu}; median of {args.timing_repeats} "
                  f"trial(s) on the coarsest graded mesh. Other runs use {args.threads} HPX worker(s).",file=out)
        print("Absolute L1 is a volume-weighted mean and L2 is RMS. Linf is the largest cell error.", file=out)
        print("Relative errors divide by the matching exact norm. Momentum is the Euclidean vector error.", file=out)
        print("The combined interface strip is one fine-cell width on each side, with overlap-volume weighting.", file=out)
        print("The adjacent directory contains each run's numerical results in JSON. Re-running the driver also writes the solver logs.", file=out, flush=True)
        grids = (False, True) if args.with_uniform else (True,)
        methods = list(args.orders) + ([0] if args.legacy else [])
        keys = list(itertools.product(args.eos, methods, grids, args.levels))
        # Complete accuracy controls before taking the machine exclusively.
        # Rotate the method order between trials to distribute slow drift.
        pinned = [(eos, order, True, args.levels[0]) for order in methods
                  for eos in args.eos] if args.timing_cpu is not None else []
        schedule = [(key,0,False) for key in keys if key not in pinned]
        for trial in range(args.timing_repeats if pinned else 0):
            shift = (trial*len(args.eos)) % len(pinned)
            schedule.extend((key,trial,True) for key in pinned[shift:]+pinned[:shift])
        cases = {}
        for key, trial, timed in schedule:
            label, data, seconds, workers = run_trial(binary, work, args, key, trial, timed)
            if key not in cases:
                cases[key] = label, data, [], workers
            _, reference, times, _ = cases[key]
            if reference != data:
                raise ValueError("Repeated pinned trials produced different physics")
            times.append(seconds)
        revisions = {(data["revision"],data["block_size"]) for _,data,_,_ in cases.values()}
        if len(revisions) != 1:
            raise ValueError("Cannot compare different binaries or block sizes")
        for eos, order, graded in itertools.product(args.eos, methods, grids):
            previous = None
            for level in args.levels:
                label, data, times, workers = cases[eos,order,graded,level]
                print_case(out, data, previous, label, times, workers)
                previous = data


if __name__ == "__main__":
    main()
