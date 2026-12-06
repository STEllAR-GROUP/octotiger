"""Compare Pan DG and both production PPM solvers on Octo-Tiger's HYDRO_MMS wave."""

import argparse
import csv
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time


def fv_run(executable, backend, method, level, steps, end_time, threads):
    gpu = backend == "cuda"
    counter = "gpu/hydro_cuda" if gpu else "cpu/hydro_kokkos"
    flags = [str(executable), f"--hpx:threads={threads}", "--hpx:use-process-mask",
             "--hpx:bind=balanced", "--hpx:print-bind", "--hpx:localities=1",
             f"--hpx:print-counter=/octotiger/compute/{counter}",
             "--problem=HYDRO_MMS", "--gravity=off", "--eos=IDEAL", "--n_species=1",
             "--disable_output=on", "--disable_diagnostics=on", "--print_times_per_timestep=on",
             "--unigrid=on", f"--min_level={level}", f"--max_level={level}",
             f"--hydro_reconstruction={method}", f"--hard_dt={end_time/steps:.17g}",
             f"--stop_time={end_time:.17g}", f"--stop_step={steps-1}"]
    if gpu:
        flags += ["--hydro_host_kernel_type=DEVICE_ONLY", "--hydro_device_kernel_type=CUDA",
                  "--executors_per_gpu=4", "--max_kernels_fused=4", "--number_gpus=1",
                  "--root_node_on_device=on"]
    else:
        flags += ["--hydro_host_kernel_type=KOKKOS", "--hydro_device_kernel_type=OFF"]
    with tempfile.TemporaryDirectory(prefix="hydro-comparison-") as directory:
        log, wall = run(flags, directory)
        row = (Path(directory) / "L1.dat").read_text().splitlines()[-1].split()
    stages = 3 if method == "legacy" else 4
    workers = re.findall(r'^[ \t]*\d+: PU L#\d+\(P#\d+\), Core L#(\d+)\(P#\d+\), '
                         r'Socket L#(\d+)\(P#\d+\), on pool "default"', log, re.M)
    if len(workers) != threads or len(set(workers)) != threads:
        raise ValueError(f"expected {threads} distinct physical HPX worker cores, saw {workers}")
    calls = re.search(rf"/compute/{counter},[^\n]*,\[s\],(\d+)", log)
    if calls is None or int(calls[1]) != steps * stages * 8**level:
        raise ValueError(f"{method} {backend} failed to confirm all leaf-stage calls on {counter}")
    timings = re.findall(r"^advance_batch first=(\d+) last=(\d+) seconds=(\S+)", log, re.M)
    records = re.findall(r"^TS (\d+):: t: ([^,]+), dt: ([^,]+),", log, re.M)
    next_step = 1
    for first, last, elapsed in timings:
        if int(first) != next_step or int(last) < next_step or not float(elapsed) > 0:
            raise ValueError(f"invalid timing interval {(first, last, elapsed)}")
        next_step = int(last) + 1
    if (not records or next_step != steps+1 or int(records[-1][0]) != steps or
            not all(math.isclose(float(t), int(i)*end_time/steps, rel_tol=2.e-6) and
                    math.isclose(float(dt), end_time/steps, rel_tol=2.e-6) for i, t, dt in records)):
        raise ValueError(f"incomplete production timestep history {records}")
    return float(row[0]), float(row[2]), None, sum(float(t[2]) for t in timings), wall


def dg_run(executable, backend, cells, steps, end_time, threads):
    flags = [str(executable), "--hydro=pan_dg", f"--backend={backend}", "--boundary=analytic",
             f"--cells={cells}", f"--steps={steps}", f"--time={end_time:.17g}", f"--threads={threads}"]
    with tempfile.TemporaryDirectory(prefix="hydro-comparison-") as directory:
        log, wall = run(flags, directory)
    result = dict(re.findall(r"\b(\w+)=([^\s]+)", log))
    if (int(result["cells"]) != cells or int(result["steps"]) != steps or
            not math.isclose(float(result["time"]), end_time, rel_tol=1.e-12)):
        raise ValueError(f"unexpected DG mesh/time: {result}")
    return (float(result["dx"]), float(result["density_l1"]), float(result["density_dg_l1"]),
            float(result["seconds"]), wall)


def run(command, directory):
    start = time.perf_counter()
    result = subprocess.run(command, cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, env={k: v for k, v in os.environ.items() if k != "DISPLAY"})
    elapsed = time.perf_counter() - start
    if result.returncode:
        raise RuntimeError(f"{command} exited {result.returncode}\n{result.stdout[-5000:]}")
    return result.stdout, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("unitiger", "unitiger-cuda", "octotiger-simd", "octotiger-cuda"):
        parser.add_argument(f"--{name}", type=lambda arg: Path(arg).resolve())
    parser.add_argument("--methods", nargs="+", choices=("pan_dg", "ppm4", "legacy"),
                        default=["pan_dg", "ppm4", "legacy"])
    parser.add_argument("--backends", nargs="+", choices=("simd", "cuda"), default=["simd", "cuda"])
    parser.add_argument("--levels", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--block-size", type=int, default=8, help="Octo-Tiger build-time GRIDDIM")
    parser.add_argument("--time", type=float, default=.02)
    parser.add_argument("--base-steps", type=int, default=2, help="steps at level zero (double at each refinement)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3, help="independent runs at the finest level")
    parser.add_argument("--min-dg-order", type=float,
                        help="require this DG polynomial L1 order on the two finest grids")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if (not math.isfinite(args.time) or args.time <= 0 or
            min(args.threads, args.base_steps, args.block_size, args.repeats) < 1 or min(args.levels) < 0):
        parser.error("positive time, counts, and nonnegative levels are required")
    dg_executables = {"simd": args.unitiger, "cuda": args.unitiger_cuda or args.unitiger}
    if "pan_dg" in args.methods and any(dg_executables[b] is None for b in args.backends):
        parser.error("supply --unitiger for pan_dg, or --unitiger-cuda for a CUDA-only run")
    if args.min_dg_order is not None and (not math.isfinite(args.min_dg_order) or
            "pan_dg" not in args.methods or len(set(args.levels)) < 2):
        parser.error("--min-dg-order requires a finite threshold, pan_dg, and two distinct levels")
    if any(method != "pan_dg" for method in args.methods):
        for backend in args.backends:
            if not getattr(args, f"octotiger_{backend}"):
                parser.error(f"--octotiger-{backend} is required for PPM")
    if "legacy" in args.methods and "simd" in args.backends and args.threads > 1:
        cache = args.octotiger_simd.parent / "CMakeCache.txt"
        if cache.is_file() and "OCTOTIGER_WITH_HYDRO_HOST_HPX_EXECUTOR:BOOL=OFF" in cache.read_text():
            parser.error("multicore legacy Kokkos measurements require OCTOTIGER_WITH_HYDRO_HOST_HPX_EXECUTOR=ON")
    with args.output.open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["backend", "scheme", "cells_per_axis", "steps", "end_time", "repeat",
                         "density_cell_mean_l1", "density_polynomial_l1", "advance_seconds", "process_seconds"])
        errors, polynomial_errors, timings = {}, {}, {}
        for level in sorted(set(args.levels)):
            cells = args.block_size * 2**level
            steps = args.base_steps * 2**level
            for repeat in range(args.repeats if level == max(args.levels) else 1):
                for backend in args.backends:
                    for method in (args.methods if repeat % 2 == 0 else reversed(args.methods)):
                        if method == "pan_dg":
                            result = dg_run(dg_executables[backend], backend, cells, steps, args.time, args.threads)
                        else:
                            exe = getattr(args, f"octotiger_{backend}")
                            result = fv_run(exe, backend, method, level, steps, args.time, args.threads)
                        dx, l1, dg_l1, seconds, wall = result
                        if (not math.isclose(dx, 2./cells, rel_tol=2.e-6) or
                                not all(math.isfinite(v) and v > 0 for v in (l1, seconds, wall)) or
                                (dg_l1 is not None and (not math.isfinite(dg_l1) or dg_l1 <= 0))):
                            raise ValueError(f"invalid mesh or metric {result}")
                        writer.writerow([backend, method, cells, steps, args.time, repeat+1,
                                         l1, dg_l1, seconds, wall])
                        output.flush()
                        key = (backend, method, cells)
                        if key in errors and not math.isclose(errors[key], l1, rel_tol=1.e-8, abs_tol=1.e-14):
                            raise ValueError(f"non-reproducible error for {key}")
                        errors[key] = l1
                        if dg_l1 is not None:
                            polynomial_errors[key] = dg_l1
                        timings.setdefault(key, []).append(seconds)
                        print(f"{backend} {method} {cells}^3 run {repeat+1}: "
                              f"density L1 {l1:.7g}, advance {seconds:.6g} s", flush=True)
    print("backend scheme cells density_L1 mean_order polynomial_order median_advance_s")
    for backend in args.backends:
        for method in args.methods:
            previous = None
            for level in sorted(set(args.levels)):
                cells = args.block_size * 2**level
                key = (backend, method, cells)
                error = errors[key]
                other = "cuda" if backend == "simd" else "simd"
                if other in args.backends and not math.isclose(error, errors[other, method, cells],
                                                              rel_tol=2.e-6, abs_tol=5.e-13):
                    raise ValueError(f"backend disagreement for {method} at {cells} cells per axis")
                order = "-" if previous is None else f"{math.log(previous[1]/error, cells/previous[0]):.3f}"
                dg_order = "-"
                if method == "pan_dg":
                    poly = polynomial_errors[key]
                    if other in args.backends and not math.isclose(poly, polynomial_errors[other, method, cells],
                                                                 rel_tol=2.e-6, abs_tol=5.e-13):
                        raise ValueError(f"DG polynomial backend disagreement at {cells} cells per axis")
                    if previous is not None:
                        rate = math.log(polynomial_errors[backend, method, previous[0]]/poly, cells/previous[0])
                        dg_order = f"{rate:.3f}"
                        if level == max(args.levels) and args.min_dg_order is not None and rate < args.min_dg_order:
                            raise ValueError(f"DG polynomial L1 order {rate:.3f} below {args.min_dg_order}")
                print(f"{backend} {method} {cells} {error:.7g} {order} {dg_order} "
                      f"{statistics.median(timings[key]):.6g}")
                previous = cells, error


if __name__ == "__main__":
    main()
