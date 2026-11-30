"""Time matched full Octo-Tiger runs on a fixed mesh and at a fixed timestep."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time


def shock(rho_unit, velocity_unit, states):
    # The built-in SOD initializer accepts (gamma - 1) * internal energy density.
    # Specific material energies below are from Timmes' Fortran ions + e-/e+.
    options = {"problem": "SOD", "gravity": "off", "sod_gamma": 5 / 3,
               "code_to_cm": 1e4, "code_to_g": rho_unit * 1e12,
               "code_to_s": 1e4 / velocity_unit}
    for side, (rho, energy) in zip(("l", "r"), states):
        options["sod_rho" + side] = rho / rho_unit
        options["sod_p" + side] = (5 / 3 - 1) * rho / rho_unit * energy / velocity_unit**2
    return options


CASES = {
    "dilute_shock": shock(1, 1e8, [(1, 7.290456287416351e14), (0.125, 5.828835660165492e14)]),
    "pair_shock": shock(1e4, 1e9, [(2e4, 4.936342800126366e18), (1e4, 6.624610671983901e16)]),
    "blast": {"problem": "BLAST", "gravity": "off", "code_to_cm": 1e4,
              "code_to_g": 1e12, "code_to_s": 1e-4}
}
STEP = re.compile(r"^(\d+) ([\deE+.\-]+) ([\deE+.\-]+) ([\deE+.\-]+) ([\deE+.\-]+)$", re.M)


def run_one(args, name, eos, repeat):
    folder = args.output / f"{name}-{repeat}-{eos.lower()}"
    folder.mkdir()
    case = CASES.get(name)
    if name == "rotating_star":
        model = json.loads((args.star_model / "model.json").read_text())
        case = {"problem": "ROTATING_STAR", "gravity": "on", "omega": 0,
                "code_to_cm": model["code_to_cm"], "code_to_g": model["code_to_g"],
                "xscale": args.star_xscale}
        (folder / "rotating_star.bin").symlink_to((args.star_model / "rotating_star.bin").resolve())
    options = dict(case, eos=eos, hydro="on", radiation="off", hydro_host_kernel_type="LEGACY",
                   hydro_device_kernel_type="OFF", monopole_device_kernel_type="OFF",
                   multipole_device_kernel_type="OFF", monopole_host_kernel_type="LEGACY",
                   multipole_host_kernel_type="LEGACY", number_gpus=0, n_species=5,
                   atomic_number=6, atomic_mass=12, unigrid="on", max_level=args.level,
                   min_level=args.level, hard_dt=args.dt, stop_step=args.steps - 1,
                   disable_output="on", disable_analytic="on", disable_diagnostics="on")
    command = [str(args.binary.resolve()), f"--hpx:threads={args.threads}", "--hpx:use-process-mask", "--hpx:print-bind"]
    command.extend(f"--{key}={value}" for key, value in options.items())
    if name == "rotating_star":
        # The input labels stellar and atmospheric carbon as two separate species.
        for field in ("--atomic_mass=12", "--atomic_number=6"):
            index = command.index(field)
            command[index:index + 1] = [field.split("=")[0]] + [field.split("=")[1]] * 5
    start = time.perf_counter()
    with (folder / "run.log").open("w") as output:
        subprocess.run(command, cwd=folder, stdout=output, stderr=subprocess.STDOUT, check=True,
                       env=dict(os.environ, HPX_USE_GUARD_PAGES="0", OMP_NUM_THREADS="1",
                                OPENBLAS_NUM_THREADS="1"))
    wall = time.perf_counter() - start
    log = (folder / "run.log").read_text()
    workers = [int(cpu) for cpu in re.findall(r"PU L#\d+\(P#(\d+)\)", log)]
    allowed = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else set(workers)
    if len(workers) != args.threads or not set(workers) <= allowed:
        raise ValueError(f"worker CPUs {workers} exceed the benchmark CPU mask {allowed}")
    rows = sorted((int(n), float(t), float(dt), float(w)) for n, t, dt, w, _ in STEP.findall(log))
    if [r[0] for r in rows] != list(range(1, args.steps + 1)):
        raise ValueError(f"unexpected step log in {folder}")
    for n, t, dt, step_wall in rows:
        if not (math.isclose(dt, args.dt, rel_tol=2e-6)
                and math.isclose(t, n * args.dt, rel_tol=2e-6) and step_wall > 0):
            raise ValueError(f"workload changed in {folder} at step {n}: {t=} {dt=} {step_wall=}")
    leaves = [int(n) for n in re.findall(r"leafs: (\d+)", log)]
    if not leaves or any(n != 8**args.level for n in leaves):
        raise ValueError(f"unexpected leaf count {leaves}")
    return dict(case=name, eos=eos, repeat=repeat, final_code_time=rows[-1][1], leaves=leaves[-1],
                step_seconds=[r[3] for r in rows], steady_seconds=statistics.mean(r[3] for r in rows[1:]),
                process_seconds=wall, worker_cpus=workers, command=command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path, help="new output directory for logs and results")
    parser.add_argument("cases", nargs="+", choices=[*CASES, "rotating_star"])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--dt", type=float, default=0.004)
    parser.add_argument("--star-model", type=Path, help="directory containing model.json and rotating_star.bin")
    parser.add_argument("--star-xscale", type=float, default=1.14, help="half-box length in model units")
    args = parser.parse_args()
    if min(args.steps - 1, args.threads, args.repeats) < 1 or args.dt <= 0 or args.level < 0:
        parser.error("use at least two steps, one thread, one repeat, a positive dt and level >= 0")
    if "rotating_star" in args.cases and not args.star_model:
        parser.error("rotating_star requires --star-model")
    args.output.mkdir(parents=True)
    results = []
    for repeat in range(1, args.repeats + 1):
        for name in args.cases:
            order = ("IDEAL", "HELMHOLTZ")
            for eos in order if repeat % 2 == 1 else reversed(order):
                result = run_one(args, name, eos, repeat)
                results.append(result)
                (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
                print(name, eos, repeat, f"{result['steady_seconds']:.5f} s/step", flush=True)
    for name in args.cases:
        medians = [statistics.median(r["steady_seconds"] for r in results
                                     if r["case"] == name and r["eos"] == eos)
                   for eos in ("IDEAL", "HELMHOLTZ")]
        print(f"{name}  IDEAL {medians[0]:.5f}  HELMHOLTZ {medians[1]:.5f}  "
              f"ratio {medians[1] / medians[0]:.2f}", flush=True)


if __name__ == "__main__":
    main()
