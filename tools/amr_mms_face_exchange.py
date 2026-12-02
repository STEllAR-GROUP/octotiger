#!/usr/bin/env python3
"""Reproduce the historical halo/traces comparison with solver revision 2148f941b."""
# Distributed under the Boost Software License, Version 1.0.
import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time

from amr_mms_convergence import benchmark_lock, FIELDS, REGIONS, validate

COUNTERS = {kind: ([f"hydro-{kind}-messages"], [f"hydro-{kind}-bytes"])
            for kind in ("halo", "trace", "tree", "timestep")}
COUNTERS["coarse_fine"] = (["weno-amr-parcels"], ["weno-amr-coarse-bytes", "weno-amr-child-bytes"])
COUNTERS["final_energy"] = (["weno-energy-parcels"], ["weno-energy-bytes"])
# The HPX scalar printer rounds large counts to six significant digits. Its
# raw_values printer preserves every integral entry in these two arrays.
ARRAYS = {
    "hydro-exchange-traffic": [f"hydro-{kind}-{which}" for kind in ("halo", "trace", "tree", "timestep")
                              for which in ("messages", "bytes")],
    "weno-amr-traffic": ["weno-amr-parcels", "weno-amr-coarse-bytes", "weno-amr-child-bytes",
                         "weno-energy-parcels", "weno-energy-bytes"],
}
NAMES = {name for names in ARRAYS.values() for name in names}
STAGES = {3: 3, 4: 10}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def rank_exec(args):
    # Pin each MPI rank before HPX's topology detection. The monitoring process
    # checks every Linux thread again while the simulation is running.
    rank = int(os.environ["OMPI_COMM_WORLD_RANK"])
    if int(os.environ["OMPI_COMM_WORLD_SIZE"]) != 2 or int(os.environ["OMPI_COMM_WORLD_LOCAL_SIZE"]) != 2:
        raise RuntimeError("Expected two MPI ranks on one host")
    os.sched_setaffinity(0, {int(args[rank])})
    collector, binary = args[2:4]
    os.environ["LD_PRELOAD"] = ":".join(filter(None, [collector, os.environ.get("LD_PRELOAD")]))
    Path(f"rank-{rank}.pid").write_text(str(os.getpid()))
    os.execv(binary, args[3:])


def verify_affinity(run, cpus):
    for rank, cpu in enumerate(cpus):
        pid = int((run / f"rank-{rank}.pid").read_text())
        tasks = Path(f"/proc/{pid}/task")
        try:
            for task in tasks.iterdir():
                if os.sched_getaffinity(int(task.name)) != {cpu}:
                    raise RuntimeError(f"Unexpected affinity for rank {rank}, thread {task.name}")
        except ProcessLookupError:
            # An HPX helper thread may exit between enumeration and the call.
            if not tasks.exists():
                raise


def collect_traffic(run, exchange):
    counters = [{}, {}]
    for name, sample, _stamp, _unit, value in csv.reader((run / "hpx-counters.txt").read_text().splitlines()):
        match = re.fullmatch(r"/octotiger\{locality#([01])/total\}/([\w-]+)", name.strip())
        if not match or sample != "1":
            raise RuntimeError(f"Unexpected shutdown counter {name}, sample {sample}")
        rank, key = int(match[1]), match[2]
        values = list(map(int, value.split(":")))
        names = ARRAYS[key]
        if len(values) != len(names) or counters[rank].keys() & set(names):
            raise RuntimeError(f"Invalid or duplicate integer array {name}")
        counters[rank].update(zip(names, values))
    classes = {}
    transport = []
    for rank, local in enumerate(counters):
        if set(local) != NAMES or any(c < 0 for c in local.values()):
            raise RuntimeError(f"Incomplete remote traffic counters on rank {rank}: {local}")
        if (local["hydro-trace-messages"] > 0) != (exchange == "traces"):
            raise RuntimeError(f"Unexpected trace count on rank {rank}: {local}")
        if (local["hydro-trace-bytes"] > 0) != (exchange == "traces"):
            raise RuntimeError(f"Unexpected trace payload on rank {rank}")
        for kind, (messages, payload) in COUNTERS.items():
            count, size = classes.get(kind, (0, 0))
            classes[kind] = (count + sum(local[n] for n in messages), size + sum(local[n] for n in payload))
        mpi = json.loads((run / f"mpi-transport-rank-{rank}.json").read_text())
        if mpi["rank"] != rank or min(mpi["messages"], mpi["bytes"]) <= 0:
            raise RuntimeError(f"Missing remote MPI sends on rank {rank}")
        transport.append(mpi)
    hydro_messages, hydro_bytes = map(sum, zip(*classes.values()))
    if min(hydro_messages, hydro_bytes) <= 0:
        raise RuntimeError("No inter-locality hydro traffic")
    return dict(application_classes=classes, hpx_counters_by_locality=counters, mpi_by_rank=transport,
                hydro_messages=hydro_messages, hydro_bytes=hydro_bytes,
                mpi_sends=sum(x["messages"] for x in transport), mpi_bytes=sum(x["bytes"] for x in transport))


def match(left, right):
    for key in ("revision", "time", "target_time", "eos", "cfl", "steps", "block_size", "leaf_counts",
                "min_leaf_level", "max_leaf_level", "coarse_interface_faces", "fine_interface_faces",
                "reconstruct", "time_integrator", "riemann", "norm_order"):
        if left[key] != right[key]:
            raise RuntimeError(f"Runs disagree on {key}: {left[key]} and {right[key]}")
    max_abs = max_rel = 0.
    for region in REGIONS:
        a, b = left["regions"][region], right["regions"][region]
        if (a["volume"], a["cells"]) != (b["volume"], b["cells"]):
            raise RuntimeError(f"Region {region} changed size")
        for field in FIELDS:
            for family in ("absolute", "relative"):
                for x, y in zip(a[field][family], b[field][family]):
                    absolute = abs(x - y)
                    relative = absolute / max(abs(x), abs(y), sys.float_info.min)
                    max_abs, max_rel = max(max_abs, absolute), max(max_rel, relative)
                    if not math.isclose(x, y, rel_tol=2e-10, abs_tol=3e-15):
                        raise RuntimeError(f"{region} {field} {family} disagrees: {x} and {y}")
    return dict(max_absolute_norm_change=max_abs, max_fractional_norm_change=max_rel)


def run_trial(args, work, collector, order, exchange, repeat):
    run = work / f"weno{order}-{exchange}-{repeat}"
    run.mkdir()
    target = .012 if args.preflight else 1.
    flags = ["--problem=amr_mms", "--eos=ideal", "--xscale=0.5", "--gravity=off", "--odt=2",
             "--disable_diagnostics=on", "--disable_analytic=off",
             "--disable_output=off" if args.preflight else "--disable_output=on",
             f"--stop_time={target}", "--cfl=0.16666666666666666", "--min_level=1", "--max_level=2",
             f"--reconstruct=weno{order}", f"--time_integrator=rk{order}", "--hydro_riemann=hllc",
             f"--hydro_face_exchange={exchange}", "--hpx:threads=1", "--hpx:use-process-mask",
             "--hpx:ini=hpx.parcel.mpi.enable=1", "--hpx:print-counter-destination=hpx-counters.txt"]
    flags.extend(f"--hpx:print-counter=/octotiger{{locality#*/total}}/{n}" for n in ARRAYS)
    command = ["mpirun", "--bind-to", "none", "--mca", "pml", "ob1", "--mca", "btl", "self,vader",
               "-n", "2", sys.executable, "-B", str(Path(__file__).resolve()), "--rank-exec",
               *map(str, args.cpus), str(collector), str(args.binary), *flags]
    with benchmark_lock(args.benchmark_lock, not args.preflight), (run / "run.log").open("w") as out:
        print(f"Starting {run.name}", flush=True)
        start = time.perf_counter()
        with subprocess.Popen(command, cwd=run, stdout=out, stderr=subprocess.STDOUT) as proc:
            try:
                while proc.poll() is None and not (run / "temp.dat").exists():
                    time.sleep(.1)
                if proc.poll() is None:
                    verify_affinity(run, args.cpus)
                elif proc.returncode == 0:
                    raise RuntimeError("Solver exited before its CPU affinity could be checked")
                if proc.wait():
                    raise RuntimeError(f"mpirun failed. See {run / 'run.log'}")
            except BaseException:
                proc.terminate()
                raise
        wall = time.perf_counter() - start
    result = json.loads((run / "production-mms.json").read_text())
    if result["block_size"] != 8 or result["time"] != target or result["target_time"] != target:
        raise RuntimeError("Wrong block size or final time")
    validate(result, 1, True, order, "ideal", target_time=target)
    if args.revision and result["revision"] != args.revision:
        raise RuntimeError(f"Expected source {args.revision}, got {result['revision']}")
    log = (run / "run.log").read_text()
    if not re.search(rf"^hydro_face_exchange\s*=\s*{exchange}\s*$", log, re.M):
        raise RuntimeError("Solver did not confirm the requested face-exchange mode")
    solver = re.findall(r"^\s*Total:\s*([0-9.eE+-]+)\s*$", log, re.M)
    if len(solver) != 1 or not float(solver[0]) > 0:
        raise RuntimeError("Missing Octo-Tiger time_total")
    measurements = dict(order=order, exchange=exchange, repeat=repeat, process_seconds=wall,
                        solver_seconds=float(solver[0]), cpus=args.cpus, command=command,
                        steps=result["steps"], stages=result["steps"] * STAGES[order],
                        leaf_stages=result["steps"] * STAGES[order] * sum(result["leaf_counts"].values()),
                        **collect_traffic(run, exchange))
    write_json(run / "measurement.json", measurements)
    print(f"Finished {run.name} in {wall:.3f} s", flush=True)
    return measurements, result


def summarize(work, info, trials):
    printout = []
    def line(message=""):
        printout.append(message)
    line("Octo-Tiger hydro face exchange on two HPX MPI localities")
    line(f"Date {info['time']}  Git {info['revision']}  Host {info['host']}  CPUs {info['cpus']}")
    line(info["mpi"])
    line("Configuration: ideal gas, HLLC, 36 leaves (4 level-1 and 32 level-2), 8^3 cells/leaf.")
    line(f"End time {info['end_time']}. Base CFL 1/6, full-step RK4 CFL 1. One pinned worker per MPI rank.")
    line("Each benchmark process time includes mpirun launch, initialization, evolution, norm and counter collection and finalization.")
    line("Solver time is Octo-Tiger time_total. Stages are global RK right-hand-side evaluations, with 36 leaf updates per stage.")
    line("Application counters sum numeric payloads and remote sends at source across both localities, including mesh setup.")
    line("The counters use HPX raw integer arrays. HPX parcelport built-in byte counters are not needed for the PMPI measurements.")
    line("PMPI counts successful remote MPI_Isend calls and their MPI datatype bytes from process start through MPI_Finalize.")
    line("This covers HPX parcel headers, acknowledgments, data and control. Open MPI uses same-host shared memory (ob1/vader).")
    line("Source counters and MPI sends count each transfer once. MPI shared-memory protocol framing is outside the PMPI measurement.")
    line("Benchmark repeats use an exclusive host lock, with halo/traces order alternating. Raw counters for both ranks are in measurements.json.")
    if info["preflight"]:
        line("Preflight: short shared-lock run with checkpoint output. Times are for validation only.")
    line()
    line("Method  Mode      n steps  stages  leaf-stages   process(s)  solver(s)    hydro sends      hydro bytes      MPI sends        MPI bytes")
    med = statistics.median
    by_method = {}
    for order in (3, 4):
        by_method[order] = {}
        for mode in ("halo", "traces"):
            group = [m for m in trials if (m["order"], m["exchange"]) == (order, mode)]
            fields = ("process_seconds", "solver_seconds", "hydro_messages", "hydro_bytes", "mpi_sends", "mpi_bytes")
            values = {f: med(m[f] for m in group) for f in fields}
            by_method[order][mode] = values
            d = group[0]
            line(f"WENO{order}   {mode:7s} {len(group):2d} {d['steps']:5d} {d['stages']:7d} {d['leaf_stages']:12d}"
                 f" {values['process_seconds']:11.3f} {values['solver_seconds']:10.3f} {values['hydro_messages']:14.0f}"
                 f" {values['hydro_bytes']:16.0f} {values['mpi_sends']:14.0f} {values['mpi_bytes']:16.0f}")
        a, b = by_method[order]["halo"], by_method[order]["traces"]
        line("traces / halo  " + "  ".join(f"{f} {b[f]/a[f]:.4f}" for f in a))
    line()
    line("Median application counters by class (remote messages, numeric bytes)")
    for kind in COUNTERS:
        for order in (3, 4):
            row = [kind, f"WENO{order}"]
            for mode in ("halo", "traces"):
                entries = [m["application_classes"][kind] for m in trials if (m["order"],m["exchange"]) == (order,mode)]
                row.append(f"{mode} {med(x[0] for x in entries):.0f} {med(x[1] for x in entries):.0f}")
            line("    ".join(row))
    line()
    line("Whole-run hydro traffic divided by global RHS stage count (includes startup and per-step work)")
    for order in (3, 4):
        for mode in ("halo", "traces"):
            group = [m for m in trials if (m["order"], m["exchange"]) == (order, mode)]
            line(f"WENO{order} {mode:7s}   {med(m['hydro_messages']/m['stages'] for m in group):.3f} sends/stage"
                 f"   {med(m['hydro_bytes']/m['stages'] for m in group):.3f} numeric bytes/stage")
    line()
    line("Maximum norm differences against the first halo run at each order (absolute and fractional)")
    for order, differences in info["norm_agreement"].items():
        line(f"WENO{order}  {max(x['max_absolute_norm_change'] for x in differences):.9g}"
             f"  {max(x['max_fractional_norm_change'] for x in differences):.9g}")
    line()
    line("Individual trials, in execution order")
    for m in trials:
        line(f"WENO{m['order']} {m['exchange']:7s} {m['repeat']}   {m['process_seconds']:.6f} s   "
             f"{m['solver_seconds']:.6f} solver s   {m['hydro_messages']} hydro sends   "
             f"{m['hydro_bytes']} hydro bytes   {m['mpi_sends']} MPI sends   {m['mpi_bytes']} MPI bytes")
    (work / "report.txt").write_text("\n".join(printout) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--output", type=Path, default=Path("mms-results"))
    parser.add_argument("--cpus", nargs=2, type=int, required=True, metavar=("RANK0", "RANK1"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--benchmark-lock", type=Path, default=Path("/tmp/mrcharlie-benchmark.lock"))
    parser.add_argument("--revision", help="require this exact embedded solver revision")
    parser.add_argument("--preflight", action="store_true", help="use t=.012, one repeat, shared lock and save Silo fields")
    args = parser.parse_args()
    args.binary = args.binary.resolve(strict=True)
    cpus = [Path(f"/sys/devices/system/cpu/cpu{cpu}/topology") for cpu in args.cpus]
    if (args.repeats < 1 or not set(args.cpus) <= os.sched_getaffinity(0)
            or len({(cpu / "thread_siblings_list").read_text() for cpu in cpus}) != 2):
        parser.error("choose two distinct available physical cores and a positive repeat count")
    stamp = datetime.now().astimezone()
    work = args.output.resolve() / ("face-exchange-" + stamp.strftime("%Y-%m-%d_%H%M%S"))
    work.mkdir(parents=True)
    collector = work / "mpi-sends.so"
    subprocess.run(["mpicc", "-std=c11", "-O2", "-shared", "-fPIC", str(Path(__file__).with_name("amr_mms_mpi_sends.c")),
                    "-o", str(collector)], check=True)
    print(work, flush=True)
    first, agreement, results = {}, {3: [], 4: []}, []
    for repeat in range(1, (1 if args.preflight else args.repeats) + 1):
        for order in ((3,4) if repeat % 2 else (4,3)):
            for exchange in (("halo","traces") if repeat % 2 else ("traces","halo")):
                measurement, physics = run_trial(args, work, collector, order, exchange, repeat)
                first.setdefault(order, physics)
                agreement[order].append(match(first[order], physics))
                results.append(measurement)
    info = dict(time=stamp.isoformat(), revision=first[3]["revision"], host=platform.node(), cpus=args.cpus,
                preflight=args.preflight, end_time=first[3]["time"], norm_agreement=agreement,
                mpi=subprocess.check_output(["mpirun", "--version"], text=True).splitlines()[0])
    write_json(work / "measurements.json", dict(**info, trials=results, reference_norms=first))
    summarize(work, info, results)
    print(work / "report.txt", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--rank-exec"]:
        rank_exec(sys.argv[2:])
    else:
        main()
