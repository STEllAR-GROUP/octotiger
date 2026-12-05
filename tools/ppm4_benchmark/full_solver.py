#!/usr/bin/env python3
"""Compare complete Octo-Tiger production timesteps for legacy PPM and Hanawa–Mullen PPM4."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import time


RECONSTRUCTION = {"legacy": "legacy", "hanawa_mullen": "ppm4", "ssprk104": "ppm4_ssprk104"}
STAGES = {"legacy": 3, "hanawa_mullen": 4, "ssprk104": 10}
STEP = re.compile(r"^(\d+)\s+([-+\d.eE]+)\s+([-+\d.eE]+)\s+([-+\d.eE]+)\s+([-+\d.eE]+)$")
BATCH = re.compile(r"^advance_batch first=(\d+) last=(\d+) seconds=(\S+)$")
COUNTER = re.compile(r"^/octotiger\{locality#0/total\}/compute/(?:gpu|cpu)/(\w+),"
                     r"[^,]+,[^,]+,\[s\],(\d+)$")
WORKER = re.compile(r'^(\d+): PU L#\d+\(P#(\d+)\), Core L#(\d+)\(P#\d+\), '
                    r'Socket L#(\d+)\(P#\d+\), on pool "default"$')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def comparable(actual, expected):
    return math.isclose(actual, expected, rel_tol=2e-6, abs_tol=1e-13)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            sha.update(part)
    return sha.hexdigest()


def build_info(path):
    binaries = {str(path): digest(path)}
    lib_list = subprocess.check_output(["ldd", str(path)], universal_newlines=True)
    for library in re.findall(r"libhpx_(?:octo|hydro|options)lib\.so\S* => (\S+)", lib_list):
        binaries[library] = digest(Path(library))
    cache = path.parent / "CMakeCache.txt"
    settings = {}
    if cache.is_file():
        for line in cache.read_text(errors="replace").splitlines():
            match = re.match(r"((?:CMAKE_(?:BUILD_TYPE|CUDA_ARCHITECTURES|(?:CXX|CUDA)_COMPILER))|"
                             r"OCTOTIGER_(?:PPM4_\w+|WITH_(?:CUDA|KOKKOS|MULTIGRID_GRAVITY|GRIDDIM|MAX_NUMBER_FIELDS|"
                             r"(?:HYDRO|MONOPOLE|MULTIPOLE)_HOST_HPX_EXECUTOR)|ARCH_FLAG))"
                             r":[^=]+=(.+)$", line)
            if match:
                settings[match[1]] = match[2]
    return {"sha256": binaries, "cache": settings}


def gravity_backend(args, method):
    if args.hydro_only:
        return "off"
    return "fmm" if method == "legacy" else "hanawa_mullen"


def command(args, method, level):
    exe = args.executable if method == "legacy" else args.hm_executable
    cuda = args.backend == "cuda"
    gravity = gravity_backend(args, method)
    flags = [
        str(exe), f"--hpx:threads={args.threads}", "--hpx:use-process-mask",
        "--hpx:bind=balanced", "--hpx:print-bind", "--hpx:localities=1",
        "--problem=HYDRO_MMS", "--n_species=5", "--eos=IDEAL", "--unigrid=on",
        f"--min_level={level}", f"--max_level={level}", "--theta=0.5", f"--cfl={args.cfl}",
        "--disable_diagnostics=on", "--disable_output=on",
        "--disable_analytic=off", "--print_times_per_timestep=on",
        "--hydro_reconstruction=" + RECONSTRUCTION[method],
        "--gravity=" + gravity,
    ]
    if args.end_time is None:
        flags.extend([f"--stop_step={args.steps-1}", f"--stop_time={args.steps*args.dt:.16g}",
                      f"--hard_dt={args.dt:.16g}"])
    else:
        flags.append(f"--stop_time={args.end_time:.16g}")
    for family in ("hydro", "monopole", "multipole"):
        flags += [f"--{family}_host_kernel_type=" + ("DEVICE_ONLY" if cuda else "KOKKOS"),
                  f"--{family}_device_kernel_type=" + ("CUDA" if cuda else "OFF")]
    if cuda:
        flags += ["--number_gpus=1", f"--executors_per_gpu={args.executors}",
                  f"--max_kernels_fused={args.batch}", "--root_node_on_device=on",
                  "--hpx:print-counter=/octotiger/compute/gpu/hydro_cuda",
                  "--hpx:print-counter=/octotiger/compute/gpu/hydro_cuda_aggregated"]
        if gravity == "hanawa_mullen":
            flags += ["--multigrid_cuda=on"]
    else:
        flags += ["--hpx:print-counter=/octotiger/compute/cpu/hydro_kokkos"]
    if gravity in ("fmm", "off"):
        location, engine = ("gpu", "cuda") if cuda else ("cpu", "kokkos")
        flags.extend(f"--hpx:print-counter=/octotiger/compute/{location}/{kind}_{engine}"
                     for kind in ("p2p", "multipole"))
    return flags


def read_metrics(run, args, method, level):
    options, steps, batches, mesh, counters = {}, {}, {}, {}, {}
    workers = {}
    last_batch = 0
    flags = json.loads((run / "command.json").read_text())
    for raw in (run / "solver.log").read_text(errors="replace").splitlines():
        line = raw.strip()
        batch, step, counter = BATCH.fullmatch(line), STEP.fullmatch(line), COUNTER.fullmatch(line)
        if batch:
            lo, hi, elapsed = int(batch[1]), int(batch[2]), float(batch[3])
            require(lo == last_batch+1 and hi >= lo and elapsed > 0 and math.isfinite(elapsed),
                    f"invalid advance interval: {line}")
            batches[hi] = elapsed
            last_batch = hi
        elif line.startswith("TS "):
            seq = int(line.split()[1].split(":")[0])
            pairs = dict(re.findall(r"(\w+): ([^, ]+)", line))
            require(seq not in mesh and int(pairs["leafs"]) == 8**level and
                    int(pairs["ngrids"]) == (8**(level+1)-1)//7, f"unexpected octree: {line}")
            for item in ("a", "ur", "ul"):
                val = float(pairs[item])
                require(math.isfinite(val) and val > 0, f"invalid CFL state: {line}")
            mesh[seq] = {"leaf_blocks": int(pairs["leafs"]), "nodes": int(pairs["ngrids"]),
                         "speed": float(pairs["a"])}
        elif step:
            index = int(step[1])
            require(index not in steps, f"duplicate root step: {line}")
            steps[index] = (float(step[2]), float(step[3]))
        elif counter:
            require(counter[1] not in counters, f"duplicate HPX counter: {line}")
            counters[counter[1]] = int(counter[2])
        elif " = " in line:
            key, val = line.split(" = ", 1)
            options[key] = val
        elif "PU L#" in line:
            worker = WORKER.fullmatch(line)
            if worker:
                workers[int(worker[1])] = tuple(map(int,worker.group(2,3,4)))
    nsteps = len(steps)
    require(nsteps > args.warmup and set(steps) == set(range(1, nsteps+1)) and
            set(batches) == set(mesh) and last_batch == nsteps, "incomplete step, batch or mesh records")
    require(args.warmup == 0 or args.warmup in batches, "warmup must end at a timed batch boundary")
    if args.end_time is None:
        require(nsteps == args.steps, f"expected {args.steps} steps, saw {nsteps}")
        for idx, (t, dt) in steps.items():
            require(comparable(dt,args.dt) and comparable(t,idx*args.dt), f"timestep mismatch at {idx}: {t}, {dt}")
    else:
        require(float(options["hard_dt"]) < 0 and comparable(float(options["cfl"]), args.cfl),
                "adaptive run has an unexpected timestep cap or base CFL")
        previous = 0.
        for i in range(1, nsteps+1):
            t, dt = steps[i]
            require(math.isfinite(dt) and dt > 0 and comparable(t, previous+dt),
                    f"inconsistent adaptive timestep at {i}: {t}, {dt}")
            previous = t
        require(comparable(previous, args.end_time), f"expected end time {args.end_time}, saw {previous}")
    if "--hpx:print-bind" in flags:
        require(set(workers) == set(range(args.threads)) and
                len({(core,socket) for pu,core,socket in workers.values()}) == args.threads,
                f"expected {args.threads} distinct physical worker cores; saw {workers}")
    cuda = args.backend == "cuda"
    gravity = gravity_backend(args, method)
    expected = {"hydro_reconstruction": RECONSTRUCTION[method],
                "gravity": gravity,
                "problem": "HYDRO_MMS", "n_species": "5"}
    for family in ("hydro", "monopole", "multipole"):
        expected[family+"_host_kernel_type"] = "DEVICE_ONLY" if cuda else "KOKKOS"
        expected[family+"_device_kernel_type"] = "CUDA" if cuda else "OFF"
    for key, value in expected.items():
        require(options.get(key,"").lower() == value.lower(), f"expected option {key}={value}; saw {options.get(key)}")
    if gravity == "hanawa_mullen":
        require(options.get("multigrid_order") == "4", "fourth-order MG was not selected")
    require(("--multigrid_cuda=on" in flags) == (cuda and gravity == "hanawa_mullen"),
            "MG CUDA selection mismatch")
    total = sum(t for end,t in batches.items() if end > args.warmup)
    fields = ["rho","egas","tau","pot","sx","sy","sz","lx","ly","lz"] + [f"species{i+1}" for i in range(5)]
    row = (run / "L1.dat").read_text().splitlines()[-1].split()
    dx = 2. / (8*2**level)
    require(len(row)==len(fields)+2 and int(row[1])==level and comparable(float(row[0]),dx),
            "analytic physical sanity output has wrong field count or grid size")
    physical = dict(zip(fields,map(float,row[2:])))
    require(all(v>=0 and math.isfinite(v) for v in physical.values()) and
            all(physical[f]>0 for f in ("rho","egas","sx","sy","sz")), "invalid evolved physical norms")
    require(comparable(physical["rho"],physical["species1"]), "density and material density disagree")
    counted = nsteps*STAGES[method]*8**level
    aggregation = None
    if cuda:
        require(counters.get("hydro_cuda")==counted and 0<counters.get("hydro_cuda_aggregated",0)<=counted,
                f"wrong native GPU hydro work count: expected {counted} blocks, saw {counters}")
        aggregation = counted/counters["hydro_cuda_aggregated"]
        require(aggregation <= args.batch, "measured aggregation exceeds requested limit")
    else:
        require(counters.get("hydro_kokkos")==counted,
                f"expected {counted} Kokkos SIMD hydro blocks, saw {counters}")
    engine = "cuda" if cuda else "kokkos"
    fmm_work = [counters.get(f"{kind}_{engine}") for kind in ("p2p", "multipole")]
    if gravity == "off":
        require(fmm_work == [0, 0] and physical["pot"] == 0,
                f"expected zero FMM work and zero potential: {counters}, pot={physical['pot']}")
    elif gravity == "fmm" and level > 0:
        require(all(count is not None and count > 0 for count in fmm_work),
                f"FMM did not report the requested compute backend: {counters}")
    measured = nsteps-args.warmup
    courant = [steps[end][1] * state["speed"] / dx for end, state in mesh.items()]
    target_courant = args.cfl * (6 if method == "ssprk104" else 1)
    require(all(0 < x <= target_courant*(1+2e-6) for x in courant),
            f"measured Courant number outside (0, {target_courant}]: {courant}")
    start_time = steps[args.warmup][0] if args.warmup else 0.
    return {"seconds_per_step": total/measured, "seconds_per_rk_stage_amortized":total/(measured*STAGES[method]),
            "advance_seconds":total, "batch_seconds":batches, "mesh_and_cfl":mesh,
            "end_time":steps[nsteps][0], "steps":nsteps, "measured_steps":measured,
            "first_dt":steps[1][1], "max_dt":max(dt for t,dt in steps.values()), "peak_reported_courant":max(courant),
            "timed_physical_interval":steps[nsteps][0] - start_time,
            "stages_per_step":STAGES[method], "hydro_counters":counters,
            "worker_os_cpus":{worker:record[0] for worker,record in workers.items()},
            "mean_gpu_batch":aggregation, "final_L1_deviation_from_force_free_wave":physical,
            "gravity_check":{"off":"gravity off; zero FMM work and potential",
                             "hanawa_mullen":"all hydro-stage solves converged",
                             "fmm":"FMM theta=0.5"}[gravity]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=lambda arg: Path(arg).resolve())
    parser.add_argument("--hm-executable", type=lambda arg: Path(arg).resolve())
    parser.add_argument("--backend", required=True, choices=("cpu","cuda"))
    parser.add_argument("--hydro-only", action="store_true", help="disable self-gravity for both methods")
    parser.add_argument("--methods", nargs="+", choices=RECONSTRUCTION,
                        default=["legacy","hanawa_mullen"], help="methods in the first trial's launch order")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--levels", nargs="+", type=int, default=[2])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--executors", type=int, default=1)
    parser.add_argument("--steps", type=int, help="fixed-timestep mode: total steps including warmup (default 8)")
    parser.add_argument("--warmup", type=int, help="discard full steps ending at a batch boundary (fixed-step default 2, adaptive default 0)")
    parser.add_argument("--dt", type=float, help="size of each fixed timestep (default .001)")
    parser.add_argument("--cfl", type=float, help="base Courant factor (adaptive default .4, fixed-step default 1)")
    parser.add_argument("--end-time", type=float, help="measure adaptive steps through this time using the solver CFL")
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    args.hm_executable = args.hm_executable or args.executable
    if args.end_time is None:
        args.cfl = 1. if args.cfl is None else args.cfl
        args.steps = 8 if args.steps is None else args.steps
        args.dt = .001 if args.dt is None else args.dt
        args.warmup = 2 if args.warmup is None else args.warmup
        if args.steps < 2 or args.steps <= args.warmup or not 0 < args.dt < math.inf:
            parser.error("fixed stepping requires a positive dt, at least two steps and more steps than warmup")
    else:
        args.cfl = .4 if args.cfl is None else args.cfl
        if not 0 < args.end_time < math.inf or args.steps is not None or args.dt is not None:
            parser.error("--end-time requires a positive end time and is incompatible with --steps and --dt")
        args.warmup = 0 if args.warmup is None else args.warmup
    if (len(set(args.methods)) != len(args.methods) or min(args.levels)<0 or len(set(args.levels))!=len(args.levels) or
            args.warmup<0 or not 0<args.cfl<math.inf or min(args.threads,args.trials,args.batch,args.executors)<1):
        parser.error("invalid mesh, run count, warmup or base CFL")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("--output must be an empty directory")
    config = {key:str(val) if isinstance(val,Path) else val for key,val in vars(args).items()}
    builds = {str(p):build_info(p) for p in {args.executable,args.hm_executable}}
    (args.output/"run.json").write_text(json.dumps({"options":config,"builds":builds,"host":socket.gethostname()},
                                                   indent=2)+"\n")
    trials = []
    for level in args.levels:
        for trial in range(args.trials):
            first = trial % len(args.methods)
            for method in args.methods[first:] + args.methods[:first]:
                run = args.output / f"level{level}-trial{trial+1}-{method}"
                run.mkdir()
                cmd = command(args,method,level)
                (run/"command.json").write_text(json.dumps(cmd,indent=2)+"\n")
                env = dict(os.environ,OMP_NUM_THREADS="1")
                if args.backend=="cuda":
                    env["CUDA_DISABLE_PTX_JIT"]="1"
                start = time.monotonic()
                with (run/"solver.log").open("w") as log:
                    status = subprocess.run(cmd,cwd=run,stdout=log,stderr=subprocess.STDOUT,env=env).returncode
                wall = time.monotonic()-start
                require(status==0,f"{method} exited {status}; inspect {run/'solver.log'}")
                try:
                    metrics = read_metrics(run,args,method,level)
                except (ValueError,KeyError,OSError,IndexError) as exc:
                    raise ValueError(f"{run}: {exc}") from exc
                metrics.update(method=method,level=level,trial=trial+1,process_seconds=wall)
                (run/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
                trials.append(metrics)
                print(f"{args.backend} {method} {8*2**level}^3 trial {trial+1}: "
                      f"{metrics['seconds_per_step']:.6g} s/step, {metrics['steps']} steps, {metrics['advance_seconds']:.6g} s timed",flush=True)
    with (args.output/"summary.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("backend","cells_per_axis","method","trials","min_s_step","median_s_step",
                         "max_s_step","median_amortized_s_rk_stage","median_gpu_batch","hm_over_legacy_step_time",
                         "gravity","median_advance_s","median_measured_steps","median_peak_courant"))
        for level in args.levels:
            medians = {m:statistics.median(t["seconds_per_step"] for t in trials if t["level"]==level and t["method"]==m)
                       for m in args.methods}
            for method in args.methods:
                subset=[t for t in trials if t["method"]==method and t["level"]==level]
                values=[t["seconds_per_step"] for t in subset]
                batches=[t["mean_gpu_batch"] for t in subset if t["mean_gpu_batch"] is not None]
                comparison = "hanawa_mullen" if method == "legacy" else method
                ratio = medians[comparison]/medians["legacy"] if comparison in medians and "legacy" in medians else ""
                writer.writerow((args.backend,8*2**level,method,len(values),min(values),medians[method],
                                 max(values),medians[method]/STAGES[method],statistics.median(batches) if batches else "",
                                 ratio,gravity_backend(args,method),statistics.median(t["advance_seconds"] for t in subset),
                                 statistics.median(t["measured_steps"] for t in subset),
                                 statistics.median(t["peak_reported_courant"] for t in subset)))


if __name__=="__main__":
    main()
