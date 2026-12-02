"""Run 18 single-block solves inside one exclusive group on one physical CPU."""
import csv
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys

base=Path(__file__).resolve().parent
build=Path(sys.argv[1]).resolve(strict=True)
cpu=int(sys.argv[2]) if len(sys.argv)>2 else 18
lockpath=Path("/tmp/mrcharlie-benchmark.lock")
binary=base/"block8"
source=re.search(r'UNITIGER_GIT_REVISION "([0-9a-f]{40})"',(build/"unitiger_revision.hpp").read_text()).group(1)
env={**os.environ,"OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
jobs=[("wd","weno3"),("ipr","legacy"),("wd","weno4"),("ipr","weno3"),("wd","legacy"),("ipr","weno4")]
runs=[]
with lockpath.open("a") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    moment=dt.datetime.now().astimezone()
    prefix="unitiger-eos-block8-"+moment.strftime("%Y-%m-%d_%H%M%S")
    csvpath=base/(prefix+".csv")
    with csvpath.open("x") as f:
        writer=None
        for trial in range(3):
            for eos,scheme in jobs[trial*2:]+jobs[:trial*2]:
                args=["taskset","-c",str(cpu),str(binary),eos,scheme]
                call=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env,check=True)
                matched=[line.split() for line in call.stdout.splitlines() if line.startswith("BLOCK8 ")]
                row,=matched
                tag,revision,material,reconstruction,integrator,riemann,width,layout,steps,t,hydro,total,hll,exact,error=row
                assert revision==source and material==eos and reconstruction==scheme and float(t)==1.
                record=dict(trial=trial+1,eos=eos,reconstruction=scheme,integrator=integrator,riemann=riemann,
                            simd_width=int(width),simd_layout=layout,steps=int(steps),t=float(t),hydro_s=float(hydro),
                            evolution_s=float(total),hll=int(hll),exact=int(exact),density_L1=float(error))
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
                f.flush()
                runs.append(record)
                print(trial+1,eos,scheme,hydro,total,flush=True)
def sha(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
model=next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name"))
meta=dict(revision=source,host=platform.node(),cpu=cpu,cpu_model=model,timestamp=moment.isoformat(),logical_siblings=Path(
    f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip(),
    exclusive_lock=str(lockpath),driver_sha256=sha(binary),unitiger_sha256=sha(build/"unitiger"),
    solver_object_sha256=sha(build/"CMakeFiles/unitiger.dir/src/unitiger/mms_solver.cpp.o"),trials=3,
    raw=csvpath.name,driver_source_sha256=sha(base/"block8.cpp"),compile_helper_sha256=sha(base/"build.py"),
    benchmark_runner_sha256=sha(base/"bench.py"),build_command=f"python3 build.py {build}",
    run_command=f"python3 bench.py {build} {cpu}")
lines=["Single 8³ periodic Unitiger MMS block, final time 1",f"Git revision {source}",f"Started {moment.isoformat()}",
       f"Host {meta['host']}, {model}, one worker on logical CPU {cpu}, SMT sibling list {meta['logical_siblings']}.",
       f"CWENO resolves native SIMD width {next(r['simd_width'] for r in runs if r['reconstruction']=='weno3')}, face layout {next(r['simd_layout'] for r in runs if r['reconstruction']=='weno3')}.",
       "Three interleaved trials per configuration, one process at a time under the exclusive MrCharlie benchmark lock.",
       "Hydro measures reconstruction and flux calls. Evolution also includes the manufactured forcing, ghost fills and RK updates.",
       "Seconds are medians for the complete run to t=1. RK3 full-step CFL 1/6 and RK4 full-step CFL 1.",
       "",f"{'EOS':4} {'Reconstruction':15} {'RK':4} {'Riemann':9} {'Steps':>5} {'Hydro (s)':>11} {'Evolution (s)':>14} {'HLL':>6} {'Exact':>6} {'Hydro vs PPM':>13} {'Evol vs PPM':>12}"]
for eos in ("wd","ipr"):
    by={s:[r for r in runs if r["eos"]==eos and r["reconstruction"]==s] for s in ("legacy","weno3","weno4")}
    baseline_h=statistics.median(r["hydro_s"] for r in by["legacy"])
    baseline_e=statistics.median(r["evolution_s"] for r in by["legacy"])
    for s,group in by.items():
        assert len(group)==3
        assert len({(r["steps"],r["density_L1"],r["hll"],r["exact"]) for r in group})==1
        sample=group[0]
        h=statistics.median(r["hydro_s"] for r in group)
        e=statistics.median(r["evolution_s"] for r in group)
        hll,exact=(str(sample["hll"]),str(sample["exact"])) if s!="legacy" else ("n/a","n/a")
        lines.append(f"{eos:4} {s:15} {sample['integrator']:4} {sample['riemann']:9} {sample['steps']:5d} {h:11.6f} {e:14.6f} {hll:>6} {exact:>6} {baseline_h/h:12.3f}x {baseline_e/e:11.3f}x")
lines.extend(["","Ratios above 1 indicate shorter elapsed times than legacy PPM/RK3 with its legacy flux.",
              f"Raw trial values in {csvpath.name}.", "The run_grid(8, 1.0, ...) driver links the final CMake-built MMS solver object and resolves the build's native SIMD defaults.",
              "Reproduction sources next to this report: block8.cpp, build.py and bench.py.",
              "From their directory on this host, run",meta["build_command"],meta["run_command"],
              "Use the path to an equivalent CMake build of the recorded revision on other machines."])
report=base/(prefix+".txt")
report.write_text("\n".join(lines)+"\n")
(base/(prefix+".json")).write_text(json.dumps(meta,indent=2)+"\n")
print(report)

