# Copyright (c) 2026 AUTHORS
# Distributed under the Boost Software License, Version 1.0.
"""Exercise the application through real SILO files with no reference snapshots."""

import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time


case, executable, checker, width = sys.argv[1:]
common = ["--disable_analytic=on", "--disable_diagnostics=on", "--idle_rates=off",
          "--hydro_host_kernel_type=LEGACY", "--hydro_device_kernel_type=OFF",
          "--number_gpus=0"]
sod = ["--problem=sod", "--gravity=off", "--unigrid=on", "--hard_dt=0.0001",
       "--stop_time=1"]
rewrite = "--rewrite_silo=on"


def run(directory, *args, level=1, steps=2, error=None):
    directory.mkdir(parents=True, exist_ok=True)
    options = [f"--min_level={level}", f"--max_level={level}", f"--stop_step={steps-1}"]
    command = [executable, "--hpx:threads=2", *common, *options, *args]
    result = subprocess.run(command, cwd=directory, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, timeout=75)
    if error is None:
        success = result.returncode == 0
    else:
        success = result.returncode != 0 and error in result.stdout
    if not success:
        raise RuntimeError(f"{command} exited {result.returncode}, expected "
                           f"{error or 'success'}\n{result.stdout}")


def check(mode, *paths):
    subprocess.run([checker, mode, width, *paths], check=True)


def roundtrip(directory, filename, mode, *options, level=1):
    # Keep the original master and all its group files intact.
    (directory / "copy").mkdir()
    run(directory, *options, rewrite, f"--restart_filename={filename}",
        "--datadir=copy/", level=level)
    check(mode, directory / filename, directory / "copy/X.0.silo")


def radiation(root):
    options = [*sod, "--sod_theta=23", "--sod_phi=61", "--radiation=on", "--rad_implicit=off"]
    run(root, *options)
    roundtrip(root, "final.silo", "radiation", *options)
    run(root / "full", *options, steps=4)
    run(root / "resume", *options, "--restart_filename=../final.silo")
    check("evolved", root / "full/final.silo", root / "resume/final.silo")
    # A restart at t=0 still has data to prolong into newly created children.
    run(root / "initial", *options, rewrite, level=0)
    run(root / "refined", *options, rewrite, "--extra_regrid=1",
        "--restart_filename=../initial/X.0.silo")
    check("refined", root / "refined/X.0.silo")


def wd(root):
    config = Path(__file__).resolve().parents[1] / "wd_equilibrium/equilibrium.ini"
    for name, flag in [("cold", "off"), ("wd_radiation", "on")]:
        options = [f"--config_file={config}", f"--radiation={flag}"]
        run(root / name, *options, rewrite)
        if flag == "on":
            check("seed", root / name / "X.0.silo.data/0.silo")
        roundtrip(root / name, "X.0.silo", name, *options)
    # Both initial states must describe the same physical star in CGS.
    check("physical", root / "cold/X.0.silo", root / "wd_radiation/X.0.silo")


def paths(root):
    # Identical block names and dimensions, different data. A wrong directory
    # can therefore load successfully and silently substitute the other run.
    run(root / "a", *sod, "--sod_theta=23", "--sod_phi=61")
    run(root / "b", *sod, "--sod_theta=77", "--sod_phi=124")
    run(root / "b", *sod, rewrite, "--restart_filename=../a/final.silo")
    check("hydro", root / "a/final.silo", root / "b/X.0.silo")


def phase(root):
    # Between steps two and four the true phase is below the cutoff in turns,
    # while interpreting the saved seconds as turns would switch driving off.
    options = [*sod, "--omega=1", "--entropy_driving_rate=1", "--entropy_driving_time=0.0001"]
    run(root / "full", *options, steps=4)
    run(root / "half", *options)
    run(root / "resume", *options, f"--restart_filename={root}/half/final.silo")
    check("phase", root / "full/final.silo", root / "resume/final.silo")


def single_block(root):
    run(root, *sod, level=0)
    check("root", root / "final.silo")
    roundtrip(root, "final.silo", "hydro", *sod, level=0)


def dimensions(root):
    run(root, *sod, rewrite, level=0)
    for size in (int(width) - 1, int(width) + 1):
        dest = root / str(size)
        (dest / "X.0.silo.data").mkdir(parents=True)
        shutil.copyfile(root / "X.0.silo", dest / "X.0.silo")
        subprocess.run([checker, "wrong_width", str(size), dest / "X.0.silo.data/0.silo"],
                       check=True)
        run(dest, *sod, "--restart_filename=X.0.silo", level=0,
            error="Incompatible SILO block dimensions")


def groups(root):
    for count in (0, -2):
        run(root, *sod, rewrite, f"--silo_num_groups={count}", error="silo_num_groups must be")
        if list(root.glob("*.silo")):
            raise RuntimeError("Published a master with an invalid group count")


def output(root):
    (root / "out").mkdir()
    # Include an asynchronous intermediate snapshot before the blocking final
    # one. Reopen every multimesh and verify a zone count for each current leaf.
    run(root, *sod, "--odt=0.0001",
        "--datadir=out", "--cfl=0.4", steps=6)
    for name in ["X.0.silo", "X.1.silo", "final.silo"]:
        check("zones", root / "out" / name)
    # A failed group creation must never be followed by publishing its master.
    (root / "X.0.silo.data/0.silo").mkdir(parents=True)
    run(root, *sod, rewrite, error="Unable to open SILO output file")
    if (root / "X.0.silo").exists():
        raise RuntimeError("Published a checkpoint after a group write failed")


def two_localities(root, level, *args):
    root.mkdir(exist_ok=True)
    with socket.socket() as first, socket.socket() as second:
        first.bind(("127.0.0.1", 0))
        second.bind(("127.0.0.1", 0))
        ports = [s.getsockname()[1] for s in (first, second)]
    command = [executable, "--hpx:threads=1", "--hpx:localities=2",
               f"--hpx:agas=127.0.0.1:{ports[0]}", "--hpx:ini=hpx.parcel.bootstrap=tcp",
               "--hpx:ini=hpx.parcel.tcp.enable=1", "--hpx:ini=hpx.parcel.mpi.enable!=0",
               "--hpx:ini=hpx.parcel.lci.enable!=0", "--hpx:ini=hpx.parcel.lcw.enable!=0",
               *common, *sod, f"--min_level={level}", f"--max_level={level}", rewrite, *args]
    processes = []
    try:
        for role, port in zip(["console", "worker"], ports):
            processes.append(subprocess.Popen([*command, f"--hpx:{role}",
                                                f"--hpx:hpx=127.0.0.1:{port}"], cwd=root))
        deadline = time.monotonic() + 75
        while any(p.poll() is None for p in processes):
            if any(p.returncode for p in processes) or time.monotonic() > deadline:
                raise RuntimeError("Distributed output failed or timed out")
            time.sleep(0.05)
        if any(p.returncode for p in processes):
            raise RuntimeError("Distributed output failed")
    finally:
        for p in processes:
            if p.poll() is None:
                p.kill()
            p.wait()


def distributed(root):
    # First an idle worker, then distribute a single-file radiation checkpoint
    # between two active localities and read it back on one.
    two_localities(root, 0)
    check("root", root / "X.0.silo")
    options = ["--sod_theta=23", "--sod_phi=61", "--radiation=on", "--rad_implicit=off"]
    run(root / "one", *sod, *options)
    two_localities(root / "two", 1, *options, "--restart_filename=../one/final.silo")
    check("radiation", root / "one/final.silo", root / "two/X.0.silo")
    roundtrip(root / "two", "X.0.silo", "radiation", *sod, *options)


if os.name == "posix":
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

os.environ["HPX_COMMANDLINE_OPTIONS"] = "--hpx:ini=hpx.bind!=none"
os.environ["HPX_NUM_WORKER_THREADS"] = "1" if case == "distributed" else "2"
cases = {"radiation": radiation, "wd": wd, "paths": paths, "phase": phase,
         "root": single_block, "dimensions": dimensions, "groups": groups,
         "output": output, "distributed": distributed}
with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
    cases[case](Path(directory).resolve())
