# Distributed under the Boost Software License, Version 1.0.
"""Single-block production timestepping and checkpoint-option integration test."""
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def solve(executable, directory, *options):
    directory.mkdir()
    cmd = [executable, "--hpx:threads=1", "--hpx:bind=none", "--gravity=off",
           "--min_level=0", "--max_level=0", "--reconstruct=weno1",
           "--hydro_host_kernel_type=LEGACY", "--hydro_device_kernel_type=OFF",
           "--disable_diagnostics=on", "--stop_time=1", "--xscale=1",
           "--cfl=0.16666666666666666", *options]
    result = subprocess.run(cmd, cwd=directory, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, timeout=25)
    if result.returncode or not (directory / "final.silo").is_file():
        raise RuntimeError(result.stdout)
    steps = {}
    for line in result.stdout.splitlines():
        match = re.fullmatch(r"(\d+) ([0-9.eE+-]+) ([0-9.eE+-]+) [0-9.eE+-]+ [0-9.eE+-]+", line)
        if match:
            number, time, dt = match.groups()
            steps[int(number)] = float(time), float(dt)
    if not steps or steps[max(steps)][0] != 1 or any(dt <= 0 for _, dt in steps.values()):
        raise AssertionError(("Expected positive steps ending at the requested time", steps))
    return result.stdout, steps


def main():
    executable = str(Path(sys.argv[1]).resolve())
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        _, rk3 = solve(executable, work / "rk3", "--problem=sod", "--time_integrator=rk3")
        _, rk4 = solve(executable, work / "rk4", "--problem=sod", "--time_integrator=rk4")
        if not math.isclose(rk4[1][1], 6 * rk3[1][1], rel_tol=2e-6) or len(rk4) >= len(rk3):
            raise AssertionError(("Unexpected SSPRK(10,4) timestep", rk3[1], rk4[1]))
        checkpoint = "--restart_filename=" + str(work / "rk4" / "X.0.silo")
        restored_log, restored = solve(executable, work / "restart", checkpoint)
        if "time_integrator = RK4" not in restored_log or restored != rk4:
            raise AssertionError("Restart did not reproduce the stored RK4 steps")
        override_log, override = solve(executable, work / "override", checkpoint, "--time_integrator=rk3")
        if "time_integrator = RK3" not in override_log or override != rk3:
            raise AssertionError("Explicit RK3 did not override the checkpoint")


if __name__ == "__main__":
    main()
