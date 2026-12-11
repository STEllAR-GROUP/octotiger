"""Exercise the Pan DG update on Octo-Tiger's eight-leaf tree and native multigrid hierarchy."""
import argparse
import math
from pathlib import Path
import re
import subprocess
import tempfile


def checked(command, cwd=None):
    result = subprocess.run(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        raise RuntimeError(f"{command} exited with {result.returncode}\n{result.stdout}")
    return result.stdout


def metrics(checker, first, last):
    row = checked([checker, first, last])
    values = dict((key, float(value)) for key, value in re.findall(r"(\w+)=([^\s]+)", row))
    if not values or not all(math.isfinite(x) for x in values.values()):
        raise ValueError(f"Invalid Silo measurements: {row}")
    return values


def validate(config):
    if config.cuda:
        probe = subprocess.run([config.checker, "--has-cuda"])
        if probe.returncode:
            return probe.returncode
    dt = 0.0005
    flags = ["--hpx:threads=2", "--hpx:bind=none", "--min_level=1", "--max_level=1",
             "--gravity=multigrid", "--hydro_reconstruction=pan_dg", f"--hard_dt={dt}",
             "--xscale=1", "--odt=0.001", "--disable_diagnostics=on"]
    if config.cuda:
        flags += ["--hydro_device_kernel_type=CUDA", "--multigrid_cuda=on"]
    prefix = config.mpi or []
    if prefix:
        flags += ["--hpx:localities=2", "--hpx:ini=hpx.parcel.mpi.enable!=1"]

    def run(work, problem, steps, restart=None):
        work.mkdir()
        # Octo-Tiger numbers stop_step from zero within each invocation.
        count = steps - (2 if restart else 0)
        cmd = prefix + [config.octotiger, f"--problem={problem}", *flags,
                        f"--stop_time={steps * dt}", f"--stop_step={count - 1}"]
        if restart:
            cmd.append(f"--restart_filename={restart}")
        output = checked(cmd, work)
        lines = [row for row in output.splitlines() if "pan_boundary_energy=" in row]
        if not lines:
            raise ValueError(f"Missing Pan/MG evolution diagnostics\n{output}")
        return sum(float(re.search(r"pan_boundary_energy=([^\s]+)", row)[1]) for row in lines)

    with tempfile.TemporaryDirectory(prefix="octotiger-pan-mg-") as temp:
        root = Path(temp)
        for moving, problem in enumerate(("PAN_HYDROSTATIC", "PAN_PERTURBED")):
            work = root / problem
            outward = run(work, problem, 4)
            m = metrics(config.checker, work / "X.0.silo", work / "final.silo")
            print(problem, m, "outward_energy", outward, flush=True)
            if abs(m["time"] - 4 * dt) > 5e-12 or abs(m["initial_time"]) > 5e-12:
                raise ValueError("Simulation did not complete four fixed steps")
            if m["egas_range"] < 1e-3 or m["binding"] >= -1e-3:
                raise ValueError("Expected a resolved, self-gravitating pressure profile")
            if abs(m["mass_change"]) > 1e-11 * abs(m["mass"]):
                raise ValueError("Mass drift at reflecting boundaries")
            if abs(m["outflow_change"] - outward) > 2e-13:
                raise ValueError("Checkpoint missed boundary energy from a Runge–Kutta stage")
            budget = m["gas_change"] + m["binding_change"] + m["outflow_change"]
            if not math.isfinite(budget) or abs(budget) > 2e-13 * max(1, abs(m["gas"])):
                raise ValueError(f"Energy budget residual {budget}")
            if not moving:
                if m["modal_drift"] > 2e-11:
                    raise ValueError("Hydrostatic imbalance in the P3 coefficients")
            else:
                if m["modal_drift"] <= 1e-6 or abs(m["binding_change"]) <= 1e-8 or abs(m["gas_change"]) <= 1e-8:
                    raise ValueError("Expected evolving gas and binding energies")
                # Compare checkpoints from the full run and a two-step restart.
                split = root / "split"
                run(split, problem, 2)
                resumed = root / "resumed"
                run(resumed, problem, 4, split / "final.silo")
                r = metrics(config.checker, work / "final.silo", resumed / "final.silo")
                if abs(r["time"] - 4 * dt) > 5e-12 or r["modal_drift"] > 3e-11 or abs(r["outflow_change"]) > 2e-13:
                    raise ValueError(f"Restart lost DG information: {r}")
                print("restart modal difference", r["modal_drift"], flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("octotiger", type=Path)
    parser.add_argument("checker", type=Path)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--mpi", nargs=argparse.REMAINDER, help="two-rank MPI launcher command and flags")
    args = parser.parse_args()
    args.octotiger = args.octotiger.resolve()
    args.checker = args.checker.resolve()
    raise SystemExit(validate(args))
