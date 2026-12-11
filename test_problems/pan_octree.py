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
    row = checked([checker, first, last, "--check-nodes"])
    values = dict((key, float(value)) for key, value in re.findall(r"(\w+)=([^\s]+)", row))
    if not values or not all(math.isfinite(x) for x in values.values()):
        raise ValueError(f"Invalid Silo measurements: {row}")
    return values


def adaptive_star(config, work):
    dt = 5e-5
    flags = ["--hpx:threads=1", "--hpx:bind=none", "--problem=STAR", "--gravity=multigrid",
             "--hydro_reconstruction=pan_dg", "--pan_equilibrium_initial=on", "--pan_oe=on",
             "--reflect_bc=off", "--min_level=1", "--max_level=2", "--unigrid=off",
             "--cfl=0.4", f"--hard_dt={dt}", f"--odt={5*dt}", f"--stop_time={6*dt}",
             "--stop_step=5", "--star_cell_average=on", "--star_fixed_refinement=on",
             "--xscale=1", "--star_xcenter=0.45", "--star_ycenter=0.45", "--star_zcenter=0.45",
             "--star_rho_center=1", "--star_rmax=0.36", "--star_alpha=0.098526", "--star_dr=0.002",
             "--star_n=1.5", "--star_rho_out=1e-5", "--star_egas_out=1e-7",
             "--refinement_floor=0.02", "--ngrids=2", "--disable_diagnostics=on"]
    # This target raises the density threshold above the peak after step five.
    # Exactly one initially refined octant must coarsen before step six.
    if config.cuda:
        flags.extend(["--hydro_device_kernel_type=CUDA", "--multigrid_cuda=on"])
    log = checked([config.octotiger, *flags], work)
    if not re.search(r"Pan DG step 5 ", log) or not re.search(r"Pan DG step 6 ", log):
        raise ValueError(f"STAR did not advance across the regrid\n{log}")
    remap = metrics(config.checker, work / "X.0.silo", work / "X.1.silo")
    if remap["leaves"] != 8 or remap["time"] != 5*dt:
        raise ValueError("Expected the intermediate checkpoint immediately after coarsening")
    m = metrics(config.checker, work / "X.0.silo", work / "final.silo")
    print("STAR AMR", m, flush=True)
    if (abs(m["time"]-6*dt) > 1e-13 or m["initial_levels"] != 2 or m["levels"] != 1
            or m["initial_leaves"] != 15 or m["leaves"] != 8 or m["common_leaves"] != 7):
        raise ValueError("Expected a 15-to-8-leaf topology change after five steps")
    if abs(m["binding_correction"]) < 1e-6*abs(m["binding"]):
        raise ValueError("Expected a resolved contribution from the nonconstant binding-energy modes")
    if m["max_high_mode"] <= 0 or abs(m["modal_mass_error"]) > 1e-13*m["mass"]:
        raise ValueError("Incorrect P3 checkpoint after topology change")
    mass_budget = m["mass_change"] + m["mass_outflow_change"]
    energy_budget = m["gas_change"] + m["binding_change"] + m["outflow_change"]
    if abs(mass_budget) > 1e-11*abs(m["mass"]) or abs(energy_budget) > 1e-10*abs(m["gas"]):
        raise ValueError(f"AMR STAR budget mass {mass_budget}, energy {energy_budget}")


def dual_restart(config, root):
    dt = 1.e-4
    def run(name, steps, split=None):
        directory = root / name
        directory.mkdir()
        flags = ["--hpx:threads=1", "--hpx:bind=none", "--problem=SOD", "--gravity=multigrid",
                 "--hydro_reconstruction=pan_dg", "--min_level=0", "--max_level=0", "--unigrid=on",
                 "--disable_diagnostics=on", "--disable_analytic=on", "--xscale=1",
                 f"--hard_dt={dt}", f"--odt={2*dt}", f"--stop_time={steps*dt}",
                 f"--stop_step={steps-(2 if split else 0)-1}"]
        if split:
            flags.append(f"--restart_filename={split}")
        else:
            # Force actual use of the transported tracer and prevent synchronization
            # from masking the loss of a high mode on restart.
            flags += ["--dual_energy_sw1=1", "--dual_energy_sw2=1", "--pan_equilibrium_initial=off"]
        checked([config.octotiger, *flags], directory)
        return directory / "final.silo"

    full = run("full", 4)
    resumed = run("resumed", 4, run("split", 2))
    saved = metrics(config.checker, full, resumed)
    budget = metrics(config.checker, root / "full" / "X.0.silo", full)
    if (abs(saved["time"]-4*dt) > 1.e-15 or saved["modal_drift"] > 3.e-11
            or saved["min_node_tau"] <= 0 or saved["tracer_means"] != saved["cells"]
            or abs(budget["energy_plus_outflow_change"]) > 3.e-12):
        raise ValueError(f"Incorrect dual-energy evolution or restart: {saved}, {budget}")
    print("dual-energy restart", saved, "energy budget", budget["energy_plus_outflow_change"], flush=True)


def validate(config):
    if config.cuda:
        probe = subprocess.run([config.checker, "--has-cuda"])
        if probe.returncode:
            return probe.returncode
    if config.dual_restart:
        with tempfile.TemporaryDirectory(prefix="octotiger-pan-dual-") as temp:
            dual_restart(config, Path(temp))
        return 0
    if config.amr_star:
        with tempfile.TemporaryDirectory(prefix="octotiger-pan-amr-") as temp:
            adaptive_star(config, Path(temp))
        return 0
    dt = 0.0005
    target_steps = 2 if config.fv else 4
    level = 0 if config.fv else 1
    leaves = 8**level
    flags = ["--hpx:threads=2", "--hpx:bind=none", f"--min_level={level}", f"--max_level={level}",
             "--gravity=multigrid", "--hydro_reconstruction=pan_dg", f"--hard_dt={dt}",
             "--xscale=1", "--disable_diagnostics=on"]
    if config.cuda:
        flags += ["--hydro_device_kernel_type=CUDA", "--multigrid_cuda=on"]
    prefix = config.mpi or []
    if prefix:
        flags += ["--hpx:localities=2", "--hpx:ini=hpx.parcel.mpi.enable!=1"]

    def run(work, problem, steps, restart=None, force_fv=True, restart_step=2):
        work.mkdir()
        # Octo-Tiger numbers stop_step from zero within each invocation.
        count = steps - (restart_step if restart else 0)
        cmd = prefix + [config.octotiger, f"--problem={problem}", *flags,
                        f"--stop_time={steps * dt}", f"--stop_step={max(1, count - 1)}"]
        if count == 1:
            # An Octo-Tiger zero stop_step is initialization only. Request a
            # one-step batch; hard_dt still sets the actual physical timestep.
            cmd.append("--cfl=2")
        # Exercise both explicit and inherited output cadence across a restart.
        cadence = dt if restart and not config.fv else 2*dt
        if not restart or not config.fv:
            cmd.append(f"--odt={cadence}")
        if config.fv and not restart:
            cmd.append("--pan_fallback=always" if force_fv else "--pan_fallback=off")
        if config.nodes and not restart:
            cmd.append(f"--pan_nodes={config.nodes}")
        if config.limiter and not restart:
            cmd.append(f"--pan_limiter={config.limiter}")
        if config.integrator and not restart:
            cmd.append(f"--pan_integrator={config.integrator}")
        if restart:
            cmd.append(f"--restart_filename={restart}")
        output = checked(cmd, work)
        measured = re.search(r"OMEGA = [^,]+, output_dt = (\S+)", output)
        if measured is None or not math.isclose(float(measured[1]), cadence):
            raise ValueError(f"Expected runtime checkpoint interval {cadence} for {work.name}")
        expected = {"pan_integrator": config.integrator or "ssprk3", "pan_nodes": config.nodes or "legendre",
                    "pan_limiter": config.limiter or "oe", "pan_fallback": "always" if config.fv and force_fv else "off"}
        for name, value in expected.items():
            if not re.search(rf"^\s*{name} = {value}\s*$", output, re.MULTILINE):
                raise ValueError(f"Expected {name}={value} for {work.name}")
        lines = [row for row in output.splitlines() if "pan_boundary_energy=" in row]
        if not lines:
            raise ValueError(f"Missing Pan/MG evolution diagnostics\n{output}")
        return sum(float(re.search(r"pan_boundary_energy=([^\s]+)", row)[1]) for row in lines)

    with tempfile.TemporaryDirectory(prefix="octotiger-pan-mg-") as temp:
        root = Path(temp)
        for moving, problem in enumerate(("PAN_HYDROSTATIC", "PAN_PERTURBED")):
            work = root / problem
            steps = 1 if config.fv and not moving else target_steps
            outward = run(work, problem, steps)
            m = metrics(config.checker, work / "X.0.silo", work / "final.silo")
            print(problem, m, "outward_energy", outward, flush=True)
            if m["initial_leaves"] != leaves or m["leaves"] != leaves or m["common_leaves"] != leaves:
                raise ValueError(f"Expected the same {leaves} leaves in the uniform test")
            if abs(m["time"] - steps * dt) > 5e-12 or abs(m["initial_time"]) > 5e-12:
                raise ValueError(f"Simulation did not complete {steps} fixed steps")
            if m["egas_range"] < 1e-3 or m["binding"] >= -1e-3:
                raise ValueError("Expected a resolved, self-gravitating pressure profile")
            if abs(m["mass_change"]) > 1e-11 * abs(m["mass"]):
                raise ValueError("Mass drift at reflecting boundaries")
            if abs(m["outflow_change"] - outward) > 2e-13:
                raise ValueError("Checkpoint and time-integrated boundary energy disagree")
            budget = m["gas_change"] + m["binding_change"] + m["outflow_change"]
            if not math.isfinite(budget) or abs(budget) > 2e-13 * max(1, abs(m["gas"])):
                raise ValueError(f"Energy budget residual {budget}")
            if not moving:
                if m["modal_drift"] > 2e-11:
                    raise ValueError("Hydrostatic imbalance in the P3 coefficients")
            else:
                if m["modal_drift"] <= 1e-6 or abs(m["binding_change"]) <= 1e-8 or abs(m["gas_change"]) <= 1e-8:
                    raise ValueError("Expected evolving gas and binding energies")
                if config.fv:
                    control = root / "dg"
                    run(control, problem, target_steps, force_fv=False)
                    difference = metrics(config.checker, control / "final.silo", work / "final.silo")
                    if difference["modal_drift"] <= 1e-8:
                        raise ValueError("Forced FV produced the same moving solution as pure DG")
                    print("forced-FV versus DG modal difference", difference["modal_drift"], flush=True)
                    resumed = root / "resumed-fv"
                    split = root / "split-fv"
                    run(split, problem, 1)
                    run(resumed, problem, 2, split / "final.silo", restart_step=1)
                    saved = metrics(config.checker, work / "final.silo", resumed / "final.silo")
                    if (abs(saved["time"] - 2*dt) > 5e-12 or saved["modal_drift"] > 3e-11
                            or saved["fv_common"] != saved["cells"] or saved["fv_drift"] > 3e-11
                            or abs(saved["outflow_change"]) > 2e-13):
                        raise ValueError(f"Restart lost a retained FV state: {saved}")
                    print("restart maximum subcell difference", saved["fv_drift"], flush=True)
                    continue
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
    parser.add_argument("--dual-restart", action="store_true")
    parser.add_argument("--amr-star", action="store_true")
    parser.add_argument("--integrator", choices=("ssprk54", "ssprk104", "ader"))
    parser.add_argument("--nodes", choices=("legendre", "lobatto"))
    parser.add_argument("--limiter", choices=("none", "oe", "linear"))
    parser.add_argument("--fv", action="store_true", help="one-block forced finite-volume test against a DG control")
    parser.add_argument("--mpi", nargs=argparse.REMAINDER, help="two-rank MPI launcher command and flags")
    args = parser.parse_args()
    args.octotiger = args.octotiger.resolve()
    args.checker = args.checker.resolve()
    raise SystemExit(validate(args))
