# Copyright (c) 2026 AUTHORS
# Distributed under the Boost Software License, Version 1.0.

import math
from pathlib import Path
import re
import struct
import subprocess  # nosec B404 - CTest runs the locally built executable.
import sys
import tempfile


def run(binary, directory, *args, error=None, stop_time=0.001):
    # CTest supplies the resolved target path. Pass arguments directly, without a shell.
    result = subprocess.run(  # nosec B603
        [binary, *args, *(("--stop-time", str(stop_time)) if stop_time is not None else ())],
        cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    if (result.returncode == 0) != (error is None):
        raise RuntimeError(f"Unitiger {args} exited {result.returncode}\n{result.stdout}")
    if error is not None and error.lower() not in result.stdout.lower():
        raise RuntimeError(f"Expected {error!r} in Unitiger diagnostic\n{result.stdout}")
    return result.stdout


def check_evolution(directory, problem):
    lines = (directory / "mags.dat").read_text().splitlines()
    initial, final = [tuple(map(float, line.split())) for line in lines]
    if initial[0] != 0 or final[0] != 0.001:
        raise RuntimeError(f"Unexpected snapshot times {initial[0]} and {final[0]}")
    for row in (initial, final):
        if not all(map(math.isfinite, row)) or row[1] <= 0:
            raise RuntimeError(f"Invalid field magnitudes {row}")
    # The periodic contact wave has unit integrated density and velocity 10.
    if problem == "contact":
        for row in (initial, final):
            if not math.isclose(row[1], 1.0, rel_tol=1e-6) or not math.isclose(row[5], 10.0, rel_tol=1e-6):
                raise RuntimeError(f"Unexpected contact mass or momentum {row[1]}, {row[5]}")
    elif initial[1:] == final[1:]:
        raise RuntimeError(f"{problem} fields did not evolve")
    if problem == "kh" and not math.isclose(initial[3], 2.5 ** (1 / 1.4), rel_tol=1e-6):
        raise RuntimeError(f"KH tracer inconsistent with unit pressure: {initial[3]}")
    # Sod starts at rest and the pressure jump drives momentum.
    if problem == "sod" and (initial[5] != 0 or final[5] <= 0):
        raise RuntimeError(f"Unexpected Sod x-momentum magnitude {initial[5]} -> {final[5]}")
    for name in ("Y.0.silo", "Y.1.silo"):
        if not (directory / name).stat().st_size:
            raise RuntimeError(f"Empty snapshot {name}")


def check_planar_convergence(binary, directory, problem, spatial="weno3", temporal="rk3"):
    command = [binary, problem]
    if (spatial, temporal) != ("weno3", "rk3"):
        command = [binary, "--" + problem, "--reconstruction=" + spatial, "--time_integrator=" + temporal]
    subprocess.run(command, cwd=directory, check=True)
    report_path, = directory.glob(f"unitiger-{problem}-*.txt")
    report = report_path.read_text()
    if (f"Reconstruction: {spatial}" not in report or f"Time integrator: {temporal}" not in report
            or "Riemann solver: hllc" not in report
            or not report.rstrip().endswith("Study complete.")):
        raise RuntimeError(f"Incomplete {problem} study or incorrect scheme")

    ssp = 6 if temporal == "rk4" else 1
    cfl = ssp/6
    header = re.search(r"^Full-step CFL = (\S+) \(RK3 baseline 1/6, SSP coefficient (\d+)\)\.$",
                       report, re.MULTILINE)
    if not header or float(header[1]) != cfl or int(header[2]) != ssp:
        raise RuntimeError(f"{temporal} report expected full-step CFL {cfl} and SSP coefficient {ssp}")
    grids = (16, 32, 64, 128, 256, 512)
    blocks = report.split("\nGrid ")[1:]
    if len(blocks) != len(grids):
        raise RuntimeError("Expected six planar grid measurements")
    errors = {}
    for cells, block in zip(grids, blocks):
        header, rows = block.split("\n", 1)
        info = re.fullmatch(r"(\d+) cells, ([1-9]\d*) steps, final time (\S+)", header)
        if not info or int(info[1]) != cells or float(info[3]) != 1.0:
            raise RuntimeError(f"Unexpected planar grid or final time in {header!r}")
        if problem == "contact-wave" and cells >= 128:
            # The maximum of |u| + sqrt(gamma*p/rho) occurs at rho=0.9.
            # Allow a step for sampling this maximum and clipping the final dt.
            max_speed = 0.5 + math.sqrt(1.4/0.9)
            expected_steps = math.ceil(cells*max_speed/cfl)
            if abs(int(info[2])-expected_steps) > 1:
                raise RuntimeError(f"{temporal} at CFL {cfl} took {info[2]} steps, expected {expected_steps}")
        if problem != "sod-convergence":
            equilibrium = re.search(r"^Contact equilibrium: max \|p-1\| (\S+), max \|u-0\.5\| (\S+)$",
                                    rows, re.MULTILINE)
            if not equilibrium or not all(0 <= float(v) < 2e-11 for v in equilibrium.groups()):
                raise RuntimeError(f"{problem} disturbed the constant pressure or velocity at {cells} cells")
        for field in ("density", "momentum x", "total gas energy"):
            row = re.search(rf"^{field}\s+(.+)$", rows, re.MULTILINE)
            if not row:
                raise RuntimeError(f"Missing {field} measurement at {cells} cells")
            columns = row[1].split()
            if len(columns) != 12:
                raise RuntimeError(f"Expected six norms and six orders for {field}: {row[1]}")
            norms = tuple(map(float, columns[:6]))
            if len(norms) != 6 or not all(math.isfinite(v) and v > 0 for v in norms):
                raise RuntimeError(f"Invalid {field} error norms at {cells} cells: {norms}")
            errors[cells, field] = norms

        # Dividing the absolute density L1 error by the relative error recovers
        # the exact mass. This also checks the physical cell widths in the reference.
        mass = {"sod-convergence": 2.8125, "contact-discontinuity": 4.0, "contact-wave": 1.0}[problem]
        density = errors[cells, "density"]
        if not math.isclose(density[0]/density[3], mass, rel_tol=2e-5):
            raise RuntimeError(f"{problem} exact mass at {cells} cells differs from {mass}")

    # Over four doublings, require at least a fourfold reduction in L1.
    # Individual rates fluctuate as the shock and contact move between cells.
    for field in ("density", "momentum x", "total gas energy"):
        coarse, fine = errors[32, field], errors[512, field]
        if not (fine[0] < coarse[0]/4 and fine[1] < coarse[1]):
            raise RuntimeError(f"{problem} {field} errors failed to converge: {coarse} -> {fine}")
        if problem == "contact-wave":
            expected = 4 if spatial == "weno4" else 3
            for norm in (0, 1, 2):
                order = math.log2(errors[256, field][norm] / fine[norm])
                if abs(order-expected) >= 0.2:
                    raise RuntimeError(f"{problem} {field} expected order {expected}, measured {order:.2f}")


def check_simd_selection(binary, directory, browser):
    def execute(work, options):
        log = run(binary, work, "sod", *options, stop_time=None)
        selection = re.search(r"^CWENO SIMD width ([1248]), HLLC layout (face4|faces)$", log, re.MULTILINE)
        steps = re.findall(r"^\d+ ([0-9.e+-]+) ([0-9.e+-]+)$", log, re.MULTILINE)
        if not selection or not steps or float(steps[-1][0]) != 1:
            raise RuntimeError(f"Sod did not report a solver selection and reach t=1: {log[-1000:]}")
        snapshots = sorted(work.glob("Y.*.silo"), key=lambda p: int(p.stem.split(".")[1]))
        diagnostics = (work / "mags.dat").read_text().splitlines()
        if not snapshots or len(snapshots) != len(diagnostics) or float(diagnostics[-1].split()[0]) != 1:
            raise RuntimeError("Sod did not write the final snapshot and diagnostics")
        return selection.groups(), steps, snapshots[-1]

    for order in (3, 4):
        # The unqualified Sod run exercises the default WENO3/RK3 selection.
        scheme = [] if order == 3 else ["--reconstruction=weno4", "--time_integrator=rk4"]
        reference = directory / f"weno{order}"
        reference.mkdir()
        selected, steps, snapshot = execute(reference, scheme)
        if selected not in {("8", "faces"), ("4", "face4"), ("2", "face4"), ("1", "face4")}:
            raise RuntimeError(f"Unexpected automatic WENO{order} selection {selected}")
        for w, l in dict.fromkeys([("auto", "auto"), selected, ("1", "auto"),
                                  ("4", "face4"), ("8", "face4"), ("auto", "faces"),
                                  ("2", "face4"), ("8", "faces"), ("1", "faces")]):
            with tempfile.TemporaryDirectory(dir=directory) as temp:
                work = Path(temp)
                actual, other_steps, other_snapshot = execute(work, [
                    *scheme, f"--simd-width={w}", f"--hllc-layout={l}"])
                requested = all(option == "auto" or option == value
                                for option, value in zip((w, l), actual))
                if (not requested or ((w, l) == ("auto", "auto") and actual != selected)
                        or steps != other_steps):
                    raise RuntimeError(f"WENO{order} requested {w}/{l}, selected {actual}, "
                                       f"steps {len(other_steps)} vs {len(steps)}")
                # Compare every conserved field on the final mesh, including the tracers.
                result = subprocess.run([browser, "-e", "diff", "-q", "-x", "1.0", "-R", "1e-12",
                                         "-E", "/_hdf5libinfo,/_silolibinfo", snapshot, other_snapshot],
                                        capture_output=True, text=True, check=True)
                if re.search(r"[.]vals|appears only in file", result.stdout + result.stderr):
                    raise RuntimeError(f"WENO{order} {w}/{l} final field mismatch: {result.stdout[-1000:]}")


def main(binary, problem, browser=None):
    binary = Path(binary).resolve(strict=True)
    if not binary.is_file() or binary.name not in ("unitiger", "unitiger.exe"):
        raise ValueError(f"Expected the built unitiger executable, got {binary}")
    with tempfile.TemporaryDirectory(prefix=f"unitiger-{problem}-") as tmp:
        directory = Path(tmp)
        if problem == "simd-selection":
            check_simd_selection(binary, directory, browser)
            return
        if problem in ("sod-convergence", "contact-discontinuity", "contact-wave"):
            if problem == "contact-discontinuity":
                check_planar_convergence(binary, directory, problem, "weno2", "rk2")
            else:
                check_planar_convergence(binary, directory, problem)
            if problem == "contact-wave":
                fourth = directory / "fourth-order"
                fourth.mkdir()
                check_planar_convergence(binary, fourth, problem, "weno4", "rk4")
            return
        if problem == "carbuncle":
            for solver in ("hllc", "hllc-shock"):
                run_dir = directory / solver
                run_dir.mkdir()
                run(binary, run_dir, "--problem", problem, "--riemann=" + solver, "--create")
                check_evolution(run_dir, problem)
                run(binary, run_dir, problem, "--riemann=" + solver, "--compare")
            return
        if problem != "sod":
            run(binary, directory, problem)
            check_evolution(directory, problem)
            # A silently ignored positional name used to run Kepler successfully.
            named = directory / "named"
            named.mkdir()
            run(binary, named, "--problem", problem)
            if (named / "mags.dat").read_bytes() != (directory / "mags.dat").read_bytes():
                raise RuntimeError(f"Positional {problem} and --problem {problem} fields differ")
            return

        default_time = directory / "default-time"
        default_time.mkdir()
        run(binary, default_time, "sod", "--reconstruction=weno1", "--time_integrator=rk1", stop_time=None)
        last = (default_time / "mags.dat").read_text().splitlines()[-1]
        if float(last.split()[0]) != 1.0:
            raise RuntimeError(f"Ordinary Sod did not reach the default final time: {last}")

        run(binary, directory, "unknown-case", error="unknown-case")
        run(binary, directory, "--problem", "unknown-case", error="unknown-case")
        run(binary, directory, "sod", "--riemann=other", error="Unknown Riemann solver")
        run(binary, directory, "sod", "--reconstruction=other", error="Unknown reconstruction")
        run(binary, directory, "sod", "--time_integrator=other", error="Unknown time integrator")
        run(binary, directory, "sod", "--simd-width=3", error="4 or 8")
        for layout in ("other", "sides"):
            diagnostic = run(binary, directory, "sod", f"--hllc-layout={layout}", error="HLLC layout must be")
            if not all(option in diagnostic for option in ("auto", "face4", "faces")):
                raise RuntimeError(f"Missing HLLC layout choices in diagnostic\n{diagnostic}")
        for suite in ("convergence", "--convergence"):
            run(binary, directory, suite, error="sets its own final time")
        run(binary, directory, "contact-wave", "--convergence", error="single problem")
        run(binary, directory, "sod", "--simd-width=4", "--hllc-layout=faces", "-C")
        check_evolution(directory, problem)
        run(binary, directory, "--problem", "sod", "--simd-width=8", "--hllc-layout=faces", "--compare")
        for width in (2, 4, 8):
            run(binary, directory, "sod", f"--simd-width={width}", "--hllc-layout=face4", "--compare")
        run(binary, directory, "sod", "--riemann=hllc", "--reconstruction=weno3",
            "--time_integrator=rk3", "--compare")
        run(binary, directory, "sod", "--reconstruction=legacy", "--compare", error="reference")
        # Four shared Gauss points on each 3D face, with traces from both donors.
        q_reference = directory / "SOD_Q_test_final.data"
        sod_fields = 7 + 5  # Density, energy, tracer, potential, three momenta, five species.
        if q_reference.stat().st_size != sod_fields * 3 * 4 * 2 * (9 * 8 * 8) * 8:
            raise RuntimeError("WENO reference did not record both traces at all face quadrature points")
        run(binary, directory, "sod", "--riemann=legacy", "--compare", error="reference")
        for spatial, temporal, alternate, points in (("weno1", "rk4", "rk2", 1),
                                                     ("weno2", "rk3", "rk1", 1),
                                                     ("weno4", "rk1", "rk4", 4)):
            center = directory / spatial
            center.mkdir()
            options = ("sod", f"--reconstruction={spatial}")
            run(binary, center, *options, f"--time_integrator={temporal}", "-C")
            check_evolution(center, problem)
            if (center / q_reference.name).stat().st_size != points * (q_reference.stat().st_size // 4):
                raise RuntimeError(f"{spatial} did not save both traces at {points} quadrature points per face")
            run(binary, center, *options, f"--time_integrator={temporal}", "--compare")
            run(binary, center, *options, f"--time_integrator={alternate}", "--compare", error="reference")
            if temporal == "rk3":
                run(binary, center, *options, "--compare")  # default is independent of reconstruction
        legacy = directory / "legacy"
        legacy.mkdir()
        legacy_options = ("sod", "--riemann=legacy", "--reconstruction=legacy", "--time_integrator=rk2")
        run(binary, legacy, *legacy_options, "-C")
        check_evolution(legacy, problem)
        run(binary, legacy, *legacy_options, "--compare")
        first_state = directory / "SOD_U_test_1.data"
        saved_state = first_state.rename(first_state.with_suffix(".saved"))
        run(binary, directory, "sod", "--compare", error="reference")
        saved_state.rename(first_state)
        # Corrupt an actual face value without changing the file length.
        with (directory / "SOD_Q_test_1.data").open("r+b") as reference:
            value = reference.read(8)
            reference.seek(0)
            reference.write(struct.pack("=d", math.nan))
        run(binary, directory, "sod", "--compare", error="differs")
        with (directory / "SOD_Q_test_1.data").open("r+b") as reference:
            reference.write(value)
        with (directory / "SOD_F_test_final.data").open("ab") as reference:
            reference.write(b"x")
        run(binary, directory, "sod")
        run(binary, directory, "sod", "--compare", error="reference")


if __name__ == "__main__":
    main(*sys.argv[1:])
