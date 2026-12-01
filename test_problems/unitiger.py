# Copyright (c) 2026 AUTHORS
# Distributed under the Boost Software License, Version 1.0.

import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def run(binary, directory, *args, error=None):
    result = subprocess.run(
        [binary, *args, "--stop-time", "0.001"],
        cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    if (result.returncode == 0) != (error is None):
        raise RuntimeError(f"Unitiger {args} exited {result.returncode}\n{result.stdout}")
    if error is not None and error.lower() not in result.stdout.lower():
        raise RuntimeError(f"Expected {error!r} in Unitiger diagnostic\n{result.stdout}")


def check_evolution(directory, problem):
    lines = (directory / "mags.dat").read_text().splitlines()
    initial, final = [tuple(map(float, line.split())) for line in lines]
    if initial[0] != 0 or final[0] != 0.001:
        raise RuntimeError(f"Unexpected snapshot times {initial[0]} and {final[0]}")
    for row in (initial, final):
        if not all(map(math.isfinite, row)) or row[1] <= 0:
            raise RuntimeError(f"Invalid field magnitudes {row}")
    if initial[1:] == final[1:]:
        raise RuntimeError(f"{problem} fields did not evolve")
    # Sod starts at rest and the pressure jump drives momentum.
    if problem == "sod" and (initial[5] != 0 or final[5] <= 0):
        raise RuntimeError(f"Unexpected Sod x-momentum magnitude {initial[5]} -> {final[5]}")
    for name in ("Y.0.silo", "Y.1.silo"):
        if not (directory / name).stat().st_size:
            raise RuntimeError(f"Empty snapshot {name}")


def check_sod_convergence(binary, directory):
    subprocess.run([binary, "sod-convergence"], cwd=directory, check=True)
    report_path, = directory.glob("unitiger-sod-convergence-*.txt")
    report = report_path.read_text()
    if ("Reconstruction: weno3" not in report or "Riemann solver: hllc" not in report
            or not report.rstrip().endswith("Study complete.")):
        raise RuntimeError("Incomplete Sod study or incorrect default solver")

    grids = (16, 32, 64, 128, 256, 512)
    blocks = report.split("\nGrid ")[1:]
    if len(blocks) != len(grids):
        raise RuntimeError("Expected six Sod grid measurements")
    errors = {}
    for cells, block in zip(grids, blocks):
        header, rows = block.split("\n", 1)
        info = re.fullmatch(r"(\d+) cells, ([1-9]\d*) steps, final time (\S+)", header)
        if not info or int(info[1]) != cells or float(info[3]) != 0.2:
            raise RuntimeError(f"Unexpected Sod grid or final time in {header!r}")
        for field in ("density", "momentum x", "total gas energy"):
            row = re.search(rf"^{field}\s+(.+)$", rows, re.MULTILINE)
            if not row:
                raise RuntimeError(f"Missing {field} measurement at {cells} cells")
            norms = tuple(map(float, row[1].split()[:4]))
            if len(norms) != 4 or not all(math.isfinite(v) and v > 0 for v in norms):
                raise RuntimeError(f"Invalid {field} error norms at {cells} cells: {norms}")
            errors[cells, field] = norms

    # Over four doublings, require at least a fourfold reduction in L1.
    # Individual rates fluctuate as the shock and contact move between cells.
    for field in ("density", "momentum x", "total gas energy"):
        coarse, fine = errors[32, field], errors[512, field]
        if not (fine[0] < coarse[0]/4 and fine[1] < coarse[1]):
            raise RuntimeError(f"Sod {field} errors failed to converge: {coarse} -> {fine}")


def main(binary, problem):
    with tempfile.TemporaryDirectory(prefix=f"unitiger-{problem}-") as tmp:
        directory = Path(tmp)
        if problem == "sod-convergence":
            check_sod_convergence(binary, directory)
            return
        if problem != "sod":
            run(binary, directory, problem)
            if problem == "kepler":
                check_evolution(directory, problem)
            # A silently ignored positional name used to run Kepler successfully.
            named = directory / "named"
            named.mkdir()
            run(binary, named, "--problem", problem)
            if (named / "mags.dat").read_bytes() != (directory / "mags.dat").read_bytes():
                raise RuntimeError(f"Positional {problem} and --problem {problem} fields differ")
            return

        run(binary, directory, "unknown-case", error="unknown-case")
        run(binary, directory, "--problem", "unknown-case", error="unknown-case")
        run(binary, directory, "sod", "--riemann=other", error="Unknown Riemann solver")
        run(binary, directory, "sod", "--reconstruction=other", error="Unknown reconstruction")
        run(binary, directory, "sod", "-C")
        check_evolution(directory, problem)
        run(binary, directory, "--problem", "sod", "--compare")
        run(binary, directory, "sod", "--riemann=hllc", "--reconstruction=weno3", "--compare")
        run(binary, directory, "sod", "--reconstruction=legacy", "--compare", error="reference")
        # Four shared Gauss points on each 3D face, with traces from both donors.
        q_reference = directory / "SOD_Q_test_final.data"
        if q_reference.stat().st_size != 15 * 3 * 4 * 2 * (9 * 8 * 8) * 8:
            raise RuntimeError("WENO reference did not record both traces at all face quadrature points")
        run(binary, directory, "sod", "--riemann=legacy", "--compare", error="reference")
        legacy = directory / "legacy"
        legacy.mkdir()
        run(binary, legacy, "sod", "--riemann=legacy", "--reconstruction=legacy", "-C")
        run(binary, legacy, "sod", "--riemann=legacy", "--reconstruction=legacy", "--compare")
        first_state = directory / "SOD_U_test_1.data"
        saved_state = first_state.rename(first_state.with_suffix(".saved"))
        run(binary, directory, "sod", "--compare", error="reference")
        saved_state.rename(first_state)
        with (directory / "SOD_F_test_final.data").open("ab") as reference:
            reference.write(b"x")
        run(binary, directory, "sod")
        run(binary, directory, "sod", "--compare", error="reference")


if __name__ == "__main__":
    main(*sys.argv[1:])
