# Copyright (c) 2026 AUTHORS
# Distributed under the Boost Software License, Version 1.0.

import math
from pathlib import Path
import subprocess
import sys
import tempfile


def run(binary, directory, problem, *args, success=True):
    result = subprocess.run(
        [binary, "--problem", problem, "--stop-time", "0.001", *args],
        cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    if success != (result.returncode == 0):
        raise RuntimeError(f"Unitiger {problem} {args} exited {result.returncode}\n{result.stdout}")
    if not success and "reference" not in result.stdout.lower():
        raise RuntimeError(f"Expected a reference diagnostic\n{result.stdout}")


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


def main(binary, problem):
    with tempfile.TemporaryDirectory(prefix=f"unitiger-{problem}-") as tmp:
        directory = Path(tmp)
        if problem == "kepler":
            run(binary, directory, problem)
            check_evolution(directory, problem)
            return

        run(binary, directory, problem, "-C")
        check_evolution(directory, problem)
        run(binary, directory, problem, "--compare")
        run(binary, directory, problem)  # Discover existing references.
        first_state = directory / "SOD_U_test_1.data"
        saved_state = first_state.rename(first_state.with_suffix(".saved"))
        run(binary, directory, problem, "--compare", success=False)
        saved_state.rename(first_state)
        with (directory / "SOD_F_test_final.data").open("ab") as reference:
            reference.write(b"x")
        run(binary, directory, problem, "--compare", success=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
