"""Run the 2D ideal-gas stability matrix with primitive-difference CWENO.

Usage: python3 p1p3_cweno_matrix.py EXE OUTPUT.csv

Full mode projects troubled stage slopes and rescales inadmissible polynomials.
Raw mode disables both. Noproj and noscale disable one operation at a time.
Linear mode uses only the optimal cubic and disables both safeguards.
The -L suffix selects the diagnostic four quadrant planes. Defaults are N/S/E/W.

The CFL uses dx / max_cells(|vx|+|vy|+2c). Raw and used minima include all
face and volume nodes sampled up to completion or first failure. The scaled
column counts cell-stages requiring a common positivity factor below one.
Conservation drift records the maximum over completed steps and all periodic
conserved totals, normalized by max(grid cell count, absolute initial total).
"""
import concurrent.futures
import csv
import subprocess
import sys


def cases():
    for name, n, t in (("slope", 32, 0.1), ("blast", 32, 0.01),
                       ("quad", 32, 0.3), ("sod", 32, 0.2)):
        for mode in ("full", "raw", "noproj", "noscale", "linear"):
            yield name, n, 0.35, t, mode
    for n in (16, 32, 64):
        yield "wave", n, 0.35, 1, "full"
        yield "vortex", n, 0.35, 0.25, "full"
    for name, t in (("sod", 0.2), ("quad", 0.3), ("blast", 0.01)):
        yield name, 64, 0.35, t, "full"
    for cfl in (0.175, 0.7):
        for name, t in (("quad", 0.3), ("blast", 0.01)):
            yield name, 32, cfl, t, "full"
    for n in (32, 64):
        for mode in ("raw", "full"):
            yield "rarefaction", n, 0.35, 0.15, mode
        for mode in ("raw-L", "noscale-L", "full-L"):
            yield "quad", n, 0.35, 0.3, mode


def run(exe, case):
    proc = subprocess.run([exe, *map(str, case)], text=True, capture_output=True)
    if proc.returncode not in (0, 1) or not proc.stdout.strip():
        raise RuntimeError(f"{case}: {proc.stderr}")
    row = next(csv.reader([proc.stdout.strip()]))
    if (row[8] == "ok") != (proc.returncode == 0):
        raise RuntimeError(f"inconsistent status for {case}: {row}")
    return row


if __name__ == "__main__":
    exe, output = sys.argv[1:]
    subprocess.run([exe, "verify"], check=True)
    header = subprocess.check_output([exe, "header"], text=True).strip().split(",")
    with open(output, "w", newline="") as f, concurrent.futures.ThreadPoolExecutor(4) as pool:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        jobs = [pool.submit(run, exe, case) for case in cases()]
        for job in jobs:
            row = job.result()
            writer.writerow(row)
            f.flush()
            print(*row[:10], flush=True)
