"""Run the production PPM4 entropy wave on successively finer uniform octrees."""

import argparse
import math
import re
from pathlib import Path
import subprocess
import tempfile


def check_cfl(output, dx, expected, end_time):
    # TS reports the limiting leaf's speed and the last dt in each advance.
    records = re.findall(r"^TS \d+:: t: ([^,]+), dt: ([^,]+),.*? a: ([^,]+),",
                         output, re.MULTILINE)
    if not records:
        raise SystemExit("no production timestep records")
    courants = [float(dt)*float(speed)/dx for _, dt, speed in records]
    if not all(math.isfinite(c) and 0 < c <= expected*(1+2.e-6) for c in courants):
        raise SystemExit(f"invalid observed Courant numbers: {courants}")
    if not math.isclose(max(courants), expected, rel_tol=2.e-6):
        raise SystemExit(f"largest observed Courant number {max(courants)}; expected {expected}")
    if not math.isclose(float(records[-1][0]), end_time, rel_tol=2.e-6):
        raise SystemExit(f"last physical time {records[-1][0]}; expected {end_time}")
    return max(courants)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=lambda arg: Path(arg).resolve())
    parser.add_argument("--hydro-reconstruction", choices=("ppm4", "ppm4_ssprk104"), default="ppm4")
    parser.add_argument("--cfl", type=float, help="use a wave-speed timestep at this base Courant number")
    parser.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--time", type=float, default=0.08)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--min-order", type=float, default=3.7)
    args = parser.parse_args()
    if not math.isfinite(args.time) or args.time <= 0 or args.threads < 1:
        parser.error("--time and --threads must be positive")
    if args.cfl is not None and (not math.isfinite(args.cfl) or args.cfl <= 0):
        parser.error("--cfl must be positive and finite")
    if len(args.levels) < 2 or min(args.levels) < 0 or sorted(set(args.levels)) != args.levels:
        parser.error("--levels requires at least two distinct, increasing nonnegative levels")
    previous = None
    with tempfile.TemporaryDirectory(prefix="octotiger-ppm4-") as tmp:
        cfl_heading = "    peak CFL" if args.cfl is not None else ""
        print("cells/axis      density L1       order" + cfl_heading, flush=True)
        for level in args.levels:
            run = Path(tmp) / str(level)
            run.mkdir()
            command = [
                str(args.executable), f"--hpx:threads={args.threads}", "--hpx:bind=none",
                "--hpx:localities=1", "--problem=HYDRO_MMS",
                f"--hydro_reconstruction={args.hydro_reconstruction}",
                "--hydro_device_kernel_type=OFF", "--gravity=off", "--unigrid=on",
                "--disable_output=on", "--disable_diagnostics=on", "--n_species=1",
                f"--min_level={level}", f"--max_level={level}", f"--stop_time={args.time}",
            ]
            if args.cfl is None:
                command.append(f"--hard_dt={args.time / (5 * 2**level)}")
            else:
                command.append(f"--cfl={args.cfl}")
            result = subprocess.run(command, cwd=run, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            if result.returncode:
                raise SystemExit(result.stdout)
            row = (run / "L1.dat").read_text().splitlines()[-1].split()
            dx, error = float(row[0]), float(row[2])
            cfl_column = ""
            if args.cfl is not None:
                coefficient = 6 if args.hydro_reconstruction == "ppm4_ssprk104" else 1
                peak = check_cfl(result.stdout, dx, coefficient*args.cfl, args.time)
                cfl_column = f"  {peak:10.7f}"
            if not math.isfinite(error) or error <= 0:
                raise SystemExit(f"invalid density error at level {level}: {error}")
            order = math.log(previous[1] / error) / math.log(previous[0] / dx) if previous else None
            rate = f"{order:.3f}" if order is not None else "-"
            print(f"{round(2/dx):10d}  {error:14.7e}  {rate:>8s}" + cfl_column, flush=True)
            previous = dx, error
        if order < args.min_order:
            raise SystemExit(f"finest-grid order {order:.3f} is below {args.min_order}")


if __name__ == "__main__":
    main()
