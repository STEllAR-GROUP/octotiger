"""Run the production PPM4 entropy wave on successively finer uniform octrees."""

import argparse
import math
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=lambda arg: Path(arg).resolve())
    parser.add_argument("--hydro-reconstruction", choices=("ppm4", "ppm4_ssprk104"), default="ppm4")
    parser.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--time", type=float, default=0.08)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--min-order", type=float, default=3.7)
    args = parser.parse_args()
    if not math.isfinite(args.time) or args.time <= 0 or args.threads < 1:
        parser.error("--time and --threads must be positive")
    if len(args.levels) < 2 or min(args.levels) < 0 or sorted(set(args.levels)) != args.levels:
        parser.error("--levels requires at least two distinct, increasing nonnegative levels")
    previous = None
    with tempfile.TemporaryDirectory(prefix="octotiger-ppm4-") as tmp:
        print("cells/axis      density L1       order", flush=True)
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
                f"--hard_dt={args.time / (5 * 2**level)}",
            ]
            result = subprocess.run(command, cwd=run, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            if result.returncode:
                raise SystemExit(result.stdout)
            row = (run / "L1.dat").read_text().splitlines()[-1].split()
            dx, error = float(row[0]), float(row[2])
            if not math.isfinite(error) or error <= 0:
                raise SystemExit(f"invalid density error at level {level}: {error}")
            order = math.log(previous[1] / error) / math.log(previous[0] / dx) if previous else None
            rate = f"{order:.3f}" if order is not None else "-"
            print(f"{round(2/dx):10d}  {error:14.7e}  {rate:>8s}", flush=True)
            previous = dx, error
        if order < args.min_order:
            raise SystemExit(f"finest-grid order {order:.3f} is below {args.min_order}")


if __name__ == "__main__":
    main()
