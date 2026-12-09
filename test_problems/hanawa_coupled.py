"""Exercise RK stage-potential publication, reflux and the mass-flux halo on eight leaves."""
import math
from pathlib import Path
import subprocess
import sys
import tempfile


def run(executable, root, backend):
    work = root / backend
    work.mkdir()
    result = subprocess.run([
        executable, "--hpx:threads=2", "--hpx:bind=none", "--problem=HYDRO_MMS",
        "--hydro_reconstruction=ppm4", f"--gravity={backend}", "--unigrid=on",
        "--min_level=1", "--max_level=1", "--n_species=1", "--stop_time=0.008",
        "--hard_dt=0.002", "--disable_diagnostics=on", "--disable_output=on",
    ], cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        raise SystemExit(result.stdout)
    row = (work / "L1.dat").read_text().splitlines()[-1].split()
    error = [float(s) for s in row[2:]]
    if not all(math.isfinite(value) for value in error):
        raise SystemExit(f"Nonfinite errors for {backend}: {error}")
    return error


if __name__ == "__main__":
    binary = str(Path(sys.argv[1]).resolve())
    with tempfile.TemporaryDirectory(prefix="octotiger-hanawa-step-") as temporary:
        baseline = run(binary, Path(temporary), "off")
        coupled = run(binary, Path(temporary), "hanawa_mullen")
    # In the exact force-free entropy wave the velocity stays constant. With
    # isolated self-gravity, each momentum component and the energy must move
    # away from that reference by much more than the flux truncation error.
    for field in (1, 4, 5, 6):  # gas energy, then x/y/z momentum
        if coupled[field] <= 10 * baseline[field]:
            raise SystemExit(f"Missing gravity response in field {field}: {baseline[field]}, {coupled[field]}")
    print("Coupled L1 deviations in energy and momentum", *(coupled[f] for f in (1, 4, 5, 6)))
