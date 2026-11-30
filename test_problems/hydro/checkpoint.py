#!/usr/bin/env python3
"""Exercise the production restart path with retired fields in a checkpoint."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    executable, fixture = (str(Path(value).resolve()) for value in sys.argv[1:3])
    environment = dict(os.environ, HPX_USE_GUARD_PAGES="0", OMP_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="octotiger_hydro_checkpoint_") as directory:
        def run(command):
            result = subprocess.run(command, cwd=directory, env=environment,
                                    text=True, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, timeout=90)
            if result.returncode:
                raise RuntimeError(f"{' '.join(command)} failed:\n{result.stdout}")
            return result.stdout

        common = [executable, "--hpx:threads=1", "--problem=sod", "--gravity=off",
                  "--radiation=off", "--max_level=1", "--min_level=1",
                  "--stop_step=0", "--disable_diagnostics=on", "--hydro_host_kernel_type=LEGACY",
                  "--hydro_device_kernel_type=OFF"]
        fresh = run(common + ["--n_species=3", "--correct_am_hydro=off", "--output=seed"])
        if "WARNING: correct_am_hydro" in fresh:
            raise RuntimeError("The disabled compatibility option produced a warning")
        run([fixture, "check", "seed.silo"])
        run([fixture, "inject", "seed.silo"])
        restarted = run(common + ["--n_species=1", "--correct_am_hydro=on",
                                  "--restart_filename=seed.silo", "--output=migrated"])
        warning = "WARNING: correct_am_hydro is obsolete and has no effect;"
        if restarted.count(warning) != 1 or "correct_am_hydro = F" not in restarted:
            raise RuntimeError(f"Missing warning or enabled obsolete option:\n{restarted}")
        if "correct_am_grav = T" not in restarted:
            raise RuntimeError("The hydro compatibility option changed the gravity option")
        run([fixture, "compare", "seed.silo", "migrated.silo"])
        print("Legacy angular-momentum fields ignored; species, retained fields and outflows "
              "preserved; new output omits retired fields; obsolete option warns once.")


if __name__ == "__main__":
    main()
