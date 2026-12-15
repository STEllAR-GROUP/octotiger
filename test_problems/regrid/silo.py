# Copyright (c) 2026 AUTHORS
# Distributed under the Boost Software License, Version 1.0.

"""Round-trip a one-block checkpoint, optionally writing from two localities."""

import argparse
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("octotiger")
    parser.add_argument("browser")
    parser.add_argument("--distributed", action="store_true")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="octotiger-root-") as directory:
        def run(options):
            subprocess.run([args.octotiger, "--hpx:threads=2", "--hpx:bind=none", *options],
                           cwd=directory, check=True, timeout=60)

        def browse(*options):
            return subprocess.check_output(
                [args.browser, "--proper-exit-code", "-q", *options],
                cwd=directory, text=True, timeout=30).strip()

        common = ["--gravity=off", "--min_level=0", "--max_level=0", "--stop_step=0",
                  "--disable_diagnostics=on", "--number_gpus=0", "--hydro_host_kernel_type=LEGACY"]
        # A fresh default Sod initialization cannot reproduce this left state.
        write = [*common, "--problem=sod", "--sod_rhol=1.75", "--output=original"]
        if args.distributed:
            from run_pair import run_pair
            run_pair(args.octotiger, write, directory)
        else:
            run(write)
        run([*common, "--restart_filename=original.silo", "--output=restored"])

        for name, localities in (("original", 2 if args.distributed else 1), ("restored", 1)):
            metadata = browse("-e", "node_count", "-e", "leaf_count", "-e", "quadmesh.nblocks",
                              "-e", "locality_count", name + ".silo")
            counts = [int(line.partition("=")[2]) for line in metadata.splitlines()]
            if counts != [1, 1, 1, localities]:
                raise RuntimeError(f"Unexpected {name} mesh or locality counts {counts}")
        sample = browse("-e", "/1/rho_1.vals[0,0]", "restored.silo.data/0.silo")
        if float(sample.partition("=")[2].strip(" {}")) != 1.75:
            raise RuntimeError(f"Incorrect density after restart {sample}")

        # The browser reports differences on stdout even when its exit status is zero.
        differences = browse("-d", "summary", "-e", "diff",
                             "original.silo.data/0.silo", "restored.silo.data/0.silo")
        if differences:
            raise RuntimeError(differences)


if __name__ == "__main__":
    main()
