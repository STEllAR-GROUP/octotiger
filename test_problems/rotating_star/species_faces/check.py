# Copyright (c) 2026 AUTHORS. Distributed under the Boost Software License, Version 1.0.
"""Compare the optimized #501 reconstruction before and after the first-species fix."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile


FIX = "33c619dc94a063dd01f8153ce66c83f179e12cb1"
HEADER = "octotiger/unitiger/hydro_impl/reconstruct_kernel_templates.hpp"


def compiler_args(build):
    cache = (build / "CMakeCache.txt").read_text().splitlines()
    compiler = next(line.split("=", 1)[1] for line in cache if line.startswith("CMAKE_CXX_COMPILER:"))
    database = build / "compile_commands.json"
    if database.exists():
        entry = next(item for item in json.loads(database.read_text())
                     if item["file"].endswith("/hydro_kernel_interface.cpp"))
        args = entry.get("arguments") or shlex.split(entry["command"])
        # Use target-specific includes/defines; omit the original input and object/dependency outputs.
        args = iter(args[args.index(compiler) + 1:])
        flags = []
        for arg in args:
            if arg in ("-o", "-MF", "-MT", "-MQ"):
                next(args)
            elif arg not in ("-c", "-MMD", "-MD", "-MP") and not arg.endswith("/hydro_kernel_interface.cpp"):
                flags.append(arg)
        return compiler, flags, Path(entry["directory"])
    lines = (build / "CMakeFiles/octolib.dir/flags.make").read_text().splitlines()
    flags = [flag for line in lines if line.startswith(("CXX_DEFINES =", "CXX_INCLUDES =", "CXX_FLAGS ="))
             for flag in shlex.split(line.split("=", 1)[1])]
    return compiler, flags, build


def metrics(raw, revision):
    groups = {}
    for row in csv.DictReader(io.StringIO(raw)):
        backend = row["backend"]
        n, step, normalized, swapped, cell, side = (int(row[k]) for k in (
            "N", "step", "normalized", "swapped", "cell", "side"))
        a, b = float(row["species_1"]), float(row["species_2"])
        faces = groups.setdefault((backend, n, step, normalized), {})
        faces.setdefault((cell, side), {})[swapped] = (b, a) if swapped else (a, b)
    result = []
    for (backend, n, step, normalized), faces in sorted(groups.items()):
        if len(faces) != 2 * n:
            raise ValueError("Missing one-sided face values")
        for swapped in (0, 1):
            errors, interior = [], []
            label_error = sum_defect = 0.0
            lowest, highest = math.inf, -math.inf
            for (j, side), pair in faces.items():
                x = (j + (1 + side) / 2) / n
                exact = (0.2 if j < n // 2 else 0.8) if step else 0.45 + 0.30 * math.cos(2 * math.pi * x)
                a, b = pair[swapped]
                if not (math.isfinite(a) and math.isfinite(b)):
                    raise ValueError("Nonfinite reconstructed fraction")
                errors.append(abs(a - exact))
                if not step and abs(math.sin(2 * math.pi * x)) >= 0.5:
                    interior.append(errors[-1])
                label_error = max(label_error, abs(a - pair[1 - swapped][0]), abs(b - pair[1 - swapped][1]))
                sum_defect = max(sum_defect, abs(a + b - 1))
                lowest, highest = min(lowest, a, b), max(highest, a, b)
            result.append(dict(revision=revision, backend=backend, N=n, profile="step" if step else "cosine",
                stage="normalized" if normalized else "primitive", slot_of_cosine=1 + swapped,
                l1=math.fsum(errors) / len(errors), linf=max(errors),
                interior_l1=math.fsum(interior) / len(interior) if interior else "",
                max_label_swap=label_error, max_sum_defect=sum_defect, minimum=lowest, maximum=highest))
    return result


def compare(source, build, grid, directory):
    compiler, flags, cwd = compiler_args(build)
    flags = [x for x in flags if not x.startswith("-DOCTOTIGER_GRIDDIM=")]
    rows = []
    for label, revision in (("old", FIX + "^"), ("fixed", FIX)):
        location = directory / label
        header = location / HEADER
        header.parent.mkdir(parents=True)
        header.write_bytes(subprocess.check_output(["git", "-C", source, "show", f"{revision}:{HEADER}"]))
        executable = location / "faces"
        subprocess.run([compiler, f"-I{location}", f"-I{source}", *flags, f"-DOCTOTIGER_GRIDDIM={grid}",
                        Path(__file__).resolve().with_name("faces.cpp"), "-o", executable], cwd=cwd, check=True)
        rows.extend(metrics(subprocess.check_output([executable], text=True), label))
    return rows


def check(rows):
    old = {(r["backend"], r["N"], r["slot_of_cosine"]): r for r in rows
           if r["revision"] == "old" and r["stage"] == "normalized" and r["profile"] == "cosine"}
    for r in rows:
        if r["stage"] != "normalized":
            continue
        if r["minimum"] < -1e-13 or r["maximum"] > 1 + 1e-13 or r["max_sum_defect"] > 1e-13:
            raise ValueError(f"Fractions violate bounds or normalization: {r}")
        if r["profile"] == "step":
            if r["linf"] > 1e-13:
                raise ValueError(f"Aligned discontinuity was not preserved: {r}")
        elif r["revision"] == "fixed":
            previous = old[r["backend"], r["N"], r["slot_of_cosine"]]
            if r["max_label_swap"] > 1e-13 or r["l1"] >= previous["l1"]:
                raise ValueError(f"Label invariance or average face accuracy failed: {r}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path, help="Configured CPU Kokkos Octo-Tiger build (compile database or Unix Makefiles)")
    p.add_argument("--source", type=Path, help="Octo-Tiger Git checkout (default: checkout containing this script)")
    p.add_argument("--grid", choices=(8,16), type=int, default=16, help="Cells per block side")
    args = p.parse_args()
    source = args.source or Path(subprocess.check_output(
        ["git", "-C", Path(__file__).resolve().parent, "rev-parse", "--show-toplevel"], text=True).strip())
    with tempfile.TemporaryDirectory(prefix="octotiger-species-faces-") as work:
        rows = compare(source.resolve(), args.build.resolve(), args.grid, Path(work))
    check(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
