"""Generate planar reference states from Timmes's independent Fortran driver (CGS).

The runner and reference_columns.json are supplied by dmarce1/helmholtz.
The material closure consists of ideal ions and electrons/positrons.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess


CASES = [
    ("classical", 1., 1e7), ("cold_nr", 1e4, 1e6),
    ("partial", 1e4, 5e7), ("relativity_onset", 2e6, 1e7),
    ("strong_degeneracy", 1e9, 1e7), ("pair_onset", 1e4, 1e9),
    ("pair_rich", 1e4, 2e9), ("hot_relativistic", 2.8e9, 3.25e10),
]
GAMMA = 5. / 3.
# For v(x,0)=a*x, a*t=+/-0.096 gives the exact density ratio 1/(1+a*t).
STRAIN = .096
CARBON = [0., 1., 0.]


class Timmes:
    def __init__(self, root):
        self.keys = json.loads((root / "tests/reference_columns.json").read_text())
        self.child = subprocess.Popen(
            [root / "build/helmholtz_fortran_reference"], cwd=root / "data",
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            env={**os.environ, "GFORTRAN_UNBUFFERED_ALL": "1"})

    def state(self, rho, temp, composition):
        ions = sum(x / a for x, a in zip(composition, (4., 12., 16.)))
        abar = 1. / ions
        print(temp, rho, abar, .5 * abar, file=self.child.stdin, flush=True)
        line = self.child.stdout.readline()
        row = dict(zip(self.keys, map(float, line.split()), strict=True))
        if row["eosfail"]:
            raise ValueError(f"Fortran EOS failed for {rho}, {temp}, {composition}")
        p = row["pion_row"] + row["pele_row"]
        e = row["eion_row"] + row["eele_row"]
        entropy = row["sion_row"] + row["sele_row"]
        pt = row["dpiont_row"] + row["dpept_row"]
        pd = row["dpiond_row"] + row["dpepd_row"]
        cv = row["deiont_row"] + row["deept_row"]
        speed = math.sqrt(pd + temp * (pt / rho) ** 2 / cv)
        return dict(rho=rho, T=temp, X=composition, p=p, e=e, s=entropy, c=speed, cv=cv)

    def invert(self, rho, composition, field, target, guess):
        # The OctoTiger inversion imposes a 3000 K floor on pressure recovery.
        lower, upper = max(3000., guess * .5), guess * 2.
        while lower > 3000. and self.state(rho, lower, composition)[field] > target:
            lower = max(3000., lower * .5)
        floor = self.state(rho, lower, composition)
        if floor[field] >= target:
            return floor
        while self.state(rho, upper, composition)[field] < target:
            upper *= 2
        for _ in range(38):
            mid = math.sqrt(lower * upper)
            state = self.state(rho, mid, composition)
            if state[field] < target:
                lower = mid
            else:
                upper = mid
        return self.state(rho, math.sqrt(lower * upper), composition)

    def close(self):
        self.child.stdin.close()
        if self.child.wait() != 0:
            raise RuntimeError("Fortran reference exited with an error")


def references(root):
    timmes = Timmes(root)
    try:
        states = {name: timmes.state(rho, temp, CARBON) for name, rho, temp in CASES}
        states["helium"] = timmes.state(1e4, 5e7, [1., 0., 0.])
        states["carbon_oxygen"] = timmes.state(2e6, 1e7, [0., .5, .5])
        trajectories = {}
        for name, state in states.items():
            trajectories[name] = {}
            for direction, strain in (("expansion", STRAIN), ("compression", -STRAIN)):
                ratio = 1. / (1. + strain)
                rho = ratio * state["rho"]
                # Entropy conservation is equivalent to de=P/rho^2 d(rho).
                adiabat = timmes.invert(rho, state["X"], "s", state["s"], state["T"])
                tracer = timmes.invert(rho, state["X"], "e",
                                       state["e"] * ratio ** (GAMMA - 1), state["T"])
                trajectories[name][direction] = {"adiabat": adiabat, "tracer": tracer}
        left = states["helium"]
        right = timmes.invert(1.1 * left["rho"], CARBON, "p", left["p"], left["T"])
        return {"states": states, "affine": trajectories, "contact": [left, right]}
    finally:
        timmes.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timmes_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = references(args.timmes_root.resolve())
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
