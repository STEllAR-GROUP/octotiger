"""Measure propagation, reversible deformation and a material contact on the legacy hydro solver."""
import argparse
import cmath
import csv
import io
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys


def evolve(driver, rows, stop, boundary, fallback=False):
    switches = ["1.01", "2"] if fallback else [".001", ".1"]
    run = subprocess.run([driver, "HELMHOLTZ", boundary, str(stop), *switches],
                         input="".join(" ".join(format(x, ".17g") for x in row) + "\n"
                                       for row in rows), capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(f"hydro exited {run.returncode}\n{run.stdout}\n{run.stderr}")
    header = run.stdout.index("x,rho,")
    data = [{k: float(v) for k, v in row.items()}
            for row in csv.DictReader(io.StringIO(run.stdout[header:]))]
    if len(data) != len(rows) or not all(math.isfinite(v) for row in data for v in row.values()):
        raise RuntimeError("invalid final hydro profile")
    metric_line = next(line for line in run.stderr.splitlines() if line.startswith("steps="))
    metrics = dict(re.findall(r"(\w+)=([^\s]+)", metric_line))
    if not math.isclose(float(metrics["time"]), stop, rel_tol=1e-13):
        raise RuntimeError("hydro did not reach the requested time")
    return data, {"steps": int(metrics["steps"]), "fallback_fraction": int(metrics["fallback"]) / int(metrics["face_states"]),
                  "refresh_fraction": int(metrics["refreshes"]) / int(metrics["cell_updates"])}


def acoustic(driver, state, n):
    rho, e, c, p = (state[key] for key in ("rho", "e", "c", "p"))
    amplitude = 1e-5
    stop = .25 / c
    rows = []
    for i in range(n):
        x = (i + .5) / n - .5
        dr = rho * amplitude * math.sin(math.tau * x)
        # Linear right-going characteristic; d(rho e)/d rho|s = e + P/rho.
        rows.append((rho + dr, rho * e + (e + p / rho) * dr, c * dr / rho, *state["X"]))
    data, paths = evolve(driver, rows, stop, "periodic")
    final_mode = 0j
    initial_mode = 0j
    error = 0.
    for row, initial in zip(data, rows):
        x = row["x"]
        phase = cmath.exp(-1j * math.tau * x)
        pert = (row["rho"] / rho - 1) / amplitude
        final_mode += pert * phase
        initial_mode += ((initial[0] / rho - 1) / amplitude) * phase
        error += abs(pert - math.sin(math.tau * (x - stop * c)))
    phase_speed = -cmath.phase(final_mode / initial_mode) / (stop * math.tau)
    return dict(cells=n, speed_error=phase_speed / c - 1, density_L1_per_amplitude=error/n,
                amplitude_ratio=abs(final_mode / initial_mode), **paths)


def deformation(driver, state, references, direction, n, fallback):
    c, rho, energy = state["c"], state["rho"], state["e"] * state["rho"]
    a = (.8 if direction == "expansion" else -.8) * c
    stop = .12 / c
    rows = [(rho, energy, a * ((i + .5) / n - .5), *state["X"]) for i in range(n)]
    data, paths = evolve(driver, rows, stop, "outflow", fallback)
    centers = [row for row in data if abs(row["x"]) < .06]
    target = references["adiabat"]
    result = dict(cells=n, **paths)
    for key in ("rho", "p", "T"):
        value = statistics.mean(row[key] for row in centers)
        result[key] = value
        result[key + "_error"] = value / target[key] - 1.
        if fallback:
            result[key + "_tracer_error"] = value / references["tracer"][key] - 1.
    et = target["rho"] * target["e"]
    result["conserved_eint_error"] = statistics.mean(row["eint"] for row in centers) / et - 1
    result["heat_capacity_condition"] = target["e"] / (target["cv"] * target["T"])
    return result


def contact(driver, reference, n):
    left, right = reference
    c = max(left["c"], right["c"])
    velocity = .2 * c
    stop = .25 / c
    rows = []
    for i in range(n):
        side = left if i < n // 2 else right
        rows.append((side["rho"], side["rho"] * side["e"], velocity, *side["X"]))
    data, paths = evolve(driver, rows, stop, "periodic")
    error = max(abs(row["p"] / left["p"] - 1) for row in data)
    velocity_error = max(abs(row["v"] - velocity) / c for row in data)
    conserved = {}
    for field, initial, final in [
        ("mass", [r[0] for r in rows], [r["rho"] for r in data]),
        ("momentum", [r[0] * r[2] for r in rows], [r["rho"] * r["v"] for r in data]),
        ("energy", [r[1] + .5*r[0]*r[2]**2 for r in rows],
         [r["eint"] + .5*r["rho"]*r["v"]**2 for r in data]),
        ("helium", [r[0]*r[3] for r in rows], [r["rho"]*r["X_He"] for r in data]),
        ("carbon", [r[0]*r[4] for r in rows], [r["rho"]*r["X_C"] for r in data])]:
        conserved[field] = math.fsum(final) / math.fsum(initial) - 1
    return dict(cells=n, max_pressure_error=error, max_velocity_error_per_c=velocity_error,
                L1_pressure_error=statistics.mean(abs(row["p"] / left["p"] - 1) for row in data),
                conservation=conserved, **paths)


def campaign(driver, ref, quick, output):
    result = {"acoustic": {}, "affine": {}, "contact": []}

    def save():
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    for name, state in ref["states"].items():
        result["acoustic"][name] = []
        for n in ([32, 64] if quick else [32, 64, 128]):
            result["acoustic"][name].append(acoustic(driver, state, n))
            save()
    for name, state in ref["states"].items():
        if quick and name != "pair_rich":
            continue
        result["affine"][name] = {}
        for direction in ("compression", "expansion"):
            result["affine"][name][direction] = {}
            for path in ("conservative", "fallback"):
                result["affine"][name][direction][path] = []
                for n in ([64] if quick else [32, 64, 128]):
                    result["affine"][name][direction][path].append(
                        deformation(driver, state, ref["affine"][name][direction],
                                    direction, n, path == "fallback"))
                    save()
    for n in ([64] if quick else [32, 64, 128]):
        result["contact"].append(contact(driver, ref["contact"], n))
        save()
    return result


def verify(result):
    issues = []
    for name, resolutions in result["acoustic"].items():
        finest = resolutions[-1]
        errors = [row["density_L1_per_amplitude"] for row in resolutions]
        if abs(finest["speed_error"]) >= .01 or any(b >= a for a, b in zip(errors, errors[1:])):
            issues.append(f"{name} sound speed or acoustic profile convergence")
    for name, directions in result["affine"].items():
        for direction, paths in directions.items():
            for label, rows in paths.items():
                row = rows[-1]
                fallback = label == "fallback"
                if row["fallback_fraction"] != int(fallback) or row["refresh_fraction"] != int(not fallback):
                    issues.append(f"{name} {direction} switch coverage for {label}")
                if abs(row["rho_error"]) > .002:
                    issues.append(f"{name} {direction} central density {label}")
                # A forced conservative-density tracer has an analytically distinct adiabat.
                key = "p_tracer_error" if fallback else "p_error"
                if abs(row[key]) > .01:
                    issues.append(f"{name} {direction} pressure for {label}")
                if fallback:
                    if abs(row["T_tracer_error"]) > .01:
                        issues.append(f"{name} {direction} tracer temperature")
                else:
                    # Require the energy residual and its conditioning-scaled
                    # temperature counterpart. A cold Fermi sea can have e/(cv*T) >> 1.
                    condition = row["heat_capacity_condition"]
                    if (abs(row["conserved_eint_error"]) > 1e-4 or abs(row["T_error"]) > .01
                            or abs(row["T_error"]) > .001 + 1e-4 * condition):
                        issues.append(f"{name} {direction} conservative thermal budget")
    for row in result["contact"]:
        if max(abs(e) for e in row["conservation"].values()) > 1e-10:
            issues.append("contact conservation")
        if row["max_pressure_error"] > .01 or row["max_velocity_error_per_c"] > .01:
            issues.append("contact pressure or comoving velocity")
    return issues


def qualify_advection(result):
    departures = []
    for name, directions in result["affine"].items():
        for direction, paths in directions.items():
            for path, rows in paths.items():
                finest = rows[-1]
                if max(abs(finest["p_error"]), abs(finest["T_error"])) > .01:
                    departures.append(dict(state=name, direction=direction, path=path,
                                           pressure_error=finest["p_error"],
                                           temperature_error=finest["T_error"]))
    return {"relative_pressure_temperature_tolerance": .01,
            "status": "outside tolerance" if departures else "within tolerance",
            "departures": departures}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--quick", action="store_true", help="short acoustic, tracer and contact checks")
    parser.add_argument("--require-adiabatic", action="store_true",
                        help="also fail if either energy path exceeds the physical adiabat tolerance")
    parser.add_argument("--reference", type=Path, default=Path(__file__).with_name("reference.json"))
    opt = parser.parse_args()
    out = campaign(opt.driver.resolve(), json.loads(opt.reference.read_text()), opt.quick, opt.output)
    issues = verify(out)
    out["regression_issues"] = issues
    out["adiabatic_accuracy"] = qualify_advection(out)
    opt.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    assessment = out["adiabatic_accuracy"]
    print(f"Physical adiabat accuracy {assessment['status']} "
          f"({len(assessment['departures'])} cases outside 1% in pressure or temperature).")
    for departure in assessment["departures"]:
        print("{state} {direction} {path} dP/P={pressure_error:+.5g}, "
              "dT/T={temperature_error:+.5g}".format(**departure))
    if issues:
        sys.exit("; ".join(issues))
    if opt.require_adiabatic and assessment["departures"]:
        sys.exit(1)
