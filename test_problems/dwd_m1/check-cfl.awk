# Check uncapped CGS DWD runs. The option summary has seven significant
# digits, while the M1 CFL records have full double precision.
function fail(message) {
    print FILENAME ": hydro step " step ": " message > "/dev/stderr"
    failed = 1
    exit 1
}
function agrees(a, b) { return a >= b*(1-1e-6) && a <= b*(1+1e-6) }
$2 == "=" { opt[$1] = $3 }
/^Initializing cell_geometry 3 / { inx = $4 }
/^M1 CFL / {
    ++step
    for (k = 3; k <= NF; ++k) {
        split($k, pair, "=")
        p[pair[1]] = pair[2] + 0
    }
    if (opt["hard_dt"] > 0 || opt["clight_retard"] != 1 || p["c"] != 29979245800)
        fail("expected an uncapped hydro step and physical c")
    h = p["dt"]
    dx = p["min_dx"]
    L = dx * inx * 2^(opt["max_level"] - 1)
    if (!(dx > 0 && h > 0 && L > 0 && agrees(L, opt["xscale"])))
        fail("invalid duration or mesh width")
    # The global signal can belong to any leaf level.
    width = h * p["signal"] / opt["cfl"]
    matched = 0
    for (level = opt["max_level"]; level >= opt["min_level"]; --level) {
        if (agrees(width, dx * 2^(opt["max_level"] - level))) matched = 1
    }
    if (!matched) fail("hydro signal and CFL disagree on every leaf level")
    speed = p["c"] + (p["omega"] < 0 ? -p["omega"] : p["omega"]) * L
    needed = h * speed / (dx * opt["rad_cfl"])
    n = p["substeps"]
    if (!(n >= 1 && n == int(n) && needed <= n*(1+1e-6) && needed > (n-1)*(1-1e-6)))
        fail("incorrect subcycle count")
    if (!agrees(n * p["sub_dt"], h)) fail("substeps do not span the hydro step")
    total += n
    effective = p["sub_dt"] * speed / dx
    if (effective > peak) peak = effective
    for (key in p) delete p[key]
}
END {
    if (failed) exit 1
    if (!step || (steps && step != steps)) fail("missing timestep records")
    printf "Checked %d hydro steps and %d radiation substeps, peak radiation CFL %.9g\n", step, total, peak
}
