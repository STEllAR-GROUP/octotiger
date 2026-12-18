"""Regenerate the gravity comparison SVGs and CSV downloads with gnuplot 5.4+."""
import csv
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "doc/content/gravity-expansion"
SPHERE = json.loads((ROOT / "test_problems/sphere/benchmarks/gravity_degree5_mrcharlie.json").read_text())
STAR = json.loads((ROOT / "test_problems/star/gravity_polytrope_mrcharlie.json").read_text())
LAYOUTS = {"legacy3": "Legacy 3", "compact3": "Compact 3", "compact4": "Degree 4", "compact5": "Degree 5"}
ANGLES = (0.5, 0.34)
COMMON = """
set encoding utf8
set term svg size 580,362 dynamic noenhanced font "Arial,17" background rgb "white"
set border 3 lw 1 lc rgb '#817586'
set tics nomirror out textcolor rgb '#392d43'
set grid ytics back lw 1 lc rgb '#e4dfe7'
set key outside top center horizontal font ",17" samplen 2 spacing 1.3
set lmargin 10.5
set rmargin 3
set bmargin 3.5
set style line 1 lc rgb '#583074' lw 3 pt 7 ps 1.15
set style line 2 lc rgb '#007972' lw 3 dt 2 pt 5 ps 1.05
set style line 3 lc rgb '#b34f0f' lw 2.6 dt 3 pt 9 ps 0.95
"""
CATEGORIES = """
set xrange [-0.4:3.4]
set xtics ('Legacy 3' 0, 'Compact 3' 1, 'Degree 4' 2, 'Degree 5' 3) font ',16'
"""


def figure(name, command, rows=()):
    block = ""
    if rows:
        block = "$measure << END_DATA\n" + "\n".join(" ".join(map(str, r)) for r in rows) + "\nEND_DATA\n"
    subprocess.run(["gnuplot"], cwd=OUT, text=True, check=True,
                   input=COMMON + f"set output '{name}.svg'\n" + block + command)
    titles = {"sphere-error": "Uniform sphere force error against direct summation",
              "polytrope-error": "Polytrope force error against direct summation",
              "timing-34": "CPU and CUDA gravity solve times at opening angle 0.34",
              "timing-50": "CPU and CUDA gravity solve times at opening angle 0.50",
              "radial-force": "Inward acceleration across the polytrope",
              "radial-residual": "Shell force errors relative to the Lane–Emden solution"}
    svg = OUT / f"{name}.svg"
    content = svg.read_text().replace("<title>Gnuplot</title>", f"<title>{titles[name]}</title>", 1)
    svg.write_text("\n".join(line.rstrip() for line in content.splitlines()).rstrip() + "\n")



def csv_file(name, rows):
    with (OUT / name).open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows, timings = [], []
    for fixture, measurements in (("sphere", SPHERE["measurements"]), ("polytrope", STAR["samples"])):
        baseline = (SPHERE["direct_sum"]["direct_vs_analytic_force_mass_L2_cross"] if fixture == "sphere"
                    else STAR["direct_vs_analytic"]["force_mass_L2"])
        for m in measurements:
            layout = m["variant"]
            source = SPHERE["variants"][layout]
            rows.append(dict(fixture=fixture, theta=m["theta"], layout=layout, backend=m["backend"],
                             degree=source["degree"], source_components=source["source_coefficients"],
                             fmm_vs_direct_percent=100*m["force_mass_L2_vs_direct"],
                             fmm_vs_analytic_percent=100*m["force_mass_L2_vs_analytic"],
                             direct_vs_analytic_percent=100*baseline, relative_net_torque=m["relative_net_torque"],
                             median_fmm_ms=m.get("median_fmm_ms", "")))
            for launch, samples in enumerate(m.get("fmm_ms_by_launch", []), 1):
                for iteration, ms in enumerate(samples, 1):
                    timings.append(dict(fixture=fixture, theta=m["theta"], layout=layout, backend=m["backend"],
                                        launch=launch, iteration=iteration, warmup=int(iteration == 1), fmm_ms=ms))
    csv_file("results.csv", rows)
    csv_file("timing-samples.csv", timings)

    for fixture in ("sphere", "polytrope"):
        values = {(r["layout"], r["theta"]): r["fmm_vs_direct_percent"] for r in rows
                  if r["fixture"] == fixture and r["backend"] == "cpu"}
        points = [[i, *(values[name, t] for t in ANGLES)] for i, name in enumerate(LAYOUTS)]
        figure(f"{fixture}-error", CATEGORIES + """
set logscale y
set yrange [0.001:1.3]
set ytics ('0.001' 0.001, '0.01' 0.01, '0.1' 0.1, '1' 1)
set ylabel 'Force error vs direct sum (%)'
plot $measure using 1:2 with linespoints ls 1 title 'θ = 0.50', \
     $measure using 1:3 with linespoints ls 2 title 'θ = 0.34'
""", points)

    # A raster version suitable for a project homepage or presentation.
    overview = COMMON + """
set term pngcairo size 1280,530 noenhanced font 'Liberation Sans,19' background rgb 'white'
set output 'force-comparison.png'
set multiplot layout 1,2
set logscale y
set yrange [0.001:1.4]
set ytics ('0.001' 0.001, '0.01' 0.01, '0.1' 0.1, '1' 1)
set ylabel 'Force error vs direct sum (%)'
""" + CATEGORIES
    for fixture, title in (("sphere", "Uniform sphere"), ("polytrope", "n = 1.5 polytrope")):
        overview += f"set title '{title}'\n"
        values = {(r["layout"], r["theta"]): r["fmm_vs_direct_percent"] for r in rows
                  if r["fixture"] == fixture and r["backend"] == "cpu"}
        overview += "$overview << EOD\n"
        for i, name in enumerate(LAYOUTS):
            overview += f"{i} {values[name, 0.5]} {values[name, 0.34]}\n"
        overview += "EOD\nplot $overview u 1:2 w lp ls 1 t 'θ = 0.50', $overview u 1:3 w lp ls 2 t 'θ = 0.34'\n"
    subprocess.run(["gnuplot"], cwd=OUT, text=True, check=True, input=overview + "unset multiplot\n")

    for t in ANGLES:
        values = {(r["layout"], r["backend"]): r["median_fmm_ms"]/1000 for r in rows
                  if r["fixture"] == "sphere" and r["theta"] == t}
        points = [[i, values[name, "cpu"], values[name, "cuda"]] for i, name in enumerate(LAYOUTS)]
        figure(f"timing-{round(t*100)}", CATEGORIES + """
set boxwidth 0.31 absolute
set style fill solid 1.0 noborder
set ylabel 'Seconds per gravity solve'
set yrange [0:*]
plot $measure using ($1-0.17):2 with boxes lc rgb '#583074' title 'CPU · 2 cores', \
     $measure using ($1+0.17):3 with boxes lc rgb '#007972' title 'Quadro P400'
""", points)

    radial = """
set datafile separator ','
set xrange [0:2]
set xtics 0.5
set xlabel 'Distance from center (r/R)'
set arrow from 1, graph 0 to 1, graph 1 nohead dt 2 lw 1 lc rgb '#776d7b' back
"""
    figure("radial-force", radial + """
set ylabel 'Inward acceleration / (GM/R²)'
set yrange [0:*]
plot 'radial.csv' using 1:3 with lines ls 1 title 'Lane–Emden', \
     '' using 1:4 every 2 with points ls 2 pt 6 ps 1.1 title 'Direct sum'
""")
    figure("radial-residual", radial + """
set ylabel 'Vector force error (%)'
set yrange [0:*]
plot 'radial.csv' using 1:7 with lines ls 1 title 'Direct sum', \
     '' using 1:8 with lines ls 3 title 'Legacy 3', \
     '' using 1:9 with lines ls 2 title 'Degree 5'
""")


if __name__ == "__main__":
    main()
