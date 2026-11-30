"""Time identical shock-tube density/pressure data with ideal-gas and Helmholtz closures."""

import argparse
import json
import os
import platform
import statistics
import subprocess
from pathlib import Path


def measure(driver, solution, cells, eos):
    lines = []
    for side in ('left', 'right'):
        state = solution[side]
        energy = (state['rho'] * state['e'] if eos == 'HELMHOLTZ'
                  else state['p'] / (5 / 3 - 1))
        lines.append(f"{state['rho']:.17g} {energy:.17g} 0 0 1 0\n" * (cells // 2))
    proc = subprocess.run([driver, eos, 'outflow', str(solution['final_time']), '0.001', '0.1'],
                          input=''.join(lines), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                          text=True, check=True)
    report, = (line for line in proc.stderr.splitlines() if line.startswith('steps='))
    values = dict(field.split('=') for field in report.split())
    steps, updates = int(values['steps']), int(values['cell_updates'])
    if updates != steps * cells or float(values['time']) != solution['final_time']:
        raise RuntimeError(f'Incomplete evolution for {eos}')
    wall = float(values['wall'])
    return dict(seconds=wall, steps=steps, usec_per_cell_step=1e6 * wall / updates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--driver', type=Path, required=True)
    parser.add_argument('--solutions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cells', type=int, default=256, choices=(128, 256, 512))
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('provide at least one measured repetition')
    references = json.loads(args.solutions.read_text())
    cpu = next((line.partition(':')[2].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                if line.startswith('model name')), 'unknown')
    timings = dict(platform=platform.platform(), cpu=cpu, affinity=sorted(os.sched_getaffinity(0)),
                   cells=args.cells, runs={})
    for name in ('classical', 'degeneracy', 'pairs'):
        solution = references[name]
        cases = ('IDEAL', 'HELMHOLTZ')
        sample = {case: [] for case in cases}
        # Discard a full evolution per EOS; each measured driver also loads its table before timing.
        for rep in range(args.repeats + 1):
            for case in (cases if rep % 2 == 0 else cases[::-1]):
                result = measure(args.driver.resolve(), solution, args.cells, case)
                if rep:
                    sample[case].append(result)
        def median(case, key):
            return statistics.median(row[key] for row in sample[case])
        medians = {case: {key: median(case, key) for key in ('steps', 'seconds', 'usec_per_cell_step')}
                   for case in cases}
        def ratio(key):
            return medians['HELMHOLTZ'][key] / medians['IDEAL'][key]
        summary = dict(final_time=solution['final_time'], samples=sample, medians=medians,
                       cost_ratio=ratio('usec_per_cell_step'), wall_ratio=ratio('seconds'))
        timings['runs'][name] = summary
        print(name, medians, 'cost ratio', summary['cost_ratio'], flush=True)
        args.output.write_text(json.dumps(timings, indent=2) + '\n')


if __name__ == '__main__':
    main()
