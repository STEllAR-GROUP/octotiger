# Copyright (c) 2026 AUTHORS. Distributed under the Boost Software License, Version 1.0.
"""Run a finite-T white dwarf on OctoTiger's rotating-star hydro+gravity path."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time


def command(args, model):
    cells = args.cells
    level = {12.5: 1, 25: 3, 50: 4, 100: 5}[cells]
    t_dyn = model['dynamical_time_s'] / model['code_to_s']
    spin = model['breakup_fraction']
    duration = (args.dynamical_times if args.dynamical_times is not None
                else (4*math.pi/spin if spin else 10.))
    stop = duration * t_dyn
    cfg = dict(problem='ROTATING_STAR', eos='HELMHOLTZ', n_species=2, hydro='on',
               gravity='on', radiation='off', omega=0, xscale=2**level*8*model['R_eq_cm'] /
               (cells*model['code_to_cm']), code_to_cm=model['code_to_cm'],
               code_to_g=model['code_to_g'], max_level=level, min_level=1,
               unigrid='off', rotating_star_amr='off', ngrids=-1, refinement_floor=1.e-5,
               rho_floor=1.e-10, tau_floor=1.e-30, cfl=.4, theta=.35,
               hydro_host_kernel_type='LEGACY', monopole_host_kernel_type='LEGACY',
               multipole_host_kernel_type='LEGACY', amr_boundary_kernel_type='AMR_LEGACY',
               hydro_device_kernel_type='OFF', monopole_device_kernel_type='OFF',
               multipole_device_kernel_type='OFF', number_gpus=0, executors_per_gpu=0,
               disable_diagnostics='on', disable_analytic='on', disable_output='off',
               silo_num_groups=1, odt=stop/args.intervals, stop_time=stop,
               stop_step=args.stop_step)
    if args.hard_dt is not None:
        cfg['hard_dt'] = args.hard_dt
    options = [f'--{k}={v}' for k,v in cfg.items()]
    if args.restart:
        options.append(f'--restart_filename={args.restart.resolve()}')
    return [str(args.binary.resolve()), f'--hpx:threads={args.threads}', '--hpx:use-process-mask', '--hpx:print-bind',
            *options, '--atomic_mass', '12','12', '--atomic_number','6','6']


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--restart', type=Path, help='Restart into a fresh output directory')
    p.add_argument('--cells', type=float, choices=[12.5,25,50,100], required=True)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--dynamical-times', type=float)
    p.add_argument('--hard-dt', type=float, help='Optional CFL step ceiling in code units')
    p.add_argument('--stop-step', type=int, default=2**30)
    p.add_argument('--intervals', type=int, default=4)
    args = p.parse_args()
    positive = [args.intervals, args.threads, args.stop_step]
    positive.extend(value for value in [args.dynamical_times, args.hard_dt] if value is not None)
    if any(value <= 0 for value in positive):
        p.error('Intervals, threads, stop-step, duration and step ceiling must be positive')
    args.output.mkdir(exist_ok=True, parents=True)
    if any(args.output.iterdir()):
        p.error('Choose an empty output directory to protect previous checkpoints')
    if args.restart:
        # OctoTiger opens the data paths embedded in the master relative to its
        # working directory. A private copy also protects the original if the
        # solver writes a new final.silo.data under the same name at shutdown.
        source = Path(str(args.restart.resolve(strict=True))+'.data')
        shutil.copytree(source, args.output/source.name)
    model = json.loads((args.model/'model.json').read_text())
    (args.output/'rotating_star.bin').symlink_to((args.model/'rotating_star.bin').resolve())
    cmd = command(args, model)
    (args.output/'command.json').write_text(json.dumps(cmd, indent=2)+'\n')
    start = time.monotonic()
    with (args.output/'run.log').open('w') as log:
        status = subprocess.run(cmd, cwd=args.output, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, 'HPX_USE_GUARD_PAGES':'0'}).returncode
    (args.output/'timing.json').write_text(json.dumps(dict(returncode=status,
        elapsed_s=time.monotonic()-start), indent=2)+'\n')
    if status or not (args.output/'final.silo').is_file():
        raise SystemExit(status or 1)
