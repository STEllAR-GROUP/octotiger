# Copyright (c) 2026 AUTHORS. Distributed under the Boost Software License, Version 1.0.
"""Evolve the spherical Timmes fixture on an 8-leaf grid with self-gravity."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from analyze import SiloReader, compare, measure


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--silo-library', type=Path)
    args = parser.parse_args()
    scripts = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        model_dir = root/'fixture'
        with zipfile.ZipFile(scripts/'sphere_smoke.zip') as fixture:
            for name in ['model.json','rotating_star.bin']:
                fixture.extract(name, model_dir)
        run = root/'evolution'
        subprocess.run([sys.executable, scripts/'evolve.py', '--model', model_dir,
                        '--binary', args.binary, '--output', run, '--cells', '12.5',
                        '--stop-step', '1'], check=True)
        model = json.loads((model_dir/'model.json').read_text())
        reader = SiloReader(args.silo_library)
        result = compare(measure(reader,run/'X.0.silo',model),
                         measure(reader,run/'final.silo',model),model)
        print(json.dumps(result,indent=2,allow_nan=False))
        a, b = result['initial'], result['final']
        # Short integration smoke. The stricter thermal qualification is reported
        # above and by analyze.py --require-equilibrium on the resolved campaign.
        tests = dict(evolved=result['dynamical_times']>0,
                     refinement=abs(a['finest_diameter_cells']-12.5)<1.e-8,
                     self_gravity=b['W_erg'] < 0 and b['total_energy_erg'] < 0,
                     one_solar_mass=abs(a['mass_g']/model['target_mass_g']-1)<.01,
                     center_temperature=abs(a['center_T_K']/model['target_T_K']-1)<.25,
                     mass_conservation=abs(result['fractional_changes']['mass_g'])<1.e-6,
                     energy_conservation=abs(result['fractional_changes']['total_energy_erg'])<1.e-6,
                     positive_pressure=b['core_mass_weighted_P_cgs']>0,
                     limited_meridional_motion=0<b['core_rms_meridional_velocity_over_dynamical']<.05)
        print(json.dumps(tests,indent=2))
        sys.exit(0 if all(tests.values()) else 1)
