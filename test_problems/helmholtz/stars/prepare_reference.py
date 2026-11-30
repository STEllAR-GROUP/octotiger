# Copyright (c) 2026 AUTHORS. Distributed under the Boost Software License, Version 1.0.
"""Prepare the Timmes Fortran material evaluator for the OctoTiger free-energy-only table."""

import argparse
from pathlib import Path
import shutil
import subprocess


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('timmes_root', type=Path,
                        help='dmarce1/helmholtz checkout with the reference Fortran driver')
    parser.add_argument('output', type=Path)
    parser.add_argument('--table', type=Path,
                        default=Path(__file__).resolve().parents[3]/'helmholtz.table.dat')
    args = parser.parse_args()
    dest = args.output.resolve()
    dest.mkdir(exist_ok=True, parents=True)
    source = args.timmes_root/'third_party/timmes'
    for name in ['const.dek','implno.dek','vector_eos.dek']:
        shutil.copyfile(source/name, dest/name)
    storage = (source/'helm_table_storage.dek').read_text()
    old_grid = 'parameter        (imax = 541, jmax = 201)'
    if storage.count(old_grid) != 1:
        raise ValueError('Unexpected Timmes table dimensions')
    (dest/'helm_table_storage.dek').write_text(storage.replace(old_grid,
                                                    'parameter        (imax = 1081, jmax = 401)'))
    code = (source/'helmholtz.f90').read_text()
    code = code[code.index('      subroutine read_helm_table'):]
    # Only the electron Helmholtz free energy and its derivatives are provided
    # here. The unsupported auxiliary fields must not be used from this oracle.
    a = code.index('! read the pressure derivative with density table')
    b = code.index('! close the file',a)
    (dest/'timmes_routines.f90').write_text(code[:a]+code[b:])
    link = dest/'helm_table.dat'
    if link.exists() and link.resolve() != args.table.resolve():
        raise ValueError(f'{link} already refers to a different table')
    if not link.exists():
        link.symlink_to(args.table.resolve(strict=True))
    driver = (args.timmes_root/'tests/reference_driver.f90').resolve()
    subprocess.run(['gfortran','-O2','-ffp-contract=off','-ffree-line-length-none',
                    '-I.',driver,'timmes_routines.f90','-o','material_oracle'],cwd=dest,check=True)
