# Copyright (c) 2026 AUTHORS. Distributed under the Boost Software License, Version 1.0.
"""Measure stellar drift from the actual leaf hierarchy and the Helmholtz output fields."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'wd_equilibrium'))
from validate import SiloReader, block_geometry, snapshot_paths

G = 6.67259e-8


def measure(reader, master, model, floor_energy=None):
    _, path = snapshot_paths(master)
    block_count = 0
    time_s = None
    sums = defaultdict(float)
    centers = []
    lines = [[], []]
    omega = model['omega_rad_s']
    safe_core = .01 * model['central_rho_cgs']
    finest = np.inf
    extra = ['T','P','gx','gy','gz','pot','lz']
    for key, block in reader.iter_blocks(path, extra_fields=extra):
        block_count += 1
        if time_s is None:
            time_s = block['time_s']
        elif time_s != block['time_s']:
            raise ValueError(f'Inconsistent leaf times in {key}')
        dx, vol, xyz = block_geometry(block)
        finest = min(finest, dx)
        x,y,z = xyz.T
        rho = block['fields']['rho']
        f = block['fields']
        if not all(np.all(np.isfinite(field)) for field in f.values()) or np.any(rho<=0):
            raise ValueError(f'Nonfinite field or nonpositive density in {key}')
        r = np.sqrt(x*x+y*y+z*z)
        R = np.hypot(x,y)
        near = r < 1.01*np.sqrt(3)*dx/2
        if np.any(near):
            for i in np.flatnonzero(near):
                centers.append([r[i],rho[i],f['T'][i]])
        # Sample the two centerlines through the first transverse
        # cell centers in the positive octant on each AMR level.
        for axis, (a,b,c) in enumerate([(x,y,z),(z,x,y)]):
            sel = (a>0) & np.isclose(b,dx/2,rtol=1e-9) & np.isclose(c,dx/2,rtol=1e-9)
            lines[axis].extend(zip(a[sel],rho[sel]))
        vx,vy,vz = [f[var]/rho for var in ['sx','sy','sz']]
        vR = (x*vx+y*vy)/R
        vphi = (x*vy-y*vx)/R
        core = rho > safe_core
        def add(name, value):
            sums[name] += np.sum(value)*vol
        add('mass_g', rho)
        add('stellar_tracer_mass_g', f['rho_1'])
        add('atmosphere_tracer_mass_g', f['rho_2'])
        add('core_mass_g', rho[core])
        add('core_temperature', (rho*f['T'])[core])
        for percent in (10,25):
            central_region = r < (.01*percent)*model['R_eq_cm']
            add(f'inner_{percent}_mass',rho[central_region])
            add(f'inner_{percent}_temperature',(rho*f['T'])[central_region])
        add('core_pressure', (rho*f['P'])[core])
        internal = f['egas'] - .5*rho*(vx**2+vy**2+vz**2)
        fallback = internal <= .001*f['egas']
        floor = f['T'] <= 3000.0001
        add('core_fallback_g', rho[core & fallback])
        add('core_at_floor_and_fallback_g', rho[core & floor & fallback])
        if floor_energy is not None:
            effective = np.where(fallback, np.maximum(f['tau'], 0.)**(5./3.), internal)
            u_floor = rho[core] * np.exp(floor_energy(np.log(rho[core])))
            below = effective[core] < u_floor
            add('core_below_floor_g', rho[core][below])
            add('core_negative_excess_energy_erg', np.maximum(u_floor-effective[core],0.))
            add('core_floor_energy_erg', u_floor)
            add('core_net_thermal_excess_erg', effective[core]-u_floor)
        add('core_at_temperature_floor_g', rho[core & floor])
        add('core_v_meridional2', (rho*(vR**2+vz**2))[core])
        add('K_erg', .5*rho*(vx**2+vy**2+vz**2))
        add('orbital_Lz', rho*R*vphi)
        add('conserved_Lz', f['lz'])
        add('W_erg', .5*f['pot'])
        add('U_plus_K_erg', f['egas'])
        add('integrated_pressure_erg', f['P'])
        # Centered finite differences on block interiors avoid one-sided
        # or cross-level derivatives. All accelerations here are CGS.
        shape = tuple(len(axis)-1 for axis in block['axes'][::-1])
        pressure = f['P'].reshape(shape)
        inner = (slice(1,-1),)*3
        valid = core.reshape(shape)[inner]
        norm2 = 0.
        for i,(g,rot) in enumerate([(f['gx'], x), (f['gy'], y), (f['gz'], 0.)]):
            dp = np.gradient(pressure, dx, axis=2-i)
            accel = dp.reshape(-1)/rho - g - omega**2*rot
            norm2 = norm2 + accel.reshape(shape)[inner]**2
        weight = rho.reshape(shape)[inner][valid]
        add('force_mass', weight)
        add('force2', weight*norm2[valid])
    c = np.asarray(centers)
    central = c[np.isclose(c[:,0],c[:,0].min(),rtol=1.e-9)]
    out = dict(time_s=time_s, leaf_blocks=block_count,
               finest_diameter_cells=2*model['R_eq_cm']/finest,
               center_rho_cgs=central[:,1].mean(), center_T_K=central[:,2].mean())
    for name,points in zip(['equatorial_radius_cm','polar_radius_cm'],lines):
        arr = np.asarray(sorted(points))
        i = np.nonzero(arr[:,1] < safe_core)[0][0]
        if i == 0:
            raise ValueError('Central line fails to bracket the density isosurface')
        out[name] = np.interp(safe_core, arr[i-1:i+1,1][::-1], arr[i-1:i+1,0][::-1])
    out.update({k:sums[k] for k in ['mass_g','stellar_tracer_mass_g','atmosphere_tracer_mass_g',
                                    'core_mass_g','K_erg','W_erg','orbital_Lz','conserved_Lz']})
    out.update(core_mass_weighted_T_K=sums['core_temperature']/sums['core_mass_g'],
               core_mass_weighted_P_cgs=sums['core_pressure']/sums['core_mass_g'],
               core_fallback_mass_fraction=sums['core_fallback_g']/sums['core_mass_g'],
               core_at_floor_and_fallback_mass_fraction=sums['core_at_floor_and_fallback_g']/
                   sums['core_mass_g'],
               core_floor_mass_fraction=sums['core_at_temperature_floor_g']/sums['core_mass_g'],
               core_rms_meridional_velocity_over_dynamical=np.sqrt(sums['core_v_meridional2']/
                   sums['core_mass_g']*model['R_eq_cm']/(G*model['target_mass_g'])),
               force_rms_over_surface_gravity=np.sqrt(sums['force2']/sums['force_mass'])/
                   (G*model['target_mass_g']/model['R_eq_cm']**2),
               total_energy_erg=sums['U_plus_K_erg']+sums['W_erg'],
               virial_residual_over_binding=(2*sums['K_erg']+sums['W_erg']+
                                             3*sums['integrated_pressure_erg'])/abs(sums['W_erg']))
    for percent in (10,25):
        mass = sums[f'inner_{percent}_mass']
        if mass:
            out[f'inner_{percent}pct_radius_T_K'] = sums[f'inner_{percent}_temperature']/mass
    if floor_energy is not None:
        out['core_net_thermal_excess_over_floor_energy'] = (sums['core_net_thermal_excess_erg']/
                                                         sums['core_floor_energy_erg'])
        out['core_below_timmes_floor_mass_fraction'] = sums['core_below_floor_g']/sums['core_mass_g']
        out['core_energy_deficit_over_floor_energy'] = (sums['core_negative_excess_energy_erg']/
                                                        sums['core_floor_energy_erg'])
    return {key: value.item() if isinstance(value, np.generic) else value for key,value in out.items()}


def compare(initial, final, model):
    drift = {k:final[k]/initial[k]-1 for k in ['center_rho_cgs','center_T_K','equatorial_radius_cm',
        'polar_radius_cm','core_mass_weighted_T_K','core_mass_weighted_P_cgs','mass_g',
        'stellar_tracer_mass_g','total_energy_erg']}
    for key in ['inner_10pct_radius_T_K','inner_25pct_radius_T_K']:
        if key in initial and key in final:
            drift[key] = final[key]/initial[key]-1
    if model['breakup_fraction']:
        for k in ['orbital_Lz','conserved_Lz']:
            drift[k] = final[k]/initial[k]-1
    ndyn = (final['time_s']-initial['time_s'])/model['dynamical_time_s']
    thermal = dict(core_floor_mass=final['core_floor_mass_fraction'] <= .01,
                   central_temperature=abs(drift['center_T_K']) <= .10,
                   core_temperature=abs(drift['core_mass_weighted_T_K']) <= .10)
    goal = 4*np.pi/model['breakup_fraction'] if model['breakup_fraction'] else 10.
    shape = all(abs(drift[k]) < .01 for k in ['center_rho_cgs','equatorial_radius_cm',
                                               'polar_radius_cm'])
    return dict(initial=initial, final=final, fractional_changes=drift,
                thermal_checks=thermal, reached_duration=ndyn >= goal*(1-1.e-7),
                dynamical_times=ndyn, rotation_periods=ndyn*model['breakup_fraction']/(2*np.pi),
                within_one_percent_shape_density=shape)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    p.add_argument('initial', type=Path)
    p.add_argument('final', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--silo-library', type=Path)
    p.add_argument('--material', type=Path,
                   help='Independent Timmes reference grid from model.py for cold-energy check')
    p.add_argument('--require-thermal-health', action='store_true',
                   help='Fail on thermal thresholds at any elapsed time, including a pilot run')
    p.add_argument('--require-equilibrium', action='store_true',
                   help='Return a failure on incomplete duration or failed equilibrium criteria')
    args = p.parse_args()
    model = json.loads((args.model/'model.json').read_text())
    reader = SiloReader(args.silo_library)
    floor_energy = None
    if args.material:
        from scipy.interpolate import PchipInterpolator
        with np.load(args.material) as grid:
            if not np.isclose(grid['temp'][0],3000.):
                raise ValueError('Reference grid lacks a 3000 K row')
            floor_energy = PchipInterpolator(np.log(grid['rho']),np.log(grid['data'][:,0,1]),
                                             extrapolate=False)
    result = compare(measure(reader,args.initial,model,floor_energy),
                     measure(reader,args.final,model,floor_energy),model)
    text = json.dumps(result, indent=2, allow_nan=False)+'\n'
    print(text,end='')
    if args.output:
        args.output.write_text(text)
    if args.require_thermal_health and not all(result['thermal_checks'].values()):
        sys.exit(1)
    if args.require_equilibrium and not (all(result['thermal_checks'].values()) and
            result['within_one_percent_shape_density'] and result['reached_duration']):
        sys.exit(1)
