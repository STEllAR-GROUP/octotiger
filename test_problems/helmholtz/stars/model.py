# Copyright (c) 2026 AUTHORS. Distributed under the Boost Software License, Version 1.0.
"""Generate spherical or uniformly rotating pure-carbon Timmes equilibria in CGS."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import zipfile

import numpy as np
from numpy.polynomial.legendre import leggauss, legval
from scipy.integrate import cumulative_trapezoid, solve_ivp, trapezoid
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator
from scipy.optimize import brentq

G = 6.67259e-8
MASS = 1.989e33
TC = 1e7
TFLOOR = 3000.


def reference_grid(oracle, table_dir, columns, destination):
    """Sample precisely the material components used by OctoTiger."""
    names = json.loads(columns.read_text())
    fields = [('pion_row', 'pele_row'), ('eion_row', 'eele_row'), ('sion_row', 'sele_row')]
    idx = [(names.index(a), names.index(b)) for a, b in fields]
    rho = np.geomspace(1.e-4, 3.e8, 1201)
    temp = np.geomspace(TFLOOR, 4.e7, 61)
    data = np.empty((len(rho), len(temp), len(fields)))
    with tempfile.TemporaryFile(mode='w+') as states:
        for r in rho:
            for t in temp:
                states.write(f'{t:.15e} {r:.15e} 12 6\n')
        states.seek(0)
        with subprocess.Popen([oracle.resolve()], stdin=states, stdout=subprocess.PIPE,
                              text=True, cwd=table_dir) as proc:
            for output in data.reshape((-1, len(fields))):
                line = proc.stdout.readline().split()
                if len(line) != len(names) or float(line[0]) != 0:
                    raise ValueError(f'Timmes failed at output {line[:5]}')
                output[:] = [float(line[a]) + float(line[b]) for a, b in idx]
            if proc.stdout.read().strip() or proc.wait():
                raise ValueError('Unexpected Timmes result count or failure')
    if not np.isfinite(data).all() or np.any(np.diff(data[:,:,2],axis=1) <= 0):
        raise ValueError('Nonfinite material data or nonmonotonic entropy')
    np.savez(destination, rho=rho, temp=temp, data=data)
    def digest(path):
        sha = hashlib.sha256()
        with path.open('rb') as stream:
            while chunk := stream.read(1024*1024):
                sha.update(chunk)
        return sha.hexdigest()
    provenance = {'oracle_sha256':digest(oracle), 'table_sha256':digest(table_dir/'helm_table.dat'),
                  'columns_sha256':digest(columns), 'density_points':len(rho),
                  'temperature_points':len(temp)}
    destination.with_suffix('.json').write_text(json.dumps(provenance,indent=2)+'\n')


class Adiabat:
    def __init__(self, grid, central_density):
        rho, temp, data = grid['rho'], grid['temp'], grid['data']
        logrho, logt = np.log(rho), np.log(temp)
        sc = RegularGridInterpolator((logrho, logt), data[:, :, 2])(
            [[np.log(central_density), np.log(TC)]]).item()
        # Outside the isentropic interior the temperature floor defines a thin
        # isothermal envelope. Its outermost finite density bounds the model.
        curve = np.array([np.interp(sc, row[:, 2], logt) for row in data])
        j = np.clip(np.searchsorted(logt, curve) - 1, 0, len(logt) - 2)
        mix = (curve - logt[j]) / (logt[j + 1] - logt[j])
        i = np.arange(len(rho))
        p, e = np.exp((np.log(data[i, j, :2]) * (1 - mix[:, None])
                       + np.log(data[i, j + 1, :2]) * mix[:, None])).T
        # Integrate dH = dP / rho to include the floor envelope consistently.
        slope = PchipInterpolator(logrho, np.log(p)).derivative()(logrho)
        h = cumulative_trapezoid(slope * p / rho, logrho, initial=0.)
        self.energy = PchipInterpolator(logrho, np.log(e))
        self.logp = PchipInterpolator(logrho, np.log(p))
        self.logt = PchipInterpolator(logrho, curve)
        self.h_of_rho = PchipInterpolator(logrho, h)
        self.rho_of_h = PchipInterpolator(h, logrho, extrapolate=False)
        self.sc = sc
        self.floor_top = rho[np.where(curve <= np.log(TFLOOR) + 1.e-6)[0][-1]]

    def density(self, h):
        return np.where(h > 0., np.exp(self.rho_of_h(np.maximum(h, 0.))), 0.)


def spherical(grid, central_rho):
    curve = Adiabat(grid, central_rho)
    hc = curve.h_of_rho(np.log(central_rho))
    def deriv(r, state):
        h, m = state
        return [-G * m / r**2, 4 * np.pi * r**2 * curve.density(h)]
    def surface(r, state):
        return state[0]
    surface.terminal = True
    sol = solve_ivp(deriv, (1., 2.e9), [hc, 4*np.pi*central_rho/3], events=surface,
                    rtol=1.e-8, atol=[1.e5, 1.e10], dense_output=True)
    if not sol.t_events[0].size:
        raise RuntimeError('Could not locate the spherical stellar surface')
    return sol, curve


def gravity(r, mesh_rho, mu, weights, max_l=12):
    """Isolated even-Legendre-multipole Poisson integral in spherical coordinates."""
    phi = np.zeros_like(mesh_rho)
    for l in range(0, max_l + 1, 2):
        coeff = np.zeros(l + 1)
        coeff[l] = 1
        p = legval(mu, coeff)
        moment = mesh_rho @ (weights * p)
        # Dimensionless radii avoid overflow of high dimensional powers.
        x = r / r[-1]
        inner = cumulative_trapezoid(moment * x**(l + 2), x, initial=0.)
        outer_source = np.zeros_like(r)
        outer_source[1:] = moment[1:] * x[1:]**(1-l)
        outer = -cumulative_trapezoid(outer_source[::-1], x[::-1], initial=0.)[::-1]
        part = outer * x**l
        part[1:] += inner[1:] / x[1:]**(l+1)
        phi -= (4*np.pi*G*r[-1]**2 * part)[:, None] * p
    return phi


def generate(grid, rotation, dest, samples):
    center = brentq(lambda r: spherical(grid, r)[0].y[1, -1]/MASS - 1, 1.e7, 1.e8)
    sol, curve = spherical(grid, center)
    rs = sol.t[-1]
    r = np.linspace(0, 1.5*rs, 1001)
    nodes, weights = leggauss(32)
    mu, weights = (nodes+1)/2, weights/2
    rho_s = curve.density(sol.sol(np.minimum(r, rs))[0])
    rho_s[r >= rs] = 0.
    rho = np.repeat(rho_s[:, None], len(mu), axis=1)
    req = rs
    rperp2 = r[:, None]**2 * (1 - mu**2)
    dvol = 4*np.pi*r[:, None]**2 * weights
    def mass(d):
        return trapezoid(np.sum(d*dvol, axis=1), r)
    for iteration in range(200):
        phi = gravity(r, rho, mu, weights)
        omega = rotation * np.sqrt(G*MASS/req**3)
        psi = phi - 0.5*omega**2 * rperp2
        curve = Adiabat(grid, rho[0].mean())
        def residual(hc):
            return mass(curve.density(hc - (psi - phi[0, 0]))) / MASS - 1
        hc0 = curve.h_of_rho(np.log(rho[0].mean()))
        hc = brentq(residual, .8*hc0, 1.2*hc0)
        h = hc - (psi - phi[0, 0])
        new = curve.density(h)
        # Extrapolate the quadrature points to the equator and pole using mu^2.
        equatorial_h = h[:, 0] + (h[:, 1]-h[:, 0]) * (-mu[0]**2)/(mu[1]**2-mu[0]**2)
        polar_h = h[:, -1] + (h[:, -1]-h[:, -2]) * (1-mu[-1]**2)/(mu[-1]**2-mu[-2]**2)
        def edge(field):
            i = np.where(field <= 0.)[0][0]
            return np.interp(0., field[i-1:i+1][::-1], r[i-1:i+1][::-1])
        req = edge(equatorial_h)
        rp = edge(polar_h)
        error = np.max(abs(rho-new)) / np.max(new)
        rho += .55 * (new-rho)
        if error < 2.e-8:
            break
    else:
        raise RuntimeError(f'Self-consistent field did not converge: {error}')
    # Interpolate H onto the cell centers expected by rotating_star.cpp.
    angles = np.r_[0., mu, 1.]
    field = RegularGridInterpolator((r, angles), np.column_stack([equatorial_h,h,polar_h]),
                                    bounds_error=False, fill_value=-1.)
    length = 1.12*req
    time = np.sqrt(length**3 / (G*MASS))
    spacing = length / samples
    x = (np.arange(2*samples) - samples + .5) * spacing
    R, Z = x[:, None], x[None, :]
    radius = np.hypot(R, Z)
    density = curve.density(field((radius, np.abs(Z)/radius)))
    physical_e = density*np.exp(curve.energy(np.log(np.maximum(density, grid['rho'][0]))))
    values = np.stack([density / (MASS/length**3),
                       physical_e / (MASS/(length*time**2))], axis=-1)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/'rotating_star.bin').open('wb') as stream:
        stream.write(struct.pack('=iid', samples, samples, omega*time))
        values.astype('=f8').tofile(stream)
    # Compute continuum force and scalar virial residual independently of the
    # update norm; report a radial and angular enthalpy-gradient residual.
    safe = np.maximum(rho, grid['rho'][0])
    p = np.where(rho>0, np.exp(curve.logp(np.log(safe))), 0.)
    hh = np.where(rho>0, curve.h_of_rho(np.log(safe)), 0.)
    balance = hh + psi
    mask = rho > .01 * rho.max()
    radial = np.gradient(balance, r, axis=0, edge_order=2)
    angular = np.gradient(balance, mu, axis=1, edge_order=2)
    angular = angular * np.sqrt(1.-mu**2) / np.where(r[:, None] > 0, r[:, None], 1.)
    def integral(f):
        return trapezoid(np.sum(f*dvol, axis=1), r)
    W = integral(.5*rho*phi)
    kinetic = integral(.5*rho*omega**2*rperp2)
    meta = dict(mass_g=mass(rho), target_mass_g=MASS, central_rho_cgs=rho[0].mean(),
                central_T_K=np.exp(curve.logt(np.log(rho[0].mean()))), target_T_K=TC,
                isentropic_s_cgs=curve.sc, floor_envelope_rho_cgs=curve.floor_top,
                R_eq_cm=req, R_pole_cm=rp, omega_rad_s=omega, breakup_fraction=rotation,
                dynamical_time_s=np.sqrt(req**3/(G*MASS)), code_to_cm=length,
                code_to_g=MASS, code_to_s=time, model_grid_halfwidth=samples,
                iterations=iteration+1, scf_relative_change=error,
                force_rms_over_surface_gravity=np.sqrt(integral(rho*mask*(radial**2+angular**2))/
                                                      integral(rho*mask))/(G*MASS/req**2),
                virial_residual_over_binding=(2*kinetic+W+3*integral(p))/abs(W))
    (dest/'model.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fortran', type=Path, required=True)
    parser.add_argument('--table-dir', type=Path, required=True)
    parser.add_argument('--columns', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=400)
    parser.add_argument('--reuse-grid', action='store_true',
                        help='Reuse the existing material.npz in the output directory')
    parser.add_argument('--smoke-archive', type=Path, help='Also write a 48-cell-halfwidth spherical fixture')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    cache = args.output/'material.npz'
    if not args.reuse_grid:
        reference_grid(args.fortran, args.table_dir, args.columns, cache)
    with np.load(cache) as table:
        grid = dict(table)
    for name, rotation in [('sphere', 0.), ('rotating', .3)]:
        generate(grid, rotation, args.output/name, args.samples)
    if args.smoke_archive:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp)
            generate(grid, 0., fixture, 48)
            with zipfile.ZipFile(args.smoke_archive, 'w', zipfile.ZIP_DEFLATED) as archive:
                for name in ['rotating_star.bin', 'model.json']:
                    entry = zipfile.ZipInfo(name)
                    entry.compress_type = zipfile.ZIP_DEFLATED
                    archive.writestr(entry, (fixture/name).read_bytes())
