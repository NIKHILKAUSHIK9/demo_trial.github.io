"""Dynamical state of a cluster: mass segregation, tidal radius, relaxation time and the orbit in the Milky Way.

TERMINOLOGY
  Lambda_MSR      : length of the shortest tree through N random stars / through the N heaviest stars; > 1 = the heavy stars sit closer together.
  tidal radius    : distance from the centre at which the Milky Way pulls stars away.
  relaxation time : time in which encounters between the stars change their motions; a cluster much older than this has mixed.
  tail check      : is the cluster stretched along its orbit? Only a hint: the member list does not contain a wide field.
WORKFLOW
  1) mass per star (binary-aware when binaries_total_mass.py has run); 2) positions on the sky in pc; 3) Lambda_MSR against 100 random samples; 4) tidal radius from the total mass;
  5) relaxation time from sigma_1D; 6) orbit when a radial velocity is known (needs galpy); 7) tables and figure.
EXAMPLE
  python dynamics.py UPK_185_stars.csv                                 (uses the summaries of the earlier steps beside it)
  python dynamics.py stars.csv --mass 210 --sigma 0.35 --log-age 8.45
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import dynamics as DYN
from .. import kinematics as KIN
from .. import paper_figures as PF
from ..stars import best_masses, total_star_number
from ._terminal import beside, cluster_name, earlier, finish, options, say, show, write, write_figures

# ===================== RUN SETTINGS =====================
INPUT_FILE = ''                     # <name>_stars.csv: RA_ICRS, DE_ICRS, Plx, MC_Mass (pmRA, pmDE and their errors for sigma_1D; RV for the orbit)
TOTAL_MASS = None                   # Msun; None = from binaries_total_mass.py, else the sum of the observed stars (a lower limit)
SIGMA_1D = None                     # km/s; None = from kinematics.py, else measured here
PARALLAX_ZERO_POINT = 0.0           # mas
# ========================================================


def run(stars, mass: float | None = TOTAL_MASS, sigma: float | None = SIGMA_1D, log_age: float | None = None, binaries=None, n_unseen: float | None = None, rv: float | None = None,
        plx_zp: float = PARALLAX_ZERO_POINT, orbit: bool = True) -> dict:
    """stars, binaries: DataFrames. Returns dict(msr (table), r_t_pc, relaxation, orbit, ...)."""
    d = stars.copy()
    d['Plx'] = d['Plx'] - plx_zp
    masses, notes = best_masses(d, binaries), []
    ra, dec = d['RA_ICRS'].to_numpy(float), d['DE_ICRS'].to_numpy(float)
    if ra.max() - ra.min() > 180:                                              # cluster across RA = 0
        ra = np.where(ra < 180, ra + 360, ra)
    d_pc = float(1000.0 / np.nanmedian(d['Plx'].where(d['Plx'] > 0)))
    msr = DYN.mass_segregation_ratio(np.column_stack(KIN.tangent_offsets(ra, dec)) * d_pc, masses)
    m_t = float(mass) if mass else float(np.nansum(masses))
    out = dict(msr=msr, mass=m_t, mass_source='given' if mass else 'sum of the observed stars (lower limit)', d_pc=d_pc, r_t_pc=DYN.tidal_radius(m_t), r_hn_pc=KIN.half_number_radius_pc(ra, dec, d_pc), notes=notes)
    if sigma is None or rv is None:
        try:
            v = KIN.compute_velocities(d[d['Quality_flag'] != 'unvetted'] if 'Quality_flag' in d else d, n_boot=100)
            sigma, rv = sigma or v['sigma_1d_kms'], v['rv_cluster_kms'] if rv is None else rv
        except (ValueError, KeyError) as e:
            notes.append(f'velocity dispersion unavailable: {e}')
    if sigma and not out['r_hn_pc'] > 0:
        notes.append('relaxation time skipped: all stars have the same position')
    elif sigma:
        n = total_star_number(masses, m_t, n_unseen)
        out['relaxation'] = dict(DYN.relaxation_time(n, out['r_hn_pc'] * 4.0 / 3.0, float(sigma)), n_total=n, sigma=float(sigma))
        if log_age is not None:
            out['relaxation']['age_over_trelax'] = float(10 ** log_age / 1e6 / out['relaxation']['t_relax_myr'])
    if orbit and rv is not None and np.isfinite(rv):
        try:
            k3 = KIN.kin3d(ra, dec, d['Plx'].to_numpy(float), d['e_Plx'].to_numpy(float))
            out['orbit'] = DYN.orbit_tail_check(float(np.median(ra)), float(np.median(dec)), float(np.nanmedian(d['Plx'])), float(np.median(d['pmRA'])), float(np.median(d['pmDE'])), float(rv), k3['P'])
        except (RuntimeError, ValueError, KeyError) as e:
            notes.append(f'orbit / tail check skipped: {e}')
    elif orbit:
        notes.append('orbit / tail check skipped: no radial velocity of the cluster (needs at least 3 stars with one)')
    return out


def main(argv=None):
    ap = options(__doc__, 'stars CSV', INPUT_FILE)
    ap.add_argument('--mass', type=float, default=TOTAL_MASS, help='total mass (Msun)')
    ap.add_argument('--sigma', type=float, default=SIGMA_1D, help='velocity dispersion sigma_1D (km/s)')
    ap.add_argument('--log-age', type=float, default=None, help='log10(age / yr)')
    ap.add_argument('--rv', type=float, default=None, help='radial velocity of the cluster (km/s) for the orbit')
    ap.add_argument('--plx-zp', type=float, default=None, help='parallax zero-point (mas)')
    ap.add_argument('--no-orbit', action='store_true', help='skip the orbit')
    a = ap.parse_args(argv)
    if not a.input:
        ap.error('no input file')
    name = a.name or cluster_name(a.input)
    d, e, b = pd.read_csv(a.input), earlier(a.input, name, 'isochrone', 'binaries', 'kinematics'), beside(a.input, name, 'binaries.csv')
    typed = a.mass is not None
    r = run(d, a.mass if typed else e.get('M_T'), a.sigma or e.get('sigma_1D'), a.log_age if a.log_age is not None else e.get('logAge'), pd.read_csv(b) if b else None, None if typed else e.get('N_unseen'),
            a.rv, a.plx_zp if a.plx_zp is not None else e.get('plx_zp', PARALLAX_ZERO_POINT), not a.no_orbit)
    x, o = r.get('relaxation') or {}, r.get('orbit') or {}
    rows = [('stars', len(d)), ('distance', r['d_pc'], 'pc'), ('total mass', r['mass'], 'Msun', r['mass_source'])]
    rows += [(f"Lambda_MSR, {int(q['N'])} heaviest", q['Lambda'], '', f"68 %: {q['Lambda_lo']:.2f} to {q['Lambda_hi']:.2f}") for q in r['msr'].to_dict('records')]
    rows += [('half-number radius', r['r_hn_pc'], 'pc'), ('tidal radius', r['r_t_pc'], 'pc')]
    if x:
        rows += [('sigma_1D', x['sigma'], 'km/s'), ('number of stars', x['n_total'], '', 'with the unseen ones'), ('relaxation time', x['t_relax_myr'], 'Myr'), ('age / relaxation time', x.get('age_over_trelax'))]
    if o:
        rows += [('elongation', o['elongation']), ('angle to the orbit', o['angle_deg'], 'deg'), ('angle orbit - line of sight', o['los_angle_deg'], 'deg'),
                 ('tail-like', 'cannot be judged' if o['los_degenerate'] else o['tail_like'], '', 'orbit close to the line of sight, where parallax errors stretch every cluster' if o['los_degenerate'] else 'hint only')]
    t = show(f'Dynamics: {name}', rows)
    say(*r['notes'], 'The mass is a lower limit, so tidal radius and relaxation time are too small.' if 'lower' in r['mass_source'] else None)
    write(r['msr'], a.out, f'{name}_mass_segregation.csv')
    write(t, a.out, f'{name}_dynamics_summary.csv')
    if o:
        write(pd.DataFrame(np.column_stack([o['t_myr'], o['orbit_path_pc']]), columns=['t_Myr', 'x_pc', 'y_pc', 'z_pc']), a.out, f'{name}_orbit.csv')
    write_figures({'dyn-msr': PF.msr_traces(r['msr'])}, a.out, name, a.journal, a.fig_width, a.formats)


if __name__ == '__main__':
    finish(main)
