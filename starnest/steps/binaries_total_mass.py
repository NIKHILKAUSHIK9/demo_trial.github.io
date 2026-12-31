"""Unresolved binaries and total mass of a cluster, by comparison with a synthetic cluster (Monte Carlo).

TERMINOLOGY
  synthetic cluster : 10 000 single and binary stars drawn from the isochrone; every real star gets the masses of its nearest synthetic star.
  q                 : mass ratio of a binary, companion / primary.
  binary_prob       : share of Monte-Carlo runs in which the star was matched with a binary. It rests on the assumed binary share, it is not a detection.
  M_T               : total mass = observed stars and companions + unseen faint stars + white dwarfs + giants. The unseen part extrapolates the mass function.
WORKFLOW
  1) dust-free isochrone (pre-main sequence and main sequence) + dust; 2) synthetic cluster at the distance of the cluster; 3) nearest match in (G, BP-RP), repeated;
  4) masses, binary share; 5) slope above the completeness limit; 6) total mass; 7) tables.
EXAMPLE
  python binaries_total_mass.py UPK_185_stars.csv                 (uses the files of the earlier steps beside it)
  python binaries_total_mass.py stars.csv --isochrone iso.dat --dm 8.70 --av 0.38 --min-mass 0.35
"""
from __future__ import annotations

import math

import pandas as pd

from .. import binaries as BIN
from .. import ext_law as LAW
from .. import extinction_isochrone as EXT
from ..stars import main_sequence_part, total_mass
from ._terminal import beside, cluster_name, earlier, finish, options, say, show, write
from .mass_function import find_limit

# ===================== RUN SETTINGS =====================
INPUT_FILE = ''                     # <name>_stars.csv of isochrone_cmd.py (needs Gmag, BPmag, RPmag; Star_Type and MC_Mass are used for the giants)
ISOCHRONE_FILE = ''                 # '' = <name>_isochrone_intrinsic.csv beside the input
BINARY_FRACTION = BIN.F_BIN         # assumed share of binaries
N_SYNTHETIC, N_RUNS = BIN.N_SYNTH, BIN.N_MC
SEED = BIN.BIN_SEED
# ========================================================


def run(stars, isochrone0, dm: float, av: float, min_mass: float, f_bin: float = BINARY_FRACTION, n_synth: int = N_SYNTHETIC, n_mc: int = N_RUNS, seed: int = SEED,
        photsys: str | None = None, law: str | None = None) -> tuple:
    """Returns (table per star, mass dict or None, message)."""
    iso = LAW.redden(main_sequence_part(isochrone0), av, photsys, law)              # every component is dimmed by its own extinction before the fluxes are added
    tab = BIN.assign_masses(stars, iso, dm, 0.0, 0.0, 0.0, n_synth=n_synth, f_bin=f_bin, n_mc=n_mc, seed=seed)
    try:
        return tab, total_mass(tab, stars, isochrone0, math.log10(min_mass), f_bin), None
    except ValueError as e:
        return tab, None, f'total mass not computed: {e}'


def main(argv=None):
    ap = options(__doc__, 'stars CSV', INPUT_FILE, has_figures=False)
    ap.add_argument('--isochrone', default=ISOCHRONE_FILE, help='isochrone without dust (.csv or .dat)')
    ap.add_argument('--age', type=float, default=None, help='logAge to take from a file with several ages')
    ap.add_argument('--dm', type=float, default=None, help='distance modulus (default: from the isochrone step)')
    ap.add_argument('--av', type=float, default=None, help='A_V (default: from the isochrone step)')
    ap.add_argument('--min-mass', type=float, default=None, help='completeness limit (Msun; default: measured)')
    ap.add_argument('--f-bin', type=float, default=BINARY_FRACTION, help='assumed share of binaries')
    ap.add_argument('--photsys', default='auto', choices=('auto', 'gaiaEDR3', 'gaiaDR4'), help='Gaia passbands')
    a = ap.parse_args(argv)
    if not a.input:
        ap.error('no input file')
    name = a.name or cluster_name(a.input)
    d, e = pd.read_csv(a.input), earlier(a.input, name, 'isochrone')
    dm, av, f = a.dm if a.dm is not None else e.get('DM'), a.av if a.av is not None else e.get('A_V'), a.isochrone or beside(a.input, name, 'isochrone_intrinsic.csv')
    if dm is None or av is None or not f:
        ap.error('needs the files of isochrone_cmd.py beside the input, or --isochrone, --dm and --av')
    lim, src = find_limit(a.input, name, a.min_mass)
    ps = EXT.resolve_photsys(a.photsys, None, d.columns)[0]
    tab, m, msg = run(d, EXT.read_isochrone(f, a.age), dm, av, lim, a.f_bin, photsys=ps, law=e.get('ext_law'))
    n_un = int(tab['MC_Mass'].isna().sum())
    rows = [('stars', len(tab)), ('stars without a match', n_un, '', f'farther than {BIN.MATCH_MAX_DIST} mag from every synthetic star'), ('binaries', int(tab['is_binary'].sum()), '', f'with an assumed share of {a.f_bin:g}'),
            ('completeness limit', lim, 'Msun', src)]
    if m:
        rows += [('M_T', m['M_T'], 'Msun', 'total mass'), ('M_obs', m['M_obs'], 'Msun', 'observed stars and companions'), ('M_unseen', m['M_unseen'], 'Msun', 'extrapolated'), ('N_unseen', m['N_unseen'], '', 'extrapolated'),
                 ('M_WD', m['M_WD'], 'Msun', 'white dwarfs, extrapolated'), ('Gamma', m['gamma'], '', 'of the primaries'), ('turn-off mass', m['m_turnoff'], 'Msun')]
    t = show(f'Binaries and total mass: {name}', rows)
    say(msg, f'{n_un} of {len(tab)} stars have no match: isochrone, A_V or DM do not describe them, masses are unreliable.' if n_un > 0.2 * len(tab) else None)
    out = tab.copy()
    for c in ('Source', 'Gmag', 'BPmag', 'RPmag'):
        if c in d:
            out.insert(0, c, d[c].to_numpy())
    write(out, a.out, f'{name}_binaries.csv')
    write(t, a.out, f'{name}_binaries_summary.csv')


if __name__ == '__main__':
    finish(main)
