"""Isochrone fit by maximum likelihood: extinction and distance modulus of the best isochrone, for one age or a list of ages.

TERMINOLOGY
  likelihood  : probability of the observed stars for a given isochrone; every star counts with its own photometric error.
  f_bin       : share of stars on the sequence of equal-mass binaries (0.75 mag above the isochrone);  f_out : share of stars that do not follow the isochrone.
  prior       : what is known before the fit (distance from the parallaxes, A_V from the dust map or typed).
  BIC         : lower = better; an age with delta_BIC > 10 is strongly disfavoured.
WORKFLOW
  1) stars with good colours, without white dwarfs and faint red dwarfs; 2) dust-free isochrone(s); 3) A_V, DM, f_bin, f_out with the highest probability; 4) several ages: table sorted by BIC.
EXAMPLE
  python isochrone_fit.py UPK_185_stars.csv                              (uses the files that isochrone_cmd.py wrote beside it)
  python isochrone_fit.py stars.csv --isochrone iso.dat --dm 8.70 --av 0.38
  python isochrone_fit.py UPK_185_stars.csv --ages 8.0 8.9 0.05          (one download from CMD 3.9)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import extinction_isochrone as EXT
from ..stars import dm_prior_width, dust_prior, isofit_stars
from ._terminal import beside, cluster_name, earlier, finish, options, say, show, write

# ===================== RUN SETTINGS =====================
INPUT_FILE = ''                     # <name>_stars.csv of isochrone_cmd.py (needs Gmag, BPmag, RPmag; M_G_corr, Star_Type, phot_ok are used when present)
ISOCHRONE_FILE = ''                 # '' = <name>_isochrone_intrinsic.csv beside the input
DM = None                           # distance modulus of the prior; None = from the summary of isochrone_cmd.py
A_V = None                          # None = from the summary; a number = prior around it; 'free' = no prior
AGES = None                         # None = the age of the isochrone file; (first, last, step) = download these ages
# ========================================================


def run(stars, isochrones: dict, dm: float, av_prior: float | None = None, photsys: str | None = None, law: str | None = None, fit_binaries: bool = True, dm_sigma: float | None = None, **options_) -> dict:
    """stars: DataFrame; isochrones: {logAge: table without dust}. Returns dict(best, table (one row per age), n_excluded)."""
    use = isofit_stars(stars)
    rows, best = [], None
    for age, iso in isochrones.items():
        iso = iso[iso['label'] <= EXT.ISO_MAX_LABEL] if 'label' in iso else iso
        r = EXT.fit_isochrone_likelihood(stars[use], iso, dm, av_prior, 'sfd' if av_prior is not None or options_.get('av_max') else 'free', fit_binaries=fit_binaries,
                                         dm_prior_sigma=dm_sigma or dm_prior_width(10 ** ((dm + 5) / 5)), photsys=photsys, law=law, **options_)
        rows.append(dict(logAge=age, **{k: r[k] for k in ('A_V', 'A_V_err', 'E_BV', 'DM', 'DM_err', 'd_pc', 'f_bin', 'f_out', 'loglike', 'bic', 'n', 'converged')}))
        if best is None or r['bic'] < best['bic']:
            best = dict(r, logAge=age)
    t = pd.DataFrame(rows).sort_values('bic').reset_index(drop=True)
    t['delta_bic'] = t['bic'] - t['bic'].min()
    return dict(best=best, table=t, n_excluded=int((~use).sum()))


def main(argv=None):
    ap = options(__doc__, 'stars CSV', INPUT_FILE, has_figures=False)
    ap.add_argument('--isochrone', default=ISOCHRONE_FILE, help='isochrone without dust (.csv or .dat)')
    ap.add_argument('--age', type=float, default=None, help='logAge to take from a file with several ages')
    ap.add_argument('--ages', type=float, nargs=3, default=AGES, metavar=('FIRST', 'LAST', 'STEP'), help='fit a range of ages (download, or from --isochrone when it holds them)')
    ap.add_argument('--mh', type=float, default=None, help='[M/H] for the download')
    ap.add_argument('--dm', type=float, default=DM, help='distance modulus (prior)')
    ap.add_argument('--av', default=A_V, help="A_V (prior) or 'free'")
    ap.add_argument('--photsys', default='auto', choices=('auto', 'gaiaEDR3', 'gaiaDR4'), help='Gaia passbands')
    ap.add_argument('--no-binaries', action='store_true', help='fit without the binary sequence')
    a = ap.parse_args(argv)
    if not a.input:
        ap.error('no input file')
    name = a.name or cluster_name(a.input)
    d, e = pd.read_csv(a.input), earlier(a.input, name, 'isochrone')
    ps, dm = EXT.resolve_photsys(a.photsys, None, d.columns)[0], a.dm if a.dm is not None else e.get('DM')
    if dm is None:
        ap.error('no distance modulus: give --dm')
    if a.av == 'free' or (a.av is None and 'A_V' not in e):
        prior, more = None, {}
    elif a.av is not None:
        prior, more = float(a.av), {}
    else:
        prior, more = dust_prior(str(e.get('ebv_mode', '')), e['A_V'], e.get('A_V_map'), str(e.get('dust_corrected')) == 'True')
    f = a.isochrone or beside(a.input, name, 'isochrone_intrinsic.csv')
    if a.ages:
        lo, hi, st = a.ages
        if a.isochrone:
            isos = {round(q, 4): EXT.read_isochrone(a.isochrone, q) for q in np.arange(lo, hi + 0.5 * st, st)}
        else:
            g = EXT.fetch_isochrone_grid(0.5 * (lo + hi), a.mh if a.mh is not None else e.get('MH', 0.0), 0.5 * (hi - lo), st, ps)
            isos = {float(q): t for q, t in g.groupby('logAge')}
    elif f:
        iso = EXT.read_isochrone(f, a.age)
        isos = {float(iso['logAge'].iloc[0]) if 'logAge' in iso else float('nan'): iso}
    else:
        ap.error('no isochrone: run isochrone_cmd.py first, give --isochrone or --ages')
    r = run(d, isos, float(dm), prior, ps, e.get('ext_law') if isinstance(e.get('ext_law'), str) else None, not a.no_binaries, **more)
    b = r['best']
    t = show(f'Isochrone fit: {name}', [
        ('stars used', b['n'], '', f"{r['n_excluded']} left out"), ('logAge', b['logAge'], '', f"best of {len(r['table'])}" if len(r['table']) > 1 else ''), ('A_V', b['A_V'], 'mag', f"+- {b['A_V_err']:.3f}"), ('E(B-V)', b['E_BV'], 'mag'),
        ('DM', b['DM'], 'mag', f"+- {b['DM_err']:.3f}"), ('distance', b['d_pc'], 'pc'), ('f_bin', b['f_bin'], '', 'share on the binary sequence'), ('f_out', b['f_out'], '', 'share of outliers'), ('BIC', b['bic']), ('converged', b['converged'])])
    say('The binary share sits at its upper bound: age, A_V or distance of this isochrone do not fit the stars.' if not b['fit_valid'] else None,
        'A_V sits on its bound, so the bound and not the stars set it.' if b['av_pegged'] else None)
    if len(r['table']) > 1:
        print(r['table'].head(8).round(3).to_string(index=False))
    write(r['table'], a.out, f'{name}_isochrone_fit.csv')
    write(t, a.out, f'{name}_isochrone_fit_summary.csv')


if __name__ == '__main__':
    finish(main)
