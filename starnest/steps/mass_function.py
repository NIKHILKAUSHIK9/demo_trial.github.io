"""Mass function of a cluster: slope Gamma above the completeness limit and comparison with Salpeter, Kroupa and Chabrier.

TERMINOLOGY
  Gamma            : slope of log(dN / dlogM) against log M; Salpeter = -1.35.
  completeness limit : lowest mass at which (nearly) all stars are in the list; only stars above it are fitted.
  MLE              : maximum likelihood fit of a power law to the single masses (no bins); the error comes from 1000 bootstrap samples.
  chi2_nu          : distance between counts and a model per degree of freedom (Cash statistic when a bin holds few stars).
WORKFLOW
  1) masses, without giants, white dwarfs and masses that are only rough; 2) limit: --min-mass, else measured G_lim -> mass on the isochrone, else the default of 0.2 Msun;
  3) slope; 4) counts per bin against the three models; 5) tables and figure.
EXAMPLE
  python mass_function.py UPK_185_stars.csv                       (limit from the files of the earlier steps beside it)
  python mass_function.py my_masses.csv --min-mass 0.5            (any CSV with a column MC_Mass, Mass or mass)
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .. import extinction_isochrone as EXT
from .. import imf as IMF
from .. import paper_figures as PF
from ..stars import EVOLVED_TYPES, measured_mass_limit
from ._terminal import beside, cluster_name, earlier, finish, options, say, show, write, write_figures

# ===================== RUN SETTINGS =====================
INPUT_FILE = ''                     # CSV with one mass per star (Msun)
MASS_COLUMN = ''                    # '' = MC_Mass, Mass or mass
MIN_MASS = None                     # completeness limit (Msun); None = measured
METHOD = 'mle'                      # mle | binned
BINS = None                         # None = chosen from the number of stars
# ========================================================


def star_masses(d, column: str = MASS_COLUMN) -> tuple:
    """(masses usable for a mass function, number of evolved stars left out, number of rough masses left out)"""
    col = column or next((c for c in ('MC_Mass', 'Mass', 'mass') if c in d), None)
    if col is None or col not in d:
        raise ValueError(f'no mass column found (columns: {list(d.columns)[:12]} ...): name it with --mass-column')
    k = d[~d['Star_Type'].isin(EVOLVED_TYPES)] if 'Star_Type' in d else d
    m, rough = IMF.mass_sample(k, mass_col=col)
    return m[np.isfinite(m) & (m >= IMF.M_MIN_FLOOR) & (m <= IMF.M_MAX_CAP)], len(d) - len(k), rough


def find_limit(path: str, name: str, min_mass: float | None = MIN_MASS, g_lim: float | None = None) -> tuple:
    """(limit in Msun, where it comes from). Order: typed mass; measured G_lim with the isochrone, DM and A_V of the earlier steps; default."""
    if min_mass is not None:
        return float(min_mass), 'typed'
    e = earlier(path, name, 'membership', 'isochrone')
    f = beside(path, name, 'isochrone_intrinsic.csv')
    g = g_lim if g_lim is not None else e.get('G_lim')
    if f and isinstance(g, float) and np.isfinite(g) and 'DM' in e:
        r = measured_mass_limit(g, e['DM'], e['A_V'], EXT.read_isochrone(f), e.get('photsys'), e.get('ext_law'))
        return r['m_min'], f"measured: G_lim = {g:g}" + (' (outside the isochrone: a bound, not a measurement)' if r['clipped'] else '')
    return 10 ** IMF.FIT_MIN_LOGM, 'default, NOT measured'


def run(masses, min_mass: float, method: str = METHOD, bins: int | None = BINS):
    """masses: array (Msun). Returns IMFResult (bins, chi2, curves, meta)."""
    return IMF.compute_imf(masses, None, fit_min_logm=math.log10(min_mass), n_bins=bins, method=method)


def main(argv=None):
    ap = options(__doc__, 'CSV with masses', INPUT_FILE)
    ap.add_argument('--mass-column', default=MASS_COLUMN, help='column with the masses (Msun)')
    ap.add_argument('--min-mass', type=float, default=MIN_MASS, help='completeness limit (Msun)')
    ap.add_argument('--g-lim', type=float, default=None, help='completeness limit as G magnitude (needs the isochrone files beside the input)')
    ap.add_argument('--method', default=METHOD, choices=('mle', 'binned'), help='slope from single masses or from the bins')
    ap.add_argument('--bins', type=int, default=BINS, help='number of mass bins')
    a = ap.parse_args(argv)
    if not a.input:
        ap.error('no input file')
    name = a.name or cluster_name(a.input)
    m, n_ev, n_rough = star_masses(pd.read_csv(a.input), a.mass_column)
    lim, src = find_limit(a.input, name, a.min_mass, a.g_lim)
    r = run(m, lim, a.method, a.bins)
    q = r.meta
    t = show(f'Mass function: {name}', [
        ('masses', q['n_masses'], '', f'{n_ev} evolved stars and {n_rough} rough masses left out'), ('completeness limit', lim, 'Msun', src), ('log M limit', q['fit_min_logm']), ('stars in the fit', (q['mle'] or {}).get('n', q['n_in_fit'])),
        ('Gamma', q['fit_gamma'], '', f"+- {q['fit_gamma_err']:.3f} ({q['method']}); Salpeter = -1.35"), ('Gamma_err', q['fit_gamma_err']), ('Gamma from the bins', q['binned']['gamma'], '', f"+- {q['binned']['gamma_err']:.3f}"), ('bins', q['n_bins'])]
        + [(f"{c['Model']} chi2_nu", c['red_chi2'], '', f"{c['stat']}, {c['dof']} degrees of freedom") for c in r.chi2.sort_values('red_chi2').to_dict('records')])
    say(IMF.lower_edge_warning(q['mle'], 'default' if src.startswith('default') else 'user' if src == 'typed' else 'measured'))
    write(r.bins, a.out, f'{name}_mass_function_bins.csv')
    write(t, a.out, f'{name}_mass_function_summary.csv')
    write_figures({'plot-imf': PF.imf_traces(r)}, a.out, name, a.journal, a.fig_width, a.formats)


if __name__ == '__main__':
    finish(main)
