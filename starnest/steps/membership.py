"""Which stars of a Gaia field belong to the cluster: quality cuts, distance window and a Gaussian mixture in proper motion and parallax.

TERMINOLOGY
  RUWE, gofAL, Nper : Gaia quality numbers (small RUWE and gofAL = clean single star; Nper = number of visibility periods).
  half width        : the parallax window keeps stars with distances distance +- half width; 'auto' = 5 sigma of the member parallaxes.
  GMM, K, BIC       : mixture of K Gaussians; K is the one with the lowest Bayesian Information Criterion.
  PMemb             : probability that a star belongs to the cluster component (the tightest Gaussian); members have PMemb >= cutoff.
  G_lim             : faintest G at which the quality cuts still keep a constant share of the cluster stars.
WORKFLOW
  1) read the raw Gaia file (DR3 or DR4, any of the two column styles); 2) quality cuts of that release; 3) window, K = 2 to 6, best BIC; 4) PMemb and members;
  5) provisional star types; 6) completeness curve; 7) tables and figures.
EXAMPLE
  python membership.py UPK_185_DR4_raw.csv --distance 546
  python membership.py field.csv --distance 546 --half-width 70 --check
"""
from __future__ import annotations

import math

import numpy as np

from .. import gmm as GMM
from .. import paper_figures as PF
from ..gaia_release import PLX_CORRECTIONS, load_gaia_csv
from ..stars import provisional_types
from ._terminal import cluster_name, finish, options, say, show, write, write_figures

# ===================== RUN SETTINGS =====================
INPUT_FILE = ''                     # raw Gaia CSV; '' = give it on the command line
DISTANCE_PC = None                  # distance of the cluster from the literature (pc); required
HALF_WIDTH = 'auto'                 # 'auto' or a number (pc)
RELEASE = 'auto'                    # auto | DR3 | DR4
CUTS = {}                           # {} = preset of the release; change single cuts here, e.g. {'RUWE_MAX': 1.4, 'E_PM_MAX': 0.1, 'PLX_SNR_MIN': 5, 'GOFAL_MAX': 3, 'NPER_MIN': 10}
CUTOFF = 0.5                        # members have PMemb >= this
PARALLAX_ZERO_POINT = 0.0           # mas, subtracted from every parallax
# ========================================================


def run(path: str, distance: float, half_width='auto', release: str = RELEASE, cuts: dict | None = None, cutoff: float = CUTOFF, k: int | None = None, plx_zp: float = PARALLAX_ZERO_POINT,
        plx_correction: str = 'auto', cluster_rule: str | None = None, lit_pm=None, lit_plx: float | None = None) -> dict:
    """Returns dict(members, field, result, info, completeness, window, distance_pc, half_width_pc, auto, cuts)."""
    raw, info = load_gaia_csv(path, release, plx_correction)
    miss = GMM.validate_columns(raw)
    if miss:
        raise ValueError(f'columns missing in {path}: {miss}')
    rel = info['release'] if info['release'] in GMM.QUALITY_BY_RELEASE else 'DR3'
    q = dict(GMM.quality_for(rel), **(CUTS if cuts is None else cuts))
    clean = GMM.apply_quality_cuts(raw, q)
    kw = dict(cutoff=cutoff, k=k, plx_zp=plx_zp, optimizer=GMM.OPTIMIZER, cluster_rule=cluster_rule or GMM.CLUSTER_RULE, lit_pm=lit_pm, lit_plx=lit_plx)
    auto = GMM.auto_half_width(clean, distance, **kw) if half_width == 'auto' else None
    hw = auto['half_width'] if auto else float(half_width)
    res = GMM.run_gmm(clean, distance_lit_pc=distance, half_width_pc=hw, **kw)
    d = res.summary['distance_from_members_pc']
    members = provisional_types(res.members, 5 * math.log10(d) - 5 if math.isfinite(d) else 0.0)
    raw_win, clean_win = GMM.distance_window(raw, distance, hw, plx_zp), res.working
    if GMM.COMPLETE_PREFILTER and len(res.members) >= 5:                          # same cluster-like stars before and after the cuts
        raw_win, clean_win = GMM.cluster_compatible(raw_win, res.members), GMM.cluster_compatible(clean_win, res.members)
    comp = GMM.completeness_curve(raw_win, clean_win, bins=GMM.G_BINS_BY_RELEASE.get(rel, GMM.G_BINS))
    return dict(members=members, field=res.non_members, result=res, info=info, completeness=comp, window=GMM.window_check(clean, res.members, distance, hw, plx_zp), distance_pc=d,
                half_width_pc=hw, auto=auto, cuts=q, n_raw=len(raw), n_clean=len(clean))


def check(res, n_draws: int | None = None) -> tuple:
    """Reliability: PMemb again for proper motions and parallaxes moved within their errors, and a second method (HDBSCAN). Returns (table, HDBSCAN numbers)."""
    rs, hd = GMM.resample_pmemb(res, n_draws), GMM.hdbscan_crosscheck(res)
    return res.working.loc[rs.index, ['PMemb']].join(rs).join(hd['table']), hd['stats']


def main(argv=None):
    ap = options(__doc__, 'raw Gaia CSV', INPUT_FILE)
    ap.add_argument('--distance', type=float, default=DISTANCE_PC, help='distance from the literature (pc)')
    ap.add_argument('--half-width', default=HALF_WIDTH, help="'auto' or a number (pc)")
    ap.add_argument('--release', default=RELEASE, choices=('auto', 'DR3', 'DR4'), help='data release')
    ap.add_argument('--plx-correction', default='auto', choices=PLX_CORRECTIONS, help='DR4 parallax bias')
    ap.add_argument('--plx-zp', type=float, default=PARALLAX_ZERO_POINT, help='parallax zero-point (mas)')
    ap.add_argument('--cutoff', type=float, default=CUTOFF, help='lowest PMemb of a member')
    ap.add_argument('--k', type=int, default=None, help='number of Gaussians (default: best BIC)')
    for o, h in (('ruwe-max', 'RUWE'), ('e-pm-max', 'proper-motion error (mas/yr)'), ('plx-snr-min', 'parallax / error'), ('gofal-max', 'gofAL'), ('nper-min', 'visibility periods')):
        ap.add_argument('--' + o, type=float, default=None, help=f'quality cut on {h} (default: preset of the release)')
    ap.add_argument('--lit-pm', type=float, nargs=2, default=None, metavar=('PMRA', 'PMDE'), help='take the component nearest to this proper motion (needs --lit-plx)')
    ap.add_argument('--lit-plx', type=float, default=None, help='parallax from the literature (mas)')
    ap.add_argument('--check', action='store_true', help='reliability check: errors resampled + HDBSCAN')
    a = ap.parse_args(argv)
    if not a.input or a.distance is None:
        ap.error('needs an input file and --distance')
    cuts = {**CUTS, **{k: v for k, v in dict(RUWE_MAX=a.ruwe_max, E_PM_MAX=a.e_pm_max, PLX_SNR_MIN=a.plx_snr_min, GOFAL_MAX=a.gofal_max, NPER_MIN=a.nper_min).items() if v is not None}}
    name = a.name or cluster_name(a.input)
    r = run(a.input, a.distance, a.half_width if a.half_width == 'auto' else float(a.half_width), a.release, cuts, a.cutoff, a.k, a.plx_zp, a.plx_correction,
            'closest_to_literature' if a.lit_pm else None, a.lit_pm, a.lit_plx)
    m, s, c = r['members'], r['result'].summary, r['completeness']
    med = lambda col: float(np.nanmedian(m[col])) if len(m) else float('nan')
    t = show(f'Membership: {name}', [
        ('stars in the file', r['n_raw']), ('release', r['info']['release']), ('epoch', r['info']['epoch'], 'yr'), ('parallax correction', r['info']['parallax_correction']),
        ('stars after the quality cuts', r['n_clean'], '', ', '.join(f'{k}={v:g}' for k, v in r['cuts'].items() if not isinstance(v, bool))),
        ('half width', r['half_width_pc'], 'pc', 'calculated' if r['auto'] else 'typed'), ('stars in the window', s['n_in_window']), ('K', s['k'], '', 'number of Gaussians'),
        ('members', len(m), '', f'PMemb >= {a.cutoff:g}'), ('non-members', len(r['field'])), ('distance', r['distance_pc'], 'pc', 'from the median parallax'),
        ('median parallax', med('Plx'), 'mas'), ('median pmRA', med('pmRA'), 'mas/yr'), ('median pmDE', med('pmDE'), 'mas/yr'), ('plx_zp', a.plx_zp, 'mas'),
        ('G_lim', c['g_lim'], 'mag', 'faintest G with complete data'), ('mean separation score', s['mss'])])
    say(*r['info']['warnings'], r['window'].get('message'))
    write(m, a.out, f'{name}_members.csv')
    write(r['field'], a.out, f'{name}_field.csv')
    write(c['curve'], a.out, f'{name}_completeness.csv')
    write(t, a.out, f'{name}_membership_summary.csv')
    if a.check:
        tab, h = check(r['result'])
        k = tab.loc[r['result'].members.index]
        show('Reliability', [('members in < 90 % of the draws', int((k['PMemb_frac_member'] < 0.9).sum())), ('mean scatter of PMemb', float(k['PMemb_std'].mean()))]
             + [(f'HDBSCAN {q}', v) for q, v in h.items() if not isinstance(v, (dict, list))])
        write(tab, a.out, f'{name}_reliability.csv')
    write_figures(PF.membership_traces(m, r['field']), a.out, name, a.journal, a.fig_width, a.formats)


if __name__ == '__main__':
    finish(main)
