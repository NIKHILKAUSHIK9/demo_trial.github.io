"""Interstellar extinction of the member stars: E(B-V) from the IRSA dust map or typed, then absolute magnitudes and dust-free colours.

TERMINOLOGY
  E(B-V), A_V      : reddening and visual extinction; A_V = 2.742 E(B-V) for the SFD map (Schlafly & Finkbeiner 2011).
  A_G, A_BP, A_RP  : extinction in the Gaia bands; it depends on the colour of the star ('cmd' law, same as the PARSEC isochrones).
  DM               : distance modulus 5 log10(d) - 5, with d from the median parallax of the members.
  M_G_corr, bp_rp_corr : absolute G and BP-RP without dust;  M_G_obs, bp_rp_obs : only the distance removed.
WORKFLOW
  1) distance from the parallaxes; 2) E(B-V); 3) A_G, A_BP, A_RP for every star; 4) <name>_extinction.csv + summary.
EXAMPLE
  python extinction.py UPK_185_members.csv --ebv 0.14        (typed, no internet)
  python extinction.py UPK_185_members.csv --ebv irsa        (average of the IRSA values of all stars)
"""
from __future__ import annotations

from .. import extinction_isochrone as EXT
from ._terminal import cluster_name, earlier, finish, options, say, show, write

# ===================== RUN SETTINGS =====================
INPUT_FILE = ''                     # members CSV with RA_ICRS, DE_ICRS, Plx, Gmag, BPmag, RPmag
E_BV = 'irsa'                       # a number | 'irsa' (one value per star, averaged) | 'center' (value at the cluster centre) | 'per_star'
PARALLAX_ZERO_POINT = 0.0           # mas
SCALE_DUST = False                  # True: map value x share of the dust in front of the cluster
# ========================================================


def run(members, ebv=E_BV, plx_zp: float = PARALLAX_ZERO_POINT, scale_dust: bool = SCALE_DUST, photsys: str | None = None, law: str | None = None) -> tuple:
    """members: DataFrame. Returns (table with the corrected columns, meta)."""
    ps, why, warn = EXT.resolve_photsys(photsys, None, members.columns)
    mode = {'irsa': 'irsa_table'}.get(str(ebv), str(ebv))
    typed = None if mode in ('irsa_table', 'center', 'per_star') else float(ebv)
    d, meta = EXT.apply_extinction(members, mode=mode if typed is None else 'fixed', ebv_fixed=typed, plx_zp=plx_zp, photsys=ps, law=law, distance_corr=scale_dust)
    meta.update(photsys=ps, photsys_reason=why, photsys_warning=warn, plx_zp=plx_zp, A_V_map=EXT.AV_PER_EBV * meta['E_BV_map'])
    return d, meta


def summary_rows(m: dict) -> list:
    return [('stars', m['n_out'], '', f"{m['n_in'] - m['n_out']} without photometry left out"), ('distance', m['d_pc'], 'pc'), ('DM', m['DM'], 'mag'), ('plx_zp', m['plx_zp'], 'mas'), ('E(B-V)', m['E_BV_mean'], 'mag', m['mode']),
            ('A_V', m['A_V_mean'], 'mag'), ('A_G', m['A_G'], 'mag', 'median'), ('A_BP', m['A_BP'], 'mag', 'median'), ('A_RP', m['A_RP'], 'mag', 'median'), ('A_V_map', m['A_V_map'], 'mag', 'total dust in this direction' if m['mode'] != 'fixed' else ''),
            ('ebv_mode', m['mode']), ('dust_corrected', bool(m['dust_corrected'])), ('photsys', m['photsys'], '', m['photsys_reason']), ('ext_law', m['ext_law'])]


def add_options(ap):
    ap.add_argument('--ebv', default=E_BV, help="number, 'irsa', 'center' or 'per_star'")
    ap.add_argument('--plx-zp', type=float, default=None, help='parallax zero-point (mas; default: the one of membership.py, else PARALLAX_ZERO_POINT)')
    ap.add_argument('--scale-dust', action='store_true', default=SCALE_DUST, help='scale the map value to the distance of the cluster')
    ap.add_argument('--photsys', default='auto', choices=('auto', 'gaiaEDR3', 'gaiaDR4'), help='Gaia passbands (auto: from the columns of the file)')
    ap.add_argument('--ext-law', default=None, choices=('cmd', 'fixed'), help='extinction law (default: cmd, colour-dependent)')


def zero_point(given, path: str, name: str) -> float:
    """One cluster, one zero-point: the typed value, else the value of the membership step (its summary beside the input file), else PARALLAX_ZERO_POINT."""
    return float(given if given is not None else earlier(path, name, 'membership').get('plx_zp', PARALLAX_ZERO_POINT))


def main(argv=None):
    import pandas as pd
    ap = options(__doc__, 'members CSV', INPUT_FILE, has_figures=False)
    add_options(ap)
    a = ap.parse_args(argv)
    if not a.input:
        ap.error('no input file')
    name = a.name or cluster_name(a.input)
    d, m = run(pd.read_csv(a.input), a.ebv, zero_point(a.plx_zp, a.input, name), a.scale_dust, a.photsys, a.ext_law)
    t = show(f'Extinction: {name}', summary_rows(m))
    say(m.get('irsa_fallback'), m['photsys_warning'], EXT.dust_warning(d, m['mode'], m['dust_corrected']))
    write(d, a.out, f'{name}_extinction.csv')
    write(t, a.out, f'{name}_extinction_summary.csv')


if __name__ == '__main__':
    finish(main)
