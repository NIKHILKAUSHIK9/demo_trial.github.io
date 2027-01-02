"""Colour-magnitude diagram with a PARSEC isochrone: extinction, isochrone download, star types and a mass for every star.

TERMINOLOGY
  isochrone      : line of stars of one age and metallicity. PARSEC isochrones come from the CMD web service (https://stev.oapd.inaf.it/cgi-bin/cmd) or from a file.
  logAge, [M/H]  : log10(age / yr) and metallicity of the isochrone.
  reddened       : the isochrone gets the dust and is compared with the observed stars; intrinsic: the stars lose the dust. Dust is applied once, never twice.
  MC_Mass        : mass of the star on the isochrone at its M_G (Msun); Mass_quality 'approx' = the isochrone does not reach the star, not usable for a mass function.
WORKFLOW
  1) extinction (see extinction.py); 2) dust-free isochrone, downloaded or from a file; 3) type and mass of every star; 4) isochrone with dust for the plot;
  5) mean distance of the stars from the line; 6) tables and figure.
EXAMPLE
  python isochrone_cmd.py UPK_185_members.csv --age 8.45 --mh 0.01 --ebv 0.14
  python isochrone_cmd.py UPK_185_members.csv --age 8.45 --ebv 0.14 --isochrone my_cmd_download.dat        (no internet)
"""
from __future__ import annotations

import os

import pandas as pd

from .. import ext_law as LAW
from .. import extinction_isochrone as EXT
from .. import paper_figures as PF
from ..stars import derive_columns
from . import extinction as EX
from ._terminal import cluster_name, finish, options, say, show, write, write_figures

# ===================== RUN SETTINGS =====================
LOG_AGE = None                      # log10(age / yr); required
METALLICITY = 0.0                   # [M/H]
ISOCHRONE_FILE = ''                 # '' = download from CMD 3.9; else a CMD table (.dat, A_V = 0) or a CSV with Gmag, G_BPmag, G_RPmag, Mass, label
HANDLING = 'reddened'               # reddened | intrinsic
# ========================================================


def run(members, log_age: float, mh: float = METALLICITY, ebv=EX.E_BV, isochrone: str = ISOCHRONE_FILE, handling: str = HANDLING, **extinction_options) -> dict:
    """members: DataFrame. Returns dict(stars, isochrone (as plotted), isochrone0 (without dust), meta, fit, raw)."""
    if not EXT.LOGAGE_FLOOR <= log_age <= EXT.LOGAGE_CEIL:
        raise ValueError(f'logAge must lie between {EXT.LOGAGE_FLOOR} and {EXT.LOGAGE_CEIL} (got {log_age}).')
    d, m = EX.run(members, ebv, **extinction_options)
    av, raw, notes = round(m['A_V_mean'], 3) if handling == 'reddened' else 0.0, None, []
    if isochrone:
        iso0 = EXT.read_isochrone(isochrone, log_age)
        iso = LAW.redden(iso0, av, m['photsys'], m['ext_law'])
        source = os.path.basename(isochrone)
    else:
        r0 = EXT.get_parsec(round(log_age, 4), round(mh, 4), 0.0, photsys=m['photsys'])
        r = EXT.get_parsec(round(log_age, 4), round(mh, 4), av, photsys=m['photsys']) if av > 0.0005 else r0
        iso0, iso, raw, source = r0['iso'], r['iso'], r0['raw'], f'CMD {EXT.CMD_VERSION}'
        if av > 0.0005:
            c = EXT.check_reddening_shift(iso0, iso, av)
            notes += [c['message']] if c['ok'] is False else []
    stars = derive_columns(d, iso=iso0)
    stars['E_BV_used'] = m['E_BV_mean']
    cx, my = ('bp_rp_obs', 'M_G_obs') if handling == 'reddened' else ('bp_rp_corr', 'M_G_corr')
    line = EXT.iso_for_plot(iso)
    ok = stars['bprp_corr_ok'].to_numpy(bool) & stars['phot_ok'].to_numpy(bool) & (stars['Star_Type'] != 'White Dwarf').to_numpy(bool)
    fit = EXT.fit_quality(stars.loc[ok, cx], stars.loc[ok, my], (line['G_BPmag'] - line['G_RPmag']).to_numpy(float), line['Gmag'].to_numpy(float))
    m.update(logAge=log_age, MH=mh, handling=handling, isochrone_source=source)
    return dict(stars=stars, isochrone=iso, isochrone0=iso0, line=line, meta=m, fit=fit, raw=raw, notes=notes)


def main(argv=None):
    ap = options(__doc__, 'members CSV', EX.INPUT_FILE)
    ap.add_argument('--age', type=float, default=LOG_AGE, help='log10(age / yr)')
    ap.add_argument('--mh', type=float, default=METALLICITY, help='[M/H]')
    ap.add_argument('--isochrone', default=ISOCHRONE_FILE, help='isochrone file (A_V = 0); empty = download')
    ap.add_argument('--handling', default=HANDLING, choices=('reddened', 'intrinsic'), help='dust on the isochrone or off the stars')
    EX.add_options(ap)
    a = ap.parse_args(argv)
    if not a.input or a.age is None:
        ap.error('needs an input file and --age')
    name = a.name or cluster_name(a.input)
    r = run(pd.read_csv(a.input), a.age, a.mh, a.ebv, a.isochrone, a.handling, plx_zp=EX.zero_point(a.plx_zp, a.input, name), scale_dust=a.scale_dust, photsys=a.photsys, law=a.ext_law)
    s, m, f = r['stars'], r['meta'], r['fit']
    t = show(f'Isochrone: {name}', EX.summary_rows(m) + [('logAge', a.age), ('MH', a.mh), ('handling', a.handling), ('isochrone', m['isochrone_source'])]
             + [(k, int(v)) for k, v in s['Star_Type'].value_counts().items()]
             + [('stars with a mass from the isochrone', int((s['Mass_quality'] == 'ok').sum())), ('lowest mass', float(s['MC_Mass'].min()), 'Msun'), ('highest mass', float(s['MC_Mass'].max()), 'Msun'),
                ('median distance to the line', f['median'], 'mag'), (f"stars within {f['near']} mag of the line", 100 * f['frac_near'], '%')])
    say(m.get('irsa_fallback'), m['photsys_warning'], *r['notes'], EXT.dust_warning(s, m['mode'], m['dust_corrected']))
    write(s, a.out, f'{name}_stars.csv')
    write(r['isochrone0'], a.out, f'{name}_isochrone_intrinsic.csv')
    write(r['isochrone'], a.out, f'{name}_isochrone_plotted.csv')
    write(t, a.out, f'{name}_isochrone_summary.csv')
    if r['raw']:
        with open(os.path.join(a.out, f'{name}_PARSEC_{m["photsys"]}.dat'), 'wb') as fh:
            fh.write(r['raw'])
    write_figures({'plot-cmd-iso': PF.cmd_traces(s, r['line'], f'PARSEC (logAge = {a.age}, [M/H] = {a.mh})', a.handling == 'reddened')}, a.out, name, a.journal, a.fig_width, a.formats)


if __name__ == '__main__':
    finish(main)
