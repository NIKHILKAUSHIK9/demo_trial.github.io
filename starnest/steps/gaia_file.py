"""Read a Gaia file, find out its data release, correct the DR4 parallaxes and check that the field is complete.

TERMINOLOGY
  VizieR / Archive names : Plx, pmRA, Gmag ... / parallax, pmra, phot_g_mean_mag ...; the output always has the VizieR names.
  parallax bias          : DR4 gives a correction for every star (tentative_parallax_bias); Plx = Plx_raw - bias. DR3 is not corrected.
  completeness check     : row limit reached or an empty side of the field = the download was cut.
WORKFLOW
  1) read the first table of the CSV; 2) names -> release (DR3 or DR4); 3) parallax correction; 4) magnitude errors from the flux errors (DR4);
  5) checks; 6) <name>_gaia.csv.
EXAMPLE
  python gaia_file.py UPK_185_DR4_raw.csv
NOTE: membership.py reads the raw file itself and does all of this; give it the raw file, not <name>_gaia.csv.
"""
from __future__ import annotations

from .. import gaia_release as REL
from .. import gmm as GMM
from ._terminal import cluster_name, finish, options, say, show, write

# ===================== RUN SETTINGS =====================
INPUT_FILE = ''                     # Gaia CSV (VizieR or Gaia Archive); '' = give it on the command line
RELEASE = 'auto'                    # auto | DR3 | DR4
PARALLAX_CORRECTION = 'auto'        # auto (DR4: star by star) | bias_column | none
PHOTOMETRY_SHIFT = 'none'           # none | dr3_equivalent (DR4 magnitudes moved to the DR3 scale, G < 18)
# ========================================================


def run(path: str, release: str = RELEASE, plx_correction: str = PARALLAX_CORRECTION, phot_offset: str = PHOTOMETRY_SHIFT) -> tuple:
    """Returns (table with VizieR names, info)."""
    return REL.load_gaia_csv(path, release, plx_correction, phot_offset)


def main(argv=None):
    ap = options(__doc__, 'Gaia CSV', INPUT_FILE, has_figures=False)
    ap.add_argument('--release', default=RELEASE, choices=('auto', 'DR3', 'DR4'), help='data release')
    ap.add_argument('--plx-correction', default=PARALLAX_CORRECTION, choices=REL.PLX_CORRECTIONS, help='DR4 parallax bias')
    ap.add_argument('--phot-offset', default=PHOTOMETRY_SHIFT, choices=REL.PHOT_OFFSET_MODES, help='DR4 magnitudes on the DR3 scale')
    a = ap.parse_args(argv)
    if not a.input:
        ap.error('no input file')
    df, info = run(a.input, a.release, a.plx_correction, a.phot_offset)
    name = a.name or cluster_name(a.input)
    miss = GMM.validate_columns(df)
    show(f'Gaia file: {name}', [
        ('stars', len(df)), ('release', info['release']), ('column names', info['schema']), ('epoch', info['epoch'], 'yr'), ('parallax correction', info['parallax_correction']),
        ('median parallax bias', info.get('parallax_bias_median'), 'mas'), ('field complete', not info['completeness']['suspect'], '', info['completeness'].get('reason') or ''),
        ('missing columns', ', '.join(miss) or 'none')])
    say(*info['warnings'])
    write(df, a.out, f'{name}_gaia.csv')


if __name__ == '__main__':
    finish(main)
