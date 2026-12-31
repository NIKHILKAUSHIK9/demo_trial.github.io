"""Motions inside a cluster: 3-D positions, directions of motion, expansion, rotation and velocity dispersion.

TERMINOLOGY
  v_out, v_az : velocity away from / around the cluster centre on the sky (km/s); v_out > 0 = expansion.
  sigma_1D    : velocity dispersion in one direction, corrected for the measurement errors (maximum likelihood).
  mixture     : second, broad group for binaries and non-members; used only when it improves BIC by more than 10.
  virial sigma : dispersion expected for a bound cluster of the given mass.
WORKFLOW
  1) positions in parsec (stars with precise parallaxes); 2) proper motions relative to the cluster; 3) correction for perspective; 4) km/s;
  5) v_out, v_az with bootstrap errors; 6) sigma_1D; 7) tables and figures.
EXAMPLE
  python kinematics.py UPK_185_stars.csv
  python kinematics.py members.csv --mass 210          (adds the dispersion expected for 210 Msun)
"""
from __future__ import annotations

import pandas as pd

from .. import extinction_isochrone as EXT
from .. import gaia_release as REL
from .. import kinematics as KIN
from .. import paper_figures as PF
from ._terminal import cluster_name, earlier, finish, options, say, show, write, write_figures

# ===================== RUN SETTINGS =====================
INPUT_FILE = ''                     # members or stars CSV: RA_ICRS, DE_ICRS, Plx, e_Plx, pmRA, e_pmRA, pmDE, e_pmDE (RV, Star_Type optional)
PARALLAX_ZERO_POINT = 0.0           # mas, subtracted from every parallax
TOTAL_MASS = None                   # Msun, for the virial dispersion; None = from binaries_total_mass.py when its summary lies beside the input
MODE_3D = KIN.KIN3D_MODE            # precision | shrink | raw
# ========================================================


def run(stars, plx_zp: float = PARALLAX_ZERO_POINT, mass: float | None = TOTAL_MASS, epoch: float | None = None, mode: str = MODE_3D) -> tuple:
    """Returns (positions and directions, velocities). Stars without a Gaia quality solution (Quality_flag 'unvetted') are left out of the velocities."""
    d = stars.copy()
    d['Plx'] = d['Plx'] - plx_zp
    good = d[d['Quality_flag'] != 'unvetted'] if 'Quality_flag' in d else d
    return KIN.compute_kinematics(d, mode=mode), KIN.compute_velocities(good, mass_msun=mass, epoch=epoch)


def main(argv=None):
    ap = options(__doc__, 'members or stars CSV', INPUT_FILE)
    ap.add_argument('--plx-zp', type=float, default=None, help='parallax zero-point (mas; default: the one of the earlier steps, else 0)')
    ap.add_argument('--mass', type=float, default=TOTAL_MASS, help='total mass (Msun) for the virial dispersion')
    ap.add_argument('--mode-3d', default=MODE_3D, choices=('precision', 'shrink', 'raw'), help='treatment of the parallax errors in the 3-D positions')
    a = ap.parse_args(argv)
    if not a.input:
        ap.error('no input file')
    name = a.name or cluster_name(a.input)
    d, e = pd.read_csv(a.input), earlier(a.input, name, 'membership', 'isochrone', 'binaries')
    zp = a.plx_zp if a.plx_zp is not None else e.get('plx_zp', PARALLAX_ZERO_POINT)
    epoch = REL.EPOCH['DR4' if EXT.resolve_photsys(None, None, d.columns)[0] == 'gaiaDR4' or e.get('epoch') == REL.EPOCH['DR4'] else 'DR3']
    k, v = run(d, zp, a.mass or e.get('M_T'), epoch, a.mode_3d)
    m3 = k['meta3d']
    rows = [('stars', v['n']), ('distance', 1000.0 / v['plx_cluster_mas'], 'pc'), ('v_out', v['v_out_kms'], 'km/s', f"+- {v['v_out_err']:.3f} (> 0: expansion)"), ('v_az', v['v_az_kms'], 'km/s', f"+- {v['v_az_err']:.3f} (rotation)"),
            ('sigma_1D', v['sigma_1d_kms'], 'km/s', f"+- {v['sigma_1d_err']:.3f}"), ('sigma_1D_err', v['sigma_1d_err'], 'km/s'), ('typical error of one star', v['median_meas_err_kms'], 'km/s'), ('outlier group used', v['mixture_used'], '', f"delta BIC = {v['delta_bic']:.1f}"),
            ('stars with a radial velocity', v['n_rv']), ('cluster radial velocity', v['rv_cluster_kms'], 'km/s'), ('stars in the 3-D map', m3['n_used'], '', f"{m3['n_dropped']} left out ({m3['mode']})")]
    if 'sigma_vir_kms' in v:
        rows += [('virial sigma', v['sigma_vir_kms'], 'km/s', f"for {v['mass_msun']:.0f} Msun"), ('half-number radius', v['r_hn_pc'], 'pc')]
    t = show(f'Kinematics: {name}', rows)
    say(*v['notes'], m3.get('note'))
    KIN.save_kinematics(k, name, a.out)
    print(f'  saved {name}_kinematics_3d.csv, {name}_kinematics_pm_vectors.csv')
    write(t, a.out, f'{name}_kinematics_summary.csv')
    write_figures(PF.motion_traces(k), a.out, name, a.journal, a.fig_width, a.formats)


if __name__ == '__main__':
    finish(main)
