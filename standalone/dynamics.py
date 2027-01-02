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

ONE FILE, NOTHING ELSE OF STARNEST NEEDED: copy it, install the packages, run it.
  pip install matplotlib numpy pandas pillow scipy        # optional: astropy (E(B-V) from IRSA, orbit), galpy (orbit)
  python dynamics.py --help            all options;  in Python or a notebook:  from dynamics import run
Settings: RUN SETTINGS (your data) and METHOD SETTINGS (thresholds) below. Made from the package StarNest by tools/build_standalone.py (source: starnest/steps/dynamics.py).
"""
from __future__ import annotations

import argparse
import io
import math
import os
import re
import sys
import threading

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import AutoMinorLocator, LogLocator, MaxNLocator, NullFormatter, ScalarFormatter
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform
import matplotlib
import numpy as np
import pandas as pd

# ===================== GLOBAL CONFIGURATION: RUN SETTINGS (change these) =====================
INPUT_FILE = ''                     # <name>_stars.csv: RA_ICRS, DE_ICRS, Plx, MC_Mass (pmRA, pmDE and their errors for sigma_1D; RV for the orbit)
TOTAL_MASS = None                   # Msun; None = from binaries_total_mass.py, else the sum of the observed stars (a lower limit)
SIGMA_1D = None                     # km/s; None = from kinematics.py, else measured here
PARALLAX_ZERO_POINT = 0.0           # mas
OUT_FOLDER = 'starnest_output'
FIGURE_FORMATS = ('pdf',)               # pdf, eps, tiff, png

# ===================== GLOBAL CONFIGURATION: METHOD SETTINGS (same values as the web app) =====================
# --- kinematics ---
KIN3D_MODE = 'precision'        # 'precision' | 'shrink' | 'raw'
KIN3D_MAX_FRAC = 0.05           # precision mode: keep e_Plx/Plx <= this
KIN3D_DEPTH_PC = 5.0            # shrink mode: assumed cluster depth (pc) that sets the prior width tau
KIN3D_FRAME = 'galactic'        # 'galactic' | 'icrs'
KIN3D_CENTRE = True             # subtract the median position
MIN_STARS_3D = 3                # minimum stars that must pass the distance filter
# --- velocities and dispersion (compute_velocities) ---
PM_TO_KMS = 4.74047             # km/s per (mas/yr * kpc) i.e. v = 4.74047 * mu[mas/yr] / plx[mas]
G_PC_KMS2_MSUN_kinematics = 4.30091e-3     # gravitational constant in pc (km/s)^2 / Msun
VEL_PLX_MODE = 'star'           # 'star': v_i = k mu_i / plx_i (adds each star's parallax noise, as specified) | 'cluster': every star at the cluster parallax
EPSI_MAX = 1.0                  # keep astrometric_excess_noise (column 'epsi') < this (mas); skipped when the column is absent
EPSI_COLUMNS = ('epsi', 'astrometric_excess_noise')
RV_COLUMNS = ('RV', 'radial_velocity', 'RVDR3')       # Gaia RV (km/s) used for the perspective-expansion correction
MIN_RV_STARS = 3                # need at least this many RVs to trust the cluster radial velocity
PERSPECTIVE_CORRECTION = True
PERSPECTIVE_N_ITER = 4          # passes of the perspective correction (the velocity at the centre is a median of the corrected stars)
N_BOOT_KIN = 500                # bootstrap resamples for median v_out / v_az and for sigma_1D
KIN_BOOT_SEED = 42
PM_FLOOR_MAS_YR = 0.0           # default floor for a file whose epoch has no entry below (DR3: 0 = off; the DR3 value ~0.023 was never sourced, so it is not applied)
PM_FLOOR_BY_EPOCH = {2017.5: 0.0041}   # Gaia DR4 (epoch J2017.5): RMS of the DR4 quasar proper-motion systematics at >1 deg smoothing = 4.1 uas/yr (Hernandez+2026,
                                       # arXiv 2612.03167, Sect. 7.5 / Table 12; 3.2 at >10 deg, 3.5 at >5 deg). Cluster scales (< 1 deg) are NOT tabulated there
                                       # (angular covariance: its Appendix E, not read), so this is the sourced scale nearest to a cluster, not a cluster-scale value.
PM_ERR_INFLATION = 1.0          # multiplies the catalogue e_pmRA / e_pmDE; 1 = as published. DR4 validation text: uncertainties can be underestimated by up to ~4x (calibrate with RUWE)
MIN_STARS_DISP = 8              # fewer stars than this -> no dispersion fit
DELTA_BIC_MIN = 10.0            # outlier mixture accepted only if BIC(single) - BIC(mixture) exceeds this
ETA_VIRIAL = 10.0               # sigma_vir^2 = G M / (eta r_hm) with the PROJECTED half-mass radius; eta ~ 10 for a Plummer-like cluster (Spitzer 1987; Fleck et al. 2006).
                                # With the 3-D radius (about 4/3 of the projected one) the same formula needs eta ~ 7.5
# --- dynamics ---
N_MASSIVE = (5, 10, 20, 40)     # sizes of the "most massive" subsets in the MSR sweep
N_RANDOM = 100                  # random subsets per N (Allison et al. 2009)
MSR_SEED = 42
OORT_A, OORT_B = 15.3, -11.9    # km/s/kpc (Bovy 2017, MNRAS 468, L63)
G_PC_KMS2_MSUN_dynamics = 4.30091e-3     # pc (km/s)^2 / Msun
PC_PER_KMS_IN_MYR = 0.9778      # 1 pc / (km/s) = 0.9778 Myr
D_FACTOR = 2.0                  # cluster diameter D = D_FACTOR x r_hm for the crossing time
SIGMA_3D_FACTOR = 3 ** 0.5     # relaxation time uses the 3-D rms speed = sqrt(3) x sigma_1D; set 1.0 for the pre-fix value
TAIL_MIN_LOS_ANGLE_DEG = 30.0  # orbit tangent closer than this to the line of sight: parallax scatter mimics a tail, do not call one
ORBIT_T_MYR = 50.0              # orbit integrated this far back and forward (tail check)
ORBIT_N_STEPS = 501
R0_KPC, V0_KMS = 8.0, 220.0     # galpy MWPotential2014 natural units
TAIL_ELONGATION_MIN = 1.5       # principal-axis ratio needed to call a member distribution elongated
TAIL_ANGLE_MAX_DEG = 30.0       # ... and aligned with the orbit within this angle
# --- stars ---
EVOLVED_TYPES = {'White Dwarf', 'Red Giant / Supergiant'}      # masses from L(M)/MS-interp invalid for these
# --- paper_figures ---
JOURNALS = {'mnras': dict(label='MNRAS', single=84.0, double=178.0), 'apj': dict(label='ApJ / AAS', single=85.0, double=180.0)}   # figure widths (mm)
PAPER_JOURNAL, PAPER_WIDTH = 'mnras', 'single'
PAPER_FORMATS = ('pdf', 'eps', 'tiff', 'png')
PAPER_DPI = dict(pdf=600, eps=600, tiff=800, png=600)       # pdf / eps: only for the pixels of very large star fields
LABEL_PT, LEGEND_PT = 8.0, 7.0                              # axis labels and tick labels, legend
AXIS_LW, LINE_LW, ERROR_LW = 0.6, 1.0, 0.7                  # pt; AAS asks for at least 0.5
PAPER_STYLE = {'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': LABEL_PT, 'axes.linewidth': AXIS_LW, 'axes.labelsize': LABEL_PT,
               'xtick.labelsize': LABEL_PT, 'ytick.labelsize': LABEL_PT, 'legend.fontsize': LEGEND_PT, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'hatch.linewidth': 0.5}   # 42 = fonts embedded
ASPECT = {'plot-cmd-iso': (1.15, 0.62), 'plot-gmm-cmd-mem': (1.15, 0.62), 'plot-gmm-cmd-nonmem': (1.15, 0.62), 'plot-ra-dec': (0.95, 0.75), 'plot-vpd': (0.95, 0.75),
          'plot-2d-quiver': (0.95, 0.75), 'plot-3d': (0.95, 0.72), 'plot-imf': (1.0, 0.55), 'dyn-orbit-plot': (0.95, 0.75), '': (0.8, 0.5)}    # height / width for (single, double)
RASTER_ABOVE = 20000                                        # more points than this become pixels inside the PDF / EPS (a file of 100 MB helps nobody)
LEGEND_FREE = 0.002                                         # a corner counts as empty when no line and no point lies in it (large star fields: less than this share of the points)
BLUE, VERMILION, PURPLE, ORANGE, GREY, BLACK = '#0072B2', '#D55E00', '#7B3294', '#E69F00', '#9A9A9A', '#000000'    # distinct for colour-blind readers and in grey
# first pattern found in the name of a series -> look. m = symbol, s = size (pt), open = hollow symbol, ls = line style, lw = line width (pt), z = drawing order
SERIES = [
    (r'non-member', dict(c=GREY, m='.', s=1.6, z=1)),
    (r'pre-main', dict(c=VERMILION, m='^', s=3.0, z=4)),
    (r'main sequence', dict(c=BLUE, m='o', s=2.6, z=3)),
    (r'red giant', dict(c=PURPLE, m='s', s=3.2, z=5)),
    (r'white dwarf', dict(c=BLACK, m='D', s=3.0, open=True, z=5)),
    (r'^members?\b', dict(c=BLUE, m='o', s=2.6, z=3)),
    (r'out of range', dict(c='#707070', m='x', s=2.6, z=2)),
    (r'cent(er|re)', dict(c=BLACK, m='*', s=8.0, z=8)),
    (r'^sun$', dict(c=ORANGE, m='o', s=4.5, z=6, edge=BLACK)),
    (r'^incomplete', dict(c='#707070', m='o', s=3.8, open=True, z=5)),
    (r'^complete \(|^complete$', dict(c=BLACK, m='o', s=3.8, z=6)),
    (r'salpeter', dict(c=BLUE, ls='--', z=3)),
    (r'kroupa', dict(c=VERMILION, ls='-.', z=3)),
    (r'chabrier', dict(c=PURPLE, ls=(0, (6, 1.5, 1, 1.5, 1, 1.5)), z=3)),
    (r'empirical fit', dict(c=BLACK, ls='-', lw=1.6, z=4)),
    (r'limit|threshold', dict(c='#606060', ls=':', z=2)),
    (r'retained|completeness', dict(c=BLUE, m='o', s=2.6, ls='-', z=3)),
    (r'parsec|isochrone', dict(c=BLACK, ls='-', z=7)),
    (r'not found by', dict(c='#707070', m='x', s=2.6, z=2)),
    (r'found by', dict(c=BLUE, m='o', s=2.6, z=3)),
    (r'orbit', dict(c=BLACK, ls='-', z=3)),
    (r'lambda', dict(c=BLACK, m='o', s=3.2, ls='-', z=4)),
]
OTHER = [dict(c=BLUE, m='o', s=2.6, ls='-', z=3), dict(c=VERMILION, m='^', s=3.0, ls='--', z=3), dict(c=PURPLE, m='s', s=2.8, ls='-.', z=3), dict(c=BLACK, m='D', s=2.6, ls=':', z=3)]
AXIS_TEXT = {                                               # label on the page -> label in the paper (units with powers, as both journals ask)
    'BP - RP (mag)': r'$G_{\rm BP}-G_{\rm RP}$ (mag)', '(G_BP - G_RP) observed (mag)': r'$G_{\rm BP}-G_{\rm RP}$ (mag)', '(G_BP - G_RP)₀ (mag)': r'$(G_{\rm BP}-G_{\rm RP})_0$ (mag)',
    'G (mag)': r'$G$ (mag)', 'G magnitude': r'$G$ (mag)', 'M_G (mag)': r'$M_G$ (mag)', 'M_G = G - DM (mag, not de-reddened)': r'$G-{\rm DM}$ (mag)',
    'pmRA (mas/yr)': r'$\mu_{\alpha}\cos\delta$ (mas yr$^{-1}$)', 'pmDE (mas/yr)': r'$\mu_{\delta}$ (mas yr$^{-1}$)', 'Probability density': r'Probability density (mas$^{-1}$)',
    'RA (deg)': r'$\alpha$ (deg)', 'DEC (deg)': r'$\delta$ (deg)', 'Dec (deg)': r'$\delta$ (deg)', 'Completeness Fraction': 'Completeness', 'Parallax (mas)': r'$\varpi$ (mas)',
    'log₁₀(M / M☉)': r'$\log_{10}(M/{\rm M}_{\odot})$', 'log₁₀(dN / dlog M)': r'$\log_{10}({\rm d}N/{\rm d}\log M)$'}
SHORT = ((r'^Complete \(N=(\d+).*', r'Complete ($N=\1$)'), (r'^incomplete \(not fitted\)$', 'Incomplete, not fitted'), (r'^(Completeness (?:limit|threshold)) \(.*', r'\1'),
         (r'^Measured retained fraction.*', 'Retained fraction'), (r'^PARSEC(?: Gaia \w+)? \(logAge = ([\d.]+), (\[M/H\] = [-\d.]+).*', r'PARSEC (log age = \1, \2)'))   # long legend texts of the page; the numbers belong in the caption
HDBSCAN_NAMES = {True: 'found by HDBSCAN', False: 'not found by HDBSCAN'}
# ====================================================================================================


# ====================================================================================================
# from starnest/kinematics.py
# ====================================================================================================


# Rotation matrix ICRS -> Galactic (Hipparcos/Gaia definition; ESA 1997, Hipparcos Catalogue Vol. 1, Eq. 1.5.11)
ICRS_TO_GAL = np.array([[-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
                        [0.4941094278755837, -0.4448296299600112, 0.7469822444972189],
                        [-0.8676661490190047, -0.1980763734312015, 0.4559837761750669]])


def require_columns(df: pd.DataFrame, cols) -> None:
    """ValueError that names every missing column (the web app shows the text)."""
    miss = [c for c in cols if c not in df]
    if miss:
        raise ValueError(f'Missing columns for this step: {miss}')


def kin3d(ra, dec, plx, eplx, mode=KIN3D_MODE, max_frac=KIN3D_MAX_FRAC, depth_pc=KIN3D_DEPTH_PC, frame=KIN3D_FRAME, centre=KIN3D_CENTRE):
    """3-D cluster map. sigma_d = d*e_Plx/Plx is purely radial (sky position is exact to ~mas) -> a round cluster becomes a needle
    along the line of sight. precision: keep e_Plx/Plx <= max_frac | shrink: empirical-Bayes parallax toward the cluster value
    (tau = plx_c^2*depth/1000) | raw: 1000/Plx for all. Mirrors kin3dCompute() in index.html."""
    n = len(ra)
    has_err = bool(np.isfinite(eplx).any() and (eplx > 0).any())
    ok_err = np.isfinite(eplx) & (eplx > 0)
    keep, plx_use, note = np.ones(n, bool), plx.copy(), ''
    if mode == 'precision':
        if not has_err:
            note = 'No e_Plx column in this file: precision cut skipped (raw 1/Plx).'
        else:
            keep = ok_err & (eplx / plx <= max_frac)
    elif mode == 'shrink':
        if not has_err:
            note = 'No e_Plx column in this file: shrinkage skipped (raw 1/Plx).'
        else:
            w = np.where(ok_err, 1.0 / np.where(ok_err, eplx, 1.0) ** 2, 0.0)
            pc = np.sum(w * plx) / w.sum()
            wt = 1.0 / (pc ** 2 * depth_pc / 1000.0) ** 2
            plx_use = np.where(ok_err, (plx * w + pc * wt) / (w + wt), plx)
    if keep.sum() < MIN_STARS_3D:
        raise ValueError(f'3D map: only {int(keep.sum())} stars pass the distance filter (mode {mode}). Loosen it or use another mode.')
    d = 1000.0 / plx_use[keep]
    a, b = np.radians(ra[keep]), np.radians(dec[keep])
    P = np.c_[d * np.cos(b) * np.cos(a), d * np.cos(b) * np.sin(a), d * np.sin(b)]
    if frame == 'galactic':
        P = P @ ICRS_TO_GAL.T
    med = np.median(P, axis=0)
    diag = None
    if len(P) >= 4:
        w_, v_ = np.linalg.eigh(np.cov((P - med).T, bias=True))
        los = med / np.linalg.norm(med)
        rest = max((w_[0] + w_[1]) / 2, 1e-12)
        diag = dict(major_sd_pc=math.sqrt(w_[2]), minor_sd_pc=math.sqrt(rest), elongation=math.sqrt(w_[2] / rest),
                    angle_to_los_deg=math.degrees(math.acos(min(1.0, abs(float(v_[:, 2] @ los))))))
        # Observed radial spread vs the spread parallax errors alone would produce (sigma_d = d*e_Plx/Plx, per star, RMS)
        C = np.cov(P.T, bias=True)
        rad = math.sqrt(max(float(los @ C @ los), 0.0))
        diag['radial_sd_pc'] = rad
        diag['transverse_sd_pc'] = math.sqrt(max((float(np.trace(C)) - rad ** 2) / 2, 0.0))
        if mode != 'shrink' and has_err:
            e_ok = ok_err[keep]
            if e_ok.any():
                sd_d = d[e_ok] * eplx[keep][e_ok] / plx_use[keep][e_ok]
                diag['expected_err_sd_pc'] = float(np.sqrt(np.mean(sd_d ** 2)))
                diag['implied_depth_pc'] = math.sqrt(max(rad ** 2 - diag['expected_err_sd_pc'] ** 2, 0.0))
    if centre:
        P = P - med
    return dict(keep=keep, P=P, d=d, frac=(eplx[keep] / plx[keep]),
                meta=dict(mode=mode, frame=frame, centred=bool(centre), max_frac=max_frac, depth_pc=depth_pc, n_used=int(keep.sum()),
                          n_dropped=int(n - keep.sum()), median_d_pc=float(np.median(d)), note=note, diag=diag))


def sky_axes(ra, dec):
    """Unit vectors (east, north, away from the Sun) in ICRS axes at every position (deg); three arrays (n, 3)."""
    a, d = np.radians(np.atleast_1d(np.asarray(ra, float))), np.radians(np.atleast_1d(np.asarray(dec, float)))
    sa, ca, sd, cd = np.sin(a), np.cos(a), np.sin(d), np.cos(d)
    return np.stack([-sa, ca, np.zeros_like(a)], -1), np.stack([-sd * ca, -sd * sa, cd], -1), np.stack([cd * ca, cd * sa, sd], -1)


def tangent_offsets(ra, dec):
    """Offsets (radians) of each star from the cluster centre (median RA, Dec) on the plane of the sky: theta_x east, theta_y north.
    Exact projection of the star direction on that plane. The shortcut d(RA) cos(dec0) is 2 % wrong 9 deg from the centre of Melotte 111 and 11 % wrong 2 deg from a
    centre at declination 85; half a degree from a centre at middle declinations both agree to 0.2 %."""
    ra0, dec0 = np.median(ra), np.median(dec)
    da, d, d0 = np.radians(ra - ra0), np.radians(dec), np.radians(dec0)
    return np.cos(d) * np.sin(da), np.sin(d - d0) + 2.0 * np.cos(d) * np.sin(d0) * np.sin(da / 2.0) ** 2      # = sin d cos d0 - cos d sin d0 cos(da), without loss of digits


def perspective_correction(ra, dec, pmra, pmde, plx, rv_cluster):
    """Remove the apparent expansion / contraction that a cluster's radial motion imprints on its proper motions.
    TERMINOLOGY: rv_cluster = mean radial velocity (km/s, + = receding); theta = angular offset from the centre (rad); plx = parallax (mas).
    A star at offset theta from the centre direction moving with the common space velocity V has mu = (V_t - v_r*theta)/d, so the
    cluster looks like it is shrinking (v_r > 0) or expanding (v_r < 0) even if nothing moves internally. Delta_mu = -(v_r*plx/k)*theta.
    The second effect is geometric: the local (east, north) axes rotate with position and the cluster's tangential velocity (va, vd) leaks
    between components, scaled by tan(dec0). It needs no RV, so it is applied even when rv_cluster is not finite (radial term then 0).
    Both are computed without the small-angle approximation (first-order formulas: van Leeuwen 2009, A&A 497, 209), which left up to 0.4 km/s at the edge of Melotte 111.
    WORKFLOW: 1) (va, vd) = median k mu / plx, rv -> one space velocity V at the centre; 2) project V on the east / north axes of every star;
    3) Delta_mu = (plx/k) (projected - (va, vd)); 4) corrected mu = mu - Delta_mu; repeat with the corrected medians (PERSPECTIVE_N_ITER).
    Returns (pmra_corr, pmde_corr, delta_pmra, delta_pmde)."""
    rv = rv_cluster if np.isfinite(rv_cluster) else 0.0
    (e0, n0, r0), (e, n, _) = sky_axes(np.median(ra), np.median(dec)), sky_axes(ra, dec)
    d_x = d_y = np.zeros(len(plx))
    for _ in range(PERSPECTIVE_N_ITER):
        va, vd = np.median(PM_TO_KMS * (pmra - d_x) / plx), np.median(PM_TO_KMS * (pmde - d_y) / plx)
        space = va * e0[0] + vd * n0[0] + rv * r0[0]
        d_x, d_y = (plx / PM_TO_KMS) * (e @ space - va), (plx / PM_TO_KMS) * (n @ space - vd)
    return pmra - d_x, pmde - d_y, d_x, d_y


def decompose_out_az(tx, ty, vx, vy):
    """Split residual velocities into the component pointing away from the centre (v_out) and the counter-clockwise tangential one (v_az).
    TERMINOLOGY: r_hat = offset direction, phi_hat = r_hat rotated +90 deg; v_out = v . r_hat (expansion > 0), v_az = v . phi_hat (rotation).
    WORKFLOW: 1) unit vectors from the offsets (stars at the exact centre get 0); 2) dot products."""
    r = np.hypot(tx, ty)
    r = np.where(r < 1e-12, np.inf, r)
    rx, ry = tx / r, ty / r
    return vx * rx + vy * ry, -vx * ry + vy * rx


def _boot_median(x, n_boot, rng):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    return float(np.median(x)), float(np.std(np.median(x[idx], axis=1), ddof=1))


def _nll_disp(theta, V, C, mixture):
    """Negative log-likelihood of 2-D velocities with per-star covariance (Walker et al. 2006, extended to 2-D, isotropic intrinsic sigma).
    params: mu_x, mu_y, ln sigma [, logit f_out, ln sigma_out]. Each star: N2(v - mu; sigma^2 I + C_i); the outlier component is a broad
    N2 with sigma_out^2 I + C_i around the same mean."""
    mx, my, ls = theta[0], theta[1], theta[2]
    dv = V - np.array([mx, my])

    def lnN(sig2):
        a, b, c = C[:, 0, 0] + sig2, C[:, 0, 1], C[:, 1, 1] + sig2
        det = a * c - b * b
        q = (c * dv[:, 0] ** 2 - 2 * b * dv[:, 0] * dv[:, 1] + a * dv[:, 1] ** 2) / det
        return -0.5 * q - 0.5 * np.log(det) - np.log(2 * np.pi)
    ll = lnN(np.exp(2 * ls))
    if mixture:
        f = 1.0 / (1.0 + np.exp(-theta[3]))
        ll = np.logaddexp(np.log1p(-f) + ll, np.log(f) + lnN(np.exp(2 * theta[4])))
    return -float(np.sum(ll))


def fit_dispersion(V, C, mixture: bool = False, x0_sigma: float | None = None) -> dict:
    """Maximum-likelihood mean velocity and intrinsic 1-D dispersion.
    TERMINOLOGY: V = (n,2) velocities (km/s); C = (n,2,2) per-star measurement covariance; sigma = intrinsic 1-D dispersion (the same
    along both axes); mixture adds a broad outlier population (fraction f, width sigma_out).
    WORKFLOW: 1) start from the measured scatter; 2) Nelder-Mead on the NLL; 3) report mean, sigma, (f, sigma_out), NLL and BIC."""
    from scipy.optimize import minimize
    n = len(V)
    s0 = x0_sigma if x0_sigma is not None else max(0.05, float(np.sqrt(max(np.var(V, axis=0).mean() - np.mean(C[:, [0, 1], [0, 1]]), 0.01))))
    x0 = [float(np.median(V[:, 0])), float(np.median(V[:, 1])), np.log(s0)] + ([-2.0, np.log(5 * s0 + 1.0)] if mixture else [])
    r = minimize(_nll_disp, x0, args=(V, C, mixture), method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-8, maxiter=4000))
    k = len(x0)
    out = dict(mu_x=float(r.x[0]), mu_y=float(r.x[1]), sigma=float(np.exp(r.x[2])), nll=float(r.fun), n_par=k,
               bic=float(2 * r.fun + k * np.log(n)), converged=bool(r.success))
    if mixture:
        f_out, s_out = float(1.0 / (1.0 + np.exp(-r.x[3]))), float(np.exp(r.x[4]))
        if s_out < out['sigma']:                                   # labels swapped: 'sigma' must be the narrow (cluster) component
            out['sigma'], s_out, f_out = s_out, out['sigma'], 1.0 - f_out
        out.update(f_out=f_out, sigma_out=s_out)
    return out


def virial_sigma(mass_msun: float, r_hm_pc: float, eta: float = ETA_VIRIAL) -> float:
    """Virial 1-D velocity dispersion sigma = sqrt(G M / (eta r_hm)).
    TERMINOLOGY: M = cluster mass (Msun, e.g. M_T from binaries.cluster_mass); r_hm = projected half-mass radius (pc), as half_number_radius_pc returns it; eta ~ 10 (structure factor, configurable).
    Comparing it with the measured sigma_1D tells whether the cluster is bound (measured ~ virial) or expanding / supervirial (measured >> virial)."""
    if mass_msun <= 0 or r_hm_pc <= 0 or eta <= 0:
        raise ValueError('mass, r_hm and eta must be positive.')
    return float(np.sqrt(G_PC_KMS2_MSUN_kinematics * mass_msun / (eta * r_hm_pc)))


def half_number_radius_pc(ra, dec, d_pc) -> float:
    """Projected half-number radius (pc): median angular distance from the centre x distance. A proxy for r_hm when masses are not weighted
    (3-D r_hm ~ 4/3 x projected for a spherical cluster; the caller decides)."""
    tx, ty = tangent_offsets(ra, dec)
    return float(np.median(np.hypot(tx, ty)) * d_pc)


def compute_velocities(base: pd.DataFrame, eta: float = ETA_VIRIAL, plx_mode: str = VEL_PLX_MODE, epsi_max: float | None = EPSI_MAX,
                       perspective: bool = PERSPECTIVE_CORRECTION, mass_msun: float | None = None, n_boot: int = N_BOOT_KIN,
                       seed: int = KIN_BOOT_SEED, pm_floor: float | None = None, pm_err_inflation: float = PM_ERR_INFLATION,
                       epoch: float | None = None, pm_err_inflation_ruwe: bool = False) -> dict:
    """Tangential velocities, outward / azimuthal motion and the intrinsic velocity dispersion of a member table.
    TERMINOLOGY: v = k mu / plx (km/s); v_out / v_az = residual velocity along / around the direction from the cluster centre; sigma_1D =
    intrinsic 1-D dispersion by maximum likelihood with each star's own error covariance; mixture = broad outlier component accepted when it
    lowers BIC by > DELTA_BIC_MIN (binaries and non-members inflate sigma if forced into one Gaussian).
    WORKFLOW: 1) drop rows lacking astrometry; apply epsi < epsi_max when the column exists; 2) cluster RV from Gaia RVs -> perspective
    correction of the PMs (skipped and reported when fewer than MIN_RV_STARS RVs); 3) v = k mu / plx (star or cluster parallax);
    4) per-star 2x2 velocity covariance from e_pm and e_plx; 5) median v_out and v_az of the residual velocities with bootstrap errors;
    6) ML fit with one Gaussian and with the outlier mixture, choose by delta-BIC; 7) sigma error by bootstrap of the chosen model;
    8) optional virial sigma if mass_msun is given.
    SYSTEMATICS (pm_floor, mas/yr; pm_err_inflation; pm_err_inflation_ruwe): pm_floor=None takes PM_FLOOR_BY_EPOCH[epoch] (DR4: 0.0041; otherwise 0). The inflation
    multiplies each star's PM error before step 4; pm_err_inflation_ruwe=True additionally multiplies by max(1, RUWE) per star (a convention, RUWE being a normalised
    residual; NOT a published DR4 prescription; off by default). The floor is a spatially
    CORRELATED systematic (constant over a cluster-sized patch), so it does not enter sigma_1D or v_out (both are measured relative to the cluster
    mean); it is reported as an uncertainty on the cluster MEAN velocity (sys_mean_kms) and, as a worst case, sigma_1d_floor_indep_kms refits sigma with
    the floor added in quadrature to every star as if it were independent (this can only lower sigma: a bound, not an estimate)."""
    need = ['RA_ICRS', 'DE_ICRS', 'Plx', 'pmRA', 'pmDE', 'e_pmRA', 'e_pmDE', 'e_Plx']
    require_columns(base, need)
    d0 = base.dropna(subset=need)
    d0 = d0[d0['Plx'] > 0]
    notes = []
    epsi_k = next((k for k in EPSI_COLUMNS if k in d0), None)
    if epsi_max is not None and epsi_k is not None:
        d0 = d0[d0[epsi_k] < epsi_max]
    elif epsi_max is not None:
        notes.append('no astrometric_excess_noise (epsi) column: EPSI_MAX cut skipped')
    if len(d0) < MIN_STARS_DISP:
        raise ValueError(f'Only {len(d0)} usable stars; need >= {MIN_STARS_DISP} for a velocity dispersion.')
    ra, dec = d0['RA_ICRS'].to_numpy(float), d0['DE_ICRS'].to_numpy(float)
    if ra.max() - ra.min() > 180:
        ra = np.where(ra < 180, ra + 360, ra)
    plx, e_plx = d0['Plx'].to_numpy(float), d0['e_Plx'].to_numpy(float)
    pmra, pmde = d0['pmRA'].to_numpy(float), d0['pmDE'].to_numpy(float)
    infl = np.full(len(d0), float(pm_err_inflation))
    if pm_err_inflation_ruwe and 'RUWE' in d0:
        infl = infl * np.maximum(1.0, np.nan_to_num(d0['RUWE'].to_numpy(float), nan=1.0))   # per-star: errors scale with RUWE where RUWE > 1
    e_ra, e_de = d0['e_pmRA'].to_numpy(float) * infl, d0['e_pmDE'].to_numpy(float) * infl

    rv_k = next((k for k in RV_COLUMNS if k in d0), None)
    rv_c, n_rv = float('nan'), 0
    if perspective and rv_k is not None:
        rv = d0[rv_k].to_numpy(float)
        ok = np.isfinite(rv)
        n_rv = int(ok.sum())
        if n_rv >= MIN_RV_STARS:
            rv_c = float(np.median(rv[ok]))                       # median: a few binaries with wild RVs must not drive the correction
        else:
            notes.append(f'only {n_rv} Gaia RVs (< {MIN_RV_STARS}): perspective correction skipped for the radial term (projection term applied)')
    elif perspective:
        notes.append('no RV column: perspective correction skipped for the radial term (projection term applied)')
    if perspective:
        pmra, pmde, _, _ = perspective_correction(ra, dec, pmra, pmde, plx, rv_c)

    plx_c = float(np.median(plx))
    plx_use = plx if plx_mode == 'star' else np.full_like(plx, plx_c)
    vx, vy = PM_TO_KMS * pmra / plx_use, PM_TO_KMS * pmde / plx_use
    C = np.zeros((len(d0), 2, 2))
    kk = PM_TO_KMS / plx_use
    C[:, 0, 0], C[:, 1, 1] = (kk * e_ra) ** 2, (kk * e_de) ** 2
    if plx_mode == 'star':                                        # parallax error moves both components together -> off-diagonal covariance
        C[:, 0, 0] += (vx / plx_use * e_plx) ** 2
        C[:, 1, 1] += (vy / plx_use * e_plx) ** 2
        C[:, 0, 1] = C[:, 1, 0] = vx * vy / plx_use ** 2 * e_plx ** 2
    V = np.column_stack([vx, vy])

    rng = np.random.default_rng(seed)
    tx, ty = tangent_offsets(ra, dec)
    res_x, res_y = vx - np.median(vx), vy - np.median(vy)
    v_out, v_az = decompose_out_az(tx, ty, res_x, res_y)
    m_out, e_out = _boot_median(v_out, n_boot, rng)
    m_az, e_az = _boot_median(v_az, n_boot, rng)

    f1 = fit_dispersion(V, C, mixture=False)
    f2 = fit_dispersion(V, C, mixture=True)
    use_mix = (f1['bic'] - f2['bic']) > DELTA_BIC_MIN and f2['converged']
    best, key = (f2, True) if use_mix else (f1, False)
    idx = rng.integers(0, len(V), size=(max(50, n_boot // 5), len(V)))
    boots = []
    for i in idx:                                                 # bootstrap the chosen model (fewer draws: each is an optimisation)
        try:
            boots.append(fit_dispersion(V[i], C[i], mixture=key, x0_sigma=best['sigma'])['sigma'])
        except Exception:
            continue
    sig_err = float(np.std(boots, ddof=1)) if len(boots) > 5 else float('nan')
    floor = float(PM_FLOOR_BY_EPOCH.get(epoch, PM_FLOOR_MAS_YR) if pm_floor is None else pm_floor)
    sys_mean = float(PM_TO_KMS * floor / plx_c) if floor > 0 else 0.0
    sig_floor = float('nan')
    if floor > 0:                                                 # worst case: floor treated as an independent per-star error
        Cf = C.copy()
        Cf[:, 0, 0] += (kk * floor) ** 2
        Cf[:, 1, 1] += (kk * floor) ** 2
        try:
            sig_floor = float(fit_dispersion(V, Cf, mixture=key, x0_sigma=best['sigma'])['sigma'])
        except Exception:
            notes.append('sigma refit with the floor did not converge')
    out = dict(n=len(d0), epoch=epoch, pm_floor_mas_yr=floor, pm_err_inflation=float(pm_err_inflation), pm_err_inflation_ruwe=bool(pm_err_inflation_ruwe), sys_mean_kms=sys_mean,
               sigma_1d_floor_indep_kms=sig_floor, rv_cluster_kms=rv_c, n_rv=n_rv, plx_mode=plx_mode, plx_cluster_mas=plx_c, notes=notes,
               v_out_kms=m_out, v_out_err=e_out, v_az_kms=m_az, v_az_err=e_az,
               sigma_1d_kms=best['sigma'], sigma_1d_err=sig_err, mixture_used=bool(use_mix), delta_bic=float(f1['bic'] - f2['bic']),
               single=f1, mixture=f2, mean_vx_kms=best['mu_x'], mean_vy_kms=best['mu_y'],
               median_meas_err_kms=float(np.median(np.sqrt(0.5 * (C[:, 0, 0] + C[:, 1, 1])))))
    if mass_msun:
        r_hn = half_number_radius_pc(ra, dec, 1000.0 / plx_c)
        out.update(r_hn_pc=r_hn, sigma_vir_kms=virial_sigma(mass_msun, r_hn, eta), mass_msun=float(mass_msun), eta=eta)
    return out


# ====================================================================================================
# from starnest/dynamics.py
# ====================================================================================================


def mst_length(xy: np.ndarray) -> float:
    """Total edge length of the Euclidean minimum spanning tree of an (n, 2) array (n >= 2)."""
    return float(minimum_spanning_tree(squareform(pdist(xy))).sum())


def mass_segregation_ratio(xy: np.ndarray, mass: np.ndarray, n_massive=N_MASSIVE, n_random: int = N_RANDOM, seed: int = MSR_SEED) -> pd.DataFrame:
    """Allison et al. (2009) MSR for several subset sizes.
    TERMINOLOGY: xy = positions (any linear unit; the ratio is scale-free); l_massive = MST length of the N heaviest stars;
    l_rand = MST length of N randomly chosen stars; Lambda = mean(l_rand) / l_massive; Lambda_err_lo / hi = (mean -+ std)(l_rand)/l_massive.
    WORKFLOW: 1) rank by mass; 2) for each N: MST of the top N; 3) n_random random N-subsets -> mean and std of their MST; 4) ratio.
    N >= number of stars gives NaN (the 'subset' would be the whole cluster). Ties in mass are broken by array order."""
    xy, mass = np.asarray(xy, float), np.asarray(mass, float)
    ok = np.isfinite(mass) & np.isfinite(xy).all(axis=1)
    xy, mass = xy[ok], mass[ok]
    n = len(mass)
    rng = np.random.default_rng(seed)
    order = np.argsort(-mass, kind='stable')
    rows = []
    for nm in n_massive:
        if nm < 2 or nm >= n:
            rows.append(dict(N=nm, l_massive=np.nan, l_random=np.nan, l_random_std=np.nan, Lambda=np.nan, Lambda_lo=np.nan, Lambda_hi=np.nan))
            continue
        l_m = mst_length(xy[order[:nm]]) or np.nan              # all at one position: no ratio
        l_r = np.array([mst_length(xy[rng.choice(n, nm, replace=False)]) for _ in range(n_random)])
        mean, sd = float(l_r.mean()), float(l_r.std(ddof=1))
        rows.append(dict(N=nm, l_massive=l_m, l_random=mean, l_random_std=sd, Lambda=mean / l_m, Lambda_lo=(mean - sd) / l_m, Lambda_hi=(mean + sd) / l_m))
    return pd.DataFrame(rows)


def tidal_radius(mass_msun: float, a: float = OORT_A, b: float = OORT_B) -> float:
    """Tidal radius (pc): r_t = (G M / (2 (A - B)^2))^(1/3).
    TERMINOLOGY: A, B = Oort constants (km/s/kpc); (A - B) = angular speed Omega of the local circular orbit. General form (King 1962): r_t^3 = G M / (4 Omega^2 - kappa^2)
    = G M / (4 A (A - B)); for a flat rotation curve (A = -B) this is the formula used here. With A = 15.3, B = -11.9 the general form is 4 % smaller. Stars beyond r_t are lost to the Galaxy.
    WORKFLOW: 1) (A - B) in km/s/pc; 2) cube root of G M / (2 (A-B)^2)."""
    if mass_msun <= 0:
        raise ValueError('mass must be positive.')
    ab = (a - b) * 1e-3                                      # km/s/kpc -> km/s/pc
    return float((G_PC_KMS2_MSUN_dynamics * mass_msun / (2.0 * ab ** 2)) ** (1.0 / 3.0))


def relaxation_time(n_stars: int, r_hm_pc: float, sigma_kms: float, d_factor: float = D_FACTOR) -> dict:
    """Relaxation time in Myr: t_E = N / (8 ln N) * D / sigma_v.
    TERMINOLOGY: N = number of stars (use the TOTAL, e.g. M_T / <m>, not just the observed members, when known); D = d_factor x r_hm (pc);
    sigma_kms = 1-D dispersion (sigma_v = SIGMA_3D_FACTOR x sigma_kms); t_cross = D / sigma_v.
    WORKFLOW: 1) t_cross = D / sigma in Myr; 2) multiply by N / (8 ln N)."""
    if n_stars < 2 or r_hm_pc <= 0 or sigma_kms <= 0:
        raise ValueError('need n_stars >= 2, r_hm > 0, sigma > 0.')
    t_cross = d_factor * r_hm_pc / (SIGMA_3D_FACTOR * sigma_kms) * PC_PER_KMS_IN_MYR
    return dict(t_cross_myr=float(t_cross), t_relax_myr=float(n_stars / (8.0 * np.log(n_stars)) * t_cross), n_stars=int(n_stars))


def orbit_tail_check(ra, dec, plx_mas, pmra, pmde, rv_kms, xyz_members_pc: np.ndarray, t_myr: float = ORBIT_T_MYR, n_steps: int = ORBIT_N_STEPS) -> dict:
    """Integrate the cluster orbit in MWPotential2014 and test whether the members are stretched along it.
    TERMINOLOGY: ra, dec (deg), plx_mas, pmra, pmde (mas/yr), rv_kms = the cluster's mean 6-D phase-space point; xyz_members_pc = member
    positions in heliocentric Galactic Cartesian axes (e.g. kinematics.kin3d(...)['P']); elongation = sqrt(largest / mean of the other two
    covariance eigenvalues); angle = angle between the principal axis and the orbit tangent (0 or 180 = aligned).
    WORKFLOW: 1) galpy Orbit from the mean point; 2) integrate today -> +t and today -> -t Myr (galpy puts the starting point at the FIRST time of the list, so one
    run from -t to +t would place the cluster's present position 50 Myr in the past); 3) tangent at t=0 in heliocentric Galactic axes (galpy helioX/Y/Z);
    4) PCA of the member positions; 5) tail-like if elongation >= TAIL_ELONGATION_MIN and angle <= TAIL_ANGLE_MAX_DEG.
    Heuristic only: a real tail test needs the extended field, which the quality-cut member list does not contain.
    Requires galpy; raises RuntimeError when it is missing."""
    try:
        import astropy.units as u
        from galpy.orbit import Orbit
        from galpy.potential import MWPotential2014
    except ImportError as e:
        raise RuntimeError(f'galpy is not installed ({e}); orbit / tail check skipped.')
    mid = n_steps // 2

    def leg(t_end):                                          # heliocentric path (pc) from today to t_end
        o = Orbit([float(ra), float(dec), 1.0 / float(plx_mas), float(pmra), float(pmde), float(rv_kms)], radec=True, ro=R0_KPC, vo=V0_KMS)
        t = np.linspace(0.0, t_end, mid + 1) * u.Myr
        o.integrate(t, MWPotential2014)
        return np.column_stack([np.asarray(f(t)) * 1000.0 for f in (o.helioX, o.helioY, o.helioZ)])       # kpc -> pc
    path = np.vstack([leg(-t_myr)[::-1], leg(t_myr)[1:]])        # path[mid] = today
    ts = np.linspace(-t_myr, t_myr, 2 * mid + 1)
    tangent = path[mid + 1] - path[mid - 1]
    tangent = tangent / np.linalg.norm(tangent)
    P = np.asarray(xyz_members_pc, float)
    P = P[np.isfinite(P).all(axis=1)]
    if len(P) < 5:
        raise ValueError('need >= 5 member positions for the tail check.')
    w, v = np.linalg.eigh(np.cov((P - P.mean(0)).T))
    elong = float(np.sqrt(w[2] / max(np.mean(w[:2]), 1e-12)))
    cosang = abs(float(np.dot(v[:, 2], tangent)))
    ang = float(np.degrees(np.arccos(np.clip(cosang, -1, 1))))
    los = path[mid] / np.linalg.norm(path[mid])              # Sun -> cluster, from the orbit at t = 0: P may be centred on the cluster, so it cannot give this direction
    los_ang = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(tangent, los))), -1, 1))))
    degenerate = los_ang < TAIL_MIN_LOS_ANGLE_DEG
    return dict(elongation=elong, angle_deg=ang, los_angle_deg=los_ang, los_degenerate=bool(degenerate),
                tail_like=bool(elong >= TAIL_ELONGATION_MIN and ang <= TAIL_ANGLE_MAX_DEG and not degenerate),
                orbit_path_pc=path, t_myr=ts, orbit_tangent=tangent, principal_axis=v[:, 2])


# ====================================================================================================
# from starnest/stars.py
# ====================================================================================================


def best_masses(d: pd.DataFrame, bin_table: pd.DataFrame | None = None) -> np.ndarray:
    """Mass per star for mass segregation: the binary-aware primary mass where the Monte Carlo found a match, else the isochrone mass."""
    masses = d['MC_Mass'].to_numpy(float)
    if bin_table is not None and len(bin_table) == len(d):
        mc = bin_table['MC_Mass'].to_numpy(float).copy()
        if 'Star_Type' in d:
            mc[d['Star_Type'].isin(EVOLVED_TYPES).to_numpy()] = np.nan     # binary matching is main-sequence only
        masses = np.where(np.isfinite(mc), mc, masses)
    return masses


def total_star_number(masses: np.ndarray, m_total: float, n_unseen: float | None = None) -> int:
    """Number of stars behind the total mass (for the relaxation time): observed + unseen, or total mass / mean observed mass."""
    n = len(masses)
    if n_unseen is not None:
        return n + round(n_unseen)
    mean_m = np.nanmean(masses) if np.isfinite(masses).any() else np.nan
    return max(n, round(float(m_total) / max(mean_m, 1e-3))) if np.isfinite(mean_m) else n


# ====================================================================================================
# from starnest/paper_figures.py
# ====================================================================================================


_LOCK = threading.Lock()                                    # matplotlib settings are global: one figure at a time


def _text(s) -> str:
    """Text of the page -> matplotlib text: no HTML, subscripts and Greek letters as mathematics."""
    s = '' if s is None else str(s.get('text', '') if isinstance(s, dict) else s)
    if s in AXIS_TEXT:
        return AXIS_TEXT[s]
    s = re.sub(r'<br\s*/?>', ' ', s)
    for pat, new in SHORT:
        s = re.sub(pat, new, s)
    s = re.sub(r'<sub>(.*?)</sub>', r'$_{\\rm \1}$', s)
    s = re.sub(r'<[^>]+>', '', s).replace('χ²_ν', r'$\chi^2_\nu$').replace('Γ', r'$\Gamma$').replace('Λ', r'$\Lambda$').replace('₀', r'$_0$')
    s = re.sub(r'\bA_V\b', r'$A_V$', re.sub(r'\bG_lim\b', r'$G_{\\rm lim}$', s))
    s = s[:1].upper() + s[1:] if re.match(r'(orbit|found|not found|members?|colour)\b', s) else s
    s = re.sub(r'\s*\[pc\]', ' (pc)', s).replace('Main Sequence', 'Main sequence').replace('Pre-Main sequence', 'Pre-main sequence').replace('Red Giant / Supergiant', 'Red giant / supergiant').replace('White Dwarf', 'White dwarf')
    return re.sub(r'(?<![\w$])-(?=\d)', '\u2212', s)        # a real minus sign


def _look(name: str, k: int) -> dict:
    n = str(name or '').lower()
    return dict(next((v for p, v in SERIES if re.search(p, n)), OTHER[k % len(OTHER)]))


def _num(v) -> np.ndarray:
    return np.array([np.nan if q is None else q for q in (v if v is not None else [])], float)


def _split_by_flag(t: dict) -> list:
    """A series whose points carry a list of colours (HDBSCAN yes / no) -> one series per colour, so that each gets its own symbol."""
    col = (t.get('marker') or {}).get('color')
    if not isinstance(col, (list, tuple)):
        return [t]
    x, y, out = _num(t.get('x')), _num(t.get('y')), []
    for k, c in enumerate(dict.fromkeys(col)):
        m = np.array([q == c for q in col])
        out.append(dict(t, x=x[m], y=y[m], marker={}, name=HDBSCAN_NAMES[str(c).lower() == '#00d4ff'] if len(set(col)) <= 2 else f'group {k + 1}'))
    return sorted(out, key=lambda q: q['name'])


def _arrows(ax, t: dict, st: dict):
    """Proper-motion arrows of the page: 9 values per star (shaft, two wings). Symbol at the star, so the groups differ in more than colour."""
    x, y = _num(t['x']), _num(t['y'])
    ax.plot(x, y, color=st['c'], lw=0.6, zorder=st['z'], solid_capstyle='round')
    ax.plot(x[::9], y[::9], ls='none', marker=st['m'], ms=0.8 * st['s'], color=st['c'], mfc='white' if st.get('open') else st['c'], mew=0.5, zorder=st['z'] + 0.5, label=_text(t.get('name')))


def _histogram(ax, t: dict, k: int):
    b = t.get('xbins') or {}
    v = _num(t.get('x'))
    v = v[np.isfinite(v)]
    edges = np.arange(b['start'], b['end'] + 0.5 * b['size'], b['size']) if b.get('size') else 40
    dens = t.get('histnorm') == 'probability density'
    look = dict(histtype='stepfilled', fc='#D0D0D0', ec='#707070', lw=0.6) if k == 0 else dict(histtype='stepfilled', fc='none', ec=BLUE, hatch='////', lw=LINE_LW)
    ax.hist(v, bins=edges, density=dens, label=_text(t.get('name')), zorder=2 + k, **look)


def _series(ax, t: dict, k: int, three_d: bool = False):
    st = _look(t.get('name'), k)
    mode = str(t.get('mode') or ('lines' if t.get('line') else 'markers'))
    xy = [_num(t.get(c)) for c in (('x', 'y', 'z') if three_d else ('x', 'y'))]
    if not len(xy[0]):
        return
    if 'lines' not in mode:
        st['ls'] = 'none'
    elif st.get('ls') is None:
        st['ls'] = {'dash': '--', 'dot': ':', 'dashdot': '-.'}.get((t.get('line') or {}).get('dash'), '-')
    if 'markers' not in mode:
        st['m'] = ''
    elif not st.get('m'):
        st['m'], st['s'] = 'o', 2.6
    if 'open' in str((t.get('marker') or {}).get('symbol') or ''):
        st['open'] = True
    kw = dict(color=st['c'], ls=st['ls'], lw=st.get('lw', LINE_LW), marker=st['m'], ms=st.get('s', 2.6), mfc='white' if st.get('open') else st['c'],
              mec=st.get('edge', st['c']), mew=0.6 if st.get('open') or st['m'] == 'x' or st.get('edge') else 0.0, label=_text(t.get('name')) or None)
    if st['m'] == '*':
        kw.update(mec='white', mew=0.5)
    if not three_d:
        kw.update(zorder=st['z'], rasterized=len(xy[0]) > RASTER_ABOVE)
    e = t.get('error_y') or {}
    if e.get('array') is not None and not three_d:
        hi = _num(e['array'])
        lo = _num(e['arrayminus']) if e.get('arrayminus') is not None else hi
        for cap in ax.errorbar(xy[0], xy[1], yerr=[lo, hi], capsize=1.8, elinewidth=ERROR_LW, ecolor=st['c'], **kw)[1]:
            cap.set_markeredgewidth(ERROR_LW)
    else:
        ax.plot(*xy, **kw)


def _axis(ax, which: str, spec: dict, equal: bool):
    """Range as on the screen when the user zoomed, otherwise fitted to the data. Plotly replaces autorange 'reversed' by true once a plot is drawn: then the order of
    the range tells the direction (magnitudes downwards, RA to the left)."""
    rng, auto = spec.get('range'), spec.get('autorange')
    getattr(ax, f'set_{which}label')(_text(spec.get('title')))
    if spec.get('type') == 'log':
        getattr(ax, f'set_{which}scale')('log')
        a = getattr(ax, f'{which}axis')
        a.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0))); a.set_major_formatter(ScalarFormatter()); a.set_minor_formatter(NullFormatter())
    if rng and len(rng) == 2 and None not in rng and auto in (None, False):
        lo, hi = (10 ** float(v) if spec.get('type') == 'log' else float(v) for v in rng)
        getattr(ax, f'set_{which}lim')(lo, hi)
    elif (auto == 'reversed' or (rng and len(rng) == 2 and None not in rng and float(rng[0]) > float(rng[1]))) and not getattr(ax, f'{which}axis_inverted')():
        getattr(ax, f'invert_{which}axis')()


def _legend_symbols(lg):
    for q in lg.legend_handles:                              # the tiny dots of field stars would be invisible in the legend
        if hasattr(q, 'get_markersize') and q.get_marker() not in ('None', None, ''):
            q.set_markersize(min(6.0, max(3.4, q.get_markersize())))


def _place_legend(fig, ax):
    """Legend in the emptiest corner; when every corner covers data, above the plot."""
    h, lab = ax.get_legend_handles_labels()
    if len(h) < 2:
        return
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    pts, solid = [np.empty((0, 2))], [np.empty((0, 2))]                                              # points of clouds; points along lines, error bars and outlines
    along = lambda a, b, n: a + (b - a) * np.linspace(0, 1, n)[:, None]
    for ln in ax.get_lines():
        q = np.column_stack([np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)])
        q = q[np.isfinite(q).all(axis=1)]
        if len(q) > 1 and ln.get_linestyle() not in ('None', 'none', '', ' ') and len(q) < 2000:      # long straight lines: points in between count too
            solid.append(ax.transData.transform(np.concatenate([along(a, b, 40) for a, b in zip(q[:-1], q[1:])])))
        else:
            pts.append(ax.transData.transform(q))
    for lc in ax.collections:                                                                        # error bars
        if hasattr(lc, 'get_segments'):
            solid += [ax.transData.transform(along(q[0], q[-1], 20)) for q in lc.get_segments() if len(q) > 1 and np.isfinite(q).all()]
    for p in ax.patches:                                                                             # histogram outlines
        v = p.get_path().vertices
        solid.append(p.get_transform().transform(np.concatenate([along(a, b, 12) for a, b in zip(v[:-1], v[1:])]) if len(v) > 1 else v))
    box = ax.get_window_extent()
    cut = lambda q, b, pad: q[(q[:, 0] > b.x0 - pad) & (q[:, 0] < b.x1 + pad) & (q[:, 1] > b.y0 - pad) & (q[:, 1] < b.y1 + pad)]
    cloud, solid = cut(np.concatenate(pts), box, 0), cut(np.concatenate(solid), box, 0)
    kw = dict(frameon=False, handlelength=2.4, labelspacing=0.3, borderpad=0.4, handletextpad=0.5, numpoints=1)
    best = None
    for loc in ('upper right', 'upper left', 'lower left', 'lower right'):
        b = ax.legend(h, lab, loc=loc, **kw).get_window_extent(canvas.get_renderer())
        hit = (len(cut(solid, b, 2)), len(cut(cloud, b, 2)))
        if b.width < 0.72 * box.width and (best is None or hit < best[0]):
            best = (hit, loc)
    if best is not None and best[0][0] == 0 and best[0][1] <= (LEGEND_FREE * len(cloud) if len(cloud) > 1000 else 0):
        _legend_symbols(ax.legend(h, lab, loc=best[1], **kw))
        return
    ax.get_legend().remove()
    full = fig.bbox.width
    for ncol in range(min(4, len(h)), 0, -1):                                                          # as many columns as fit
        lg = fig.legend(h, lab, loc='outside upper center', ncol=ncol, columnspacing=1.0, **dict(kw, handlelength=2.1))
        _legend_symbols(lg)
        canvas.draw()
        if lg.get_window_extent(canvas.get_renderer()).width <= 0.98 * full or ncol == 1:
            return
        lg.remove()


def _draw_3d(fig, traces: list, layout: dict):
    """3-D positions seen from the direction chosen on the page. The view is enlarged until it fills the width, then the height of the figure follows."""
    fig.set_layout_engine('none')
    fig.set_size_inches(fig.get_figwidth(), 1.4 * fig.get_figwidth())                                # room on all sides while the right enlargement is looked for
    ax = fig.add_axes((0, 0, 1, 1), projection='3d')
    for k, t in enumerate(traces):
        _series(ax, t, k, True)
    sc = layout.get('scene') or {}
    lim = {c: getattr(ax, f'get_{c}lim')() for c in 'xyz'}
    size = {c: max(b - a, 1e-6) for c, (a, b) in lim.items()}
    pad = dict(x=6, y=6, z=2) if fig.get_figwidth() > 5 else dict(x=10, y=10, z=3)                    # pt: axis labels clear of the numbers
    for c in 'xyz':
        getattr(ax, f'set_{c}label')(_text((sc.get(f'{c}axis') or {}).get('title')), labelpad=pad[c])
        a = getattr(ax, f'{c}axis')
        a.set_pane_color((1, 1, 1, 1)); a._axinfo['grid'].update(color='#D9D9D9', linewidth=0.5)
        a.set_tick_params(pad=-2)
        a.set_major_locator(MaxNLocator(max(2, round(5 * size[c] / max(size.values())))))              # a short axis gets few numbers
    eye = ((sc.get('camera') or {}).get('eye')) or dict(x=1.25, y=1.25, z=1.25)
    ax.view_init(elev=float(np.degrees(np.arctan2(eye['z'], np.hypot(eye['x'], eye['y'])))), azim=float(np.degrees(np.arctan2(eye['y'], eye['x']))))
    canvas, zoom, W, H0, dpi = FigureCanvasAgg(fig), 0.6, fig.get_figwidth(), fig.get_figheight(), fig.dpi

    def ink():                                                                                       # what is really drawn (inches from the left / lower edge)
        ax.set_box_aspect([size[c] for c in 'xyz'], zoom=zoom)                                       # same scale on the three axes
        canvas.draw()
        dark = (np.asarray(canvas.buffer_rgba())[..., :3] < 245).any(axis=2)
        c, q = np.flatnonzero(dark.any(axis=0)), np.flatnonzero(dark.any(axis=1))
        return c[0] / dpi, c[-1] / dpi, H0 - q[-1] / dpi, H0 - q[0] / dpi
    for _ in range(3):
        x0, x1, y0, y1 = ink()
        zoom *= 0.95 * W / (x1 - x0)
    while True:                                                                                      # the letters do not shrink with the picture: step back until all is inside
        x0, x1, y0, y1 = ink()
        if min(x0, W - x1, y0, H0 - y1) > 0.02 or zoom < 0.2:
            break
        zoom *= 0.95
    h, lab = ax.get_legend_handles_labels()
    top = 0.24 if len(h) > 1 else 0.04
    H = y1 - y0 + top + 0.06
    fig.set_size_inches(W, H)
    ax.set_position((0.5 - 0.5 * (x0 + x1) / W, (0.04 - y0) / H, 1.0, H0 / H))                       # picture to the middle and to the lower edge
    if len(h) > 1:
        fig.legend(h, lab, loc='upper center', ncol=min(3, len(h)), frameon=False, columnspacing=1.2, handletextpad=0.3, borderpad=0.3)


def draw(kind: str, traces: list, layout: dict | None = None, journal: str = PAPER_JOURNAL, width: str = PAPER_WIDTH, height_mm: float | None = None) -> Figure:
    """One journal figure. kind = plot of the page ('plot-cmd-iso', 'plot-imf', ...): sets the shape; traces / layout: see TERMINOLOGY."""
    if journal not in JOURNALS or width not in ('single', 'double'):
        raise ValueError(f"journal must be one of {tuple(JOURNALS)} and width 'single' or 'double'")
    layout = layout or {}
    traces = [q for t in traces if t.get('visible') not in (False, 'legendonly') for q in _split_by_flag(t)]
    traces = [dict(t, name='Cluster centre' if journal == 'mnras' else 'Cluster center') if str(t.get('name')).lower() == 'cluster center' else t for t in traces]
    if not any(len(t.get('x') if t.get('x') is not None else []) for t in traces):
        raise ValueError('This plot is empty: run its step first.')
    w = JOURNALS[journal][width]
    h = height_mm or w * ASPECT.get(kind, ASPECT[''])[width == 'double']
    with _LOCK, matplotlib.rc_context(PAPER_STYLE):
        fig = Figure(figsize=(w / 25.4, h / 25.4), layout='constrained', facecolor='white')
        fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02)
        if any(t.get('type') == 'scatter3d' for t in traces):
            _draw_3d(fig, traces, layout)
            return fig
        ax = fig.add_subplot()
        for k, t in enumerate(traces):
            if t.get('type') == 'histogram':
                _histogram(ax, t, k)
            elif kind == 'plot-2d-quiver' and t.get('mode') == 'lines':
                _arrows(ax, t, _look(t.get('name'), k))
            else:
                _series(ax, t, k)
        ya = layout.get('yaxis') or {}
        equal = bool(ya.get('scaleanchor'))
        ax.margins(0.04)
        if any(t.get('type') == 'histogram' for t in traces):
            ax.set_ylim(bottom=0)
        _axis(ax, 'x', layout.get('xaxis') or {}, equal)
        _axis(ax, 'y', ya, equal)
        if equal:                                                                                    # same angle on the sky in both directions
            ax.set_aspect(float(ya.get('scaleratio') or 1.0), adjustable='datalim')
        ax.tick_params(direction='in', which='both', top=True, right=True, width=AXIS_LW)
        ax.tick_params(which='major', length=3.2); ax.tick_params(which='minor', length=1.7)
        for a in (ax.xaxis, ax.yaxis):
            if a.get_scale() == 'linear':
                a.set_minor_locator(AutoMinorLocator())
        for s in layout.get('shapes') or []:                                                          # reference lines drawn as shapes on the page
            if s.get('type') == 'line' and s.get('y0') == s.get('y1') and s.get('y0') is not None:
                ax.axhline(float(s['y0']), color='#606060', ls=':', lw=AXIS_LW, zorder=1)
        _place_legend(fig, ax)
    return fig


def to_bytes(fig: Figure, fmt: str = 'pdf') -> bytes:
    """File content. PDF and EPS: vector, fonts embedded. TIFF: LZW, no transparency. The size is the size of the figure, nothing is cropped."""
    if fmt not in PAPER_FORMATS:
        raise ValueError(f'format must be one of {PAPER_FORMATS}')
    buf = io.BytesIO()
    with _LOCK, matplotlib.rc_context(PAPER_STYLE):
        if fmt in ('pdf', 'eps'):
            fig.savefig(buf, format=fmt, dpi=PAPER_DPI[fmt], facecolor='white', metadata={'Creator': 'StarNest'})
        else:
            from PIL import Image
            canvas = FigureCanvasAgg(fig)
            old = fig.dpi
            fig.set_dpi(PAPER_DPI[fmt]); fig.set_facecolor('white')
            canvas.draw()
            Image.fromarray(np.asarray(canvas.buffer_rgba())[..., :3].copy()).save(buf, fmt.upper(), dpi=(PAPER_DPI[fmt],) * 2, **({'compression': 'tiff_lzw'} if fmt == 'tiff' else {}))
            fig.set_dpi(old)
    return buf.getvalue()


def save(kind: str, traces: list, layout: dict, base_path: str, journal: str = PAPER_JOURNAL, width: str = PAPER_WIDTH, formats=('pdf',)) -> list:
    """draw() + files base_path.<format>; returns the paths."""
    os.makedirs(os.path.dirname(os.path.abspath(base_path)), exist_ok=True)
    out = []
    for f in formats:
        fig = draw(kind, traces, layout, journal, width)
        out.append(f'{base_path}.{f}')
        with open(out[-1], 'wb') as fh:
            fh.write(to_bytes(fig, f))
    return out


def msr_traces(msr) -> tuple:
    """Mass segregation ratio against the number of heaviest stars. msr: records or table with N, Lambda, Lambda_lo, Lambda_hi."""
    r = msr.to_dict('records') if hasattr(msr, 'to_dict') else list(msr)
    r = [q for q in r if all(isinstance(q.get(k), (int, float)) and np.isfinite(q[k]) for k in ('Lambda', 'Lambda_lo', 'Lambda_hi'))]
    n, L = np.array([q['N'] for q in r], float), np.array([q['Lambda'] for q in r], float)
    e = dict(array=np.array([q['Lambda_hi'] for q in r]) - L, arrayminus=L - np.array([q['Lambda_lo'] for q in r]))
    return [dict(x=n, y=L, error_y=e, mode='lines+markers', name='Lambda')], dict(xaxis=dict(title='N heaviest stars', type='log'), yaxis=dict(title='Λ<sub>MSR</sub>'), shapes=[dict(type='line', y0=1, y1=1)])


# ====================================================================================================
# from starnest/steps/_terminal.py
# ====================================================================================================


_READ: list = []                        # summaries already named in the terminal


def options(doc: str, input_help: str, default_input: str = '', has_figures: bool = True) -> argparse.ArgumentParser:
    """Options that every step has. A value set in RUN SETTINGS at the top of the file is the default."""
    ap = argparse.ArgumentParser(description=doc.strip().split('\n')[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('input', nargs='?', default=default_input or None, help=input_help)
    ap.add_argument('--name', default=None, help='name of the cluster in the file names (default: from the input file)')
    ap.add_argument('--out', default=OUT_FOLDER, help='output folder')
    if has_figures:
        ap.add_argument('--journal', default=PAPER_JOURNAL, choices=tuple(JOURNALS), help='figure style')
        ap.add_argument('--fig-width', default=PAPER_WIDTH, choices=('single', 'double'), help='figure as wide as one column or the page')
        ap.add_argument('--formats', nargs='*', default=list(FIGURE_FORMATS), choices=PAPER_FORMATS + ('none',), help='figure files; "none" = no figures')
    return ap


def cluster_name(path: str) -> str:
    """UPK_185_DR4_raw.csv, UPK_185_members.csv, ... -> UPK_185"""
    n = re.sub(r'\.[A-Za-z0-9]+$', '', os.path.basename(str(path)))
    return re.sub(r'(_DR\d)?_(raw|gaia|members|extinction|stars|binaries)$', '', n) or 'cluster'


def show(title: str, rows: list) -> pd.DataFrame:
    """Print (quantity, value, unit, note) rows as an aligned table; returns them as a DataFrame."""
    t = pd.DataFrame([tuple(r) + ('',) * (4 - len(r)) for r in rows], columns=['quantity', 'value', 'unit', 'note'], dtype=object)

    def text(v):
        if isinstance(v, (bool, np.bool_)):
            return 'yes' if v else 'no'
        if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
            return '-'
        return f'{v:.4g}' if isinstance(v, (float, np.floating)) and abs(v) < 1000 else f'{v:.1f}' if isinstance(v, (float, np.floating)) else str(v)
    vals = [text(v) for v in t['value']]
    a, b = max(len(q) for q in t['quantity']), min(28, max(len(v) for v in vals))
    print('\n' + title + '\n' + '-' * len(title))
    for (q, _, u, n), v in zip(t.itertuples(index=False), vals):
        print(f'  {q:<{a}}  {v:>{b}} {u:<9} {n}'.rstrip())
    return t


def say(*lines):
    for q in lines:
        if q:
            print(f'  NOTE: {q}')


def write(df: pd.DataFrame, folder: str, file: str) -> str:
    os.makedirs(folder, exist_ok=True)
    p = os.path.join(folder, file)
    df.to_csv(p, index=False)
    print(f'  saved {p}  ({len(df)} rows)')
    return p


def write_figures(figs: dict, folder: str, name: str, journal: str, width: str, formats) -> list:
    """figs = {plot: (traces, layout)}; one file per plot and format, ready for the journal."""
    names = {'plot-ra-dec': 'sky', 'plot-vpd': 'proper_motion', 'plot-gmm-plx': 'parallax', 'plot-gmm-cmd-mem': 'cmd_members', 'plot-cmd-iso': 'cmd_isochrone', 'plot-imf': 'mass_function',
             'dyn-msr': 'mass_segregation', 'plot-2d-quiver': 'motion_vectors', 'plot-3d': '3d'}
    out = []
    for kind, (traces, layout) in figs.items():
        if [f for f in formats if f != 'none']:
            out += save(kind, traces, layout, os.path.join(folder, f'{name}_{names.get(kind, kind)}'), journal, width, [f for f in formats if f != 'none'])
    if out:
        print('  figures: ' + ', '.join(os.path.basename(p) for p in out))
    return out


def beside(path: str, name: str, ending: str) -> str | None:
    """File <name>_<ending> of an earlier step in the folder of `path`, or None."""
    p = os.path.join(os.path.dirname(os.path.abspath(path)), f'{name}_{ending}')
    return p if os.path.isfile(p) else None


def earlier(path: str, name: str, *steps) -> dict:
    """{quantity: value} from the summaries of earlier steps that lie beside the input file."""
    out = {}
    for s in steps:
        p = beside(path, name, f'{s}_summary.csv')
        if p:
            t = pd.read_csv(p, dtype=dict(value=str))
            if p not in _READ:
                print(f'  read {p}')
                _READ.append(p)
            for q, v in zip(t['quantity'], t['value']):
                try:
                    out[q] = float(v)
                except (TypeError, ValueError):
                    out[q] = v
    return out


def finish(main):
    """Run main(); a wrong input ends with one readable line, not with a traceback."""
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')             # old Windows terminals cannot print every letter
    try:
        main()
    except ImportError as e:
        sys.exit(f'ERROR: {e}. Install the packages named at the top of this file.')
    except (ValueError, KeyError, RuntimeError, OSError) as e:
        sys.exit(f'ERROR: {e}')


# ====================================================================================================
# this step
# ====================================================================================================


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
    msr = mass_segregation_ratio(np.column_stack(tangent_offsets(ra, dec)) * d_pc, masses)
    m_t = float(mass) if mass else float(np.nansum(masses))
    out = dict(msr=msr, mass=m_t, mass_source='given' if mass else 'sum of the observed stars (lower limit)', d_pc=d_pc, r_t_pc=tidal_radius(m_t), r_hn_pc=half_number_radius_pc(ra, dec, d_pc), notes=notes)
    if sigma is None or rv is None:
        try:
            v = compute_velocities(d[d['Quality_flag'] != 'unvetted'] if 'Quality_flag' in d else d, n_boot=100)
            sigma, rv = sigma or v['sigma_1d_kms'], v['rv_cluster_kms'] if rv is None else rv
        except (ValueError, KeyError) as e:
            notes.append(f'velocity dispersion unavailable: {e}')
    if sigma and not out['r_hn_pc'] > 0:
        notes.append('relaxation time skipped: all stars have the same position')
    elif sigma:
        n = total_star_number(masses, m_t, n_unseen)
        out['relaxation'] = dict(relaxation_time(n, out['r_hn_pc'] * 4.0 / 3.0, float(sigma)), n_total=n, sigma=float(sigma))
        if log_age is not None:
            out['relaxation']['age_over_trelax'] = float(10 ** log_age / 1e6 / out['relaxation']['t_relax_myr'])
    if orbit and rv is not None and np.isfinite(rv):
        try:
            k3 = kin3d(ra, dec, d['Plx'].to_numpy(float), d['e_Plx'].to_numpy(float))
            out['orbit'] = orbit_tail_check(float(np.median(ra)), float(np.median(dec)), float(np.nanmedian(d['Plx'])), float(np.median(d['pmRA'])), float(np.median(d['pmDE'])), float(rv), k3['P'])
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
    write_figures({'dyn-msr': msr_traces(r['msr'])}, a.out, name, a.journal, a.fig_width, a.formats)


if __name__ == '__main__':
    finish(main)
