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

ONE FILE, NOTHING ELSE OF STARNEST NEEDED: copy it, install the packages, run it.
  pip install matplotlib numpy pandas pillow scikit-learn
  python membership.py --help            all options;  in Python or a notebook:  from membership import run
Settings: RUN SETTINGS (your data) and METHOD SETTINGS (thresholds) below. Made from the package StarNest by tools/build_standalone.py (source: starnest/steps/membership.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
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
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
import matplotlib
import numpy as np
import pandas as pd

# ===================== GLOBAL CONFIGURATION: RUN SETTINGS (change these) =====================
INPUT_FILE = ''                     # raw Gaia CSV; '' = give it on the command line
DISTANCE_PC = None                  # distance of the cluster from the literature (pc); required
HALF_WIDTH = 'auto'                 # 'auto' or a number (pc)
RELEASE = 'auto'                    # auto | DR3 | DR4
CUTS = {}                           # {} = preset of the release; change single cuts here, e.g. {'RUWE_MAX': 1.4, 'E_PM_MAX': 0.1, 'PLX_SNR_MIN': 5, 'GOFAL_MAX': 3, 'NPER_MIN': 10}
CUTOFF = 0.5                        # members have PMemb >= this
PARALLAX_ZERO_POINT = 0.0           # mas, subtracted from every parallax
OUT_FOLDER = 'starnest_output'
FIGURE_FORMATS = ('pdf',)               # pdf, eps, tiff, png

# ===================== GLOBAL CONFIGURATION: METHOD SETTINGS (same values as the web app) =====================
# --- gaia_release ---
RELEASES = ('DR3', 'DR4')
ENCODING = 'latin-1'                                   # same decoding as the original loader
EPOCH = {'DR3': 2016.0, 'DR4': 2017.5}                 # reference epoch (Julian year) of positions and proper motions
VIZIER_MARKERS = ('Plx', 'e_Plx', 'pmRA', 'RUWE')      # all present -> 'vizier' schema
ARCHIVE_MARKERS = ('parallax', 'parallax_error', 'pmra', 'ruwe')   # all present -> 'archive' schema
DR4_ONLY = ('tentative_parallax_bias', 'unreliable_astrometry', 'unreliable_g_photometry',
            'astrometry_origin', 'ap_origin', 'radial_velocity_origin', 'extinction_origin')   # exist in DR4 only (flag columns + *_origin provenance columns)
PLX_CORRECTIONS = ('auto', 'bias_column', 'none')      # auto: use the per-star bias column when present, else none
BIAS_COLUMN = 'tentative_parallax_bias'                # DR4: corrected parallax = parallax - bias (median -0.055 mas on UPK 545)
ROW_CAPS = (1000, 2000, 3000, 5000, 10000, 20000, 50000, 100000, 500000, 1000000, 3000000)   # typical archive / TOP limits: n_rows == cap means truncated
SECTOR_BINS = 8                                        # azimuthal sectors around the footprint centre for the completeness test
SECTOR_MIN_RATIO = 0.5                                 # a sector holding < this x the mean sector count means the cone is not uniformly filled
SECTOR_MIN_ROWS = 2000                                 # below this the sector test is too noisy
ARCHIVE_TO_INTERNAL = {                                # Gaia Archive name -> internal (VizieR-DR3) name
    'source_id': 'Source',
    'ra': 'RA_ICRS', 'dec': 'DE_ICRS',
    'parallax': 'Plx', 'parallax_error': 'e_Plx',
    'pmra': 'pmRA', 'pmra_error': 'e_pmRA', 'pmdec': 'pmDE', 'pmdec_error': 'e_pmDE',
    'phot_g_mean_mag': 'Gmag', 'phot_bp_mean_mag': 'BPmag', 'phot_rp_mean_mag': 'RPmag', 'bp_rp': 'BP-RP',
    'ruwe': 'RUWE', 'astrometric_gof_al': 'gofAL', 'visibility_periods_used': 'Nper',
    'radial_velocity': 'RV', 'radial_velocity_error': 'e_RV',
}
BOOL_COLUMNS = ('unreliable_astrometry', 'unreliable_g_photometry')   # 'true'/'false' text in the archive CSV -> 1.0 / 0.0
DR4_TEXT_KEEP = ('astrometry_origin', 'phot_variable_flag', 'extinction_origin', 'ap_origin', 'radial_velocity_origin')   # text columns kept as text (not coerced to NaN)
PHOT_OFFSET_MODES = ('none', 'dr3_equivalent')           # none: DR4 photometry untouched | dr3_equivalent: subtract the measured DR4-minus-DR3 shift
PHOT_OFFSET_DR4_MINUS_DR3 = {'Gmag': 0.018, 'BPmag': 0.012, 'RPmag': 0.005}   # mag; median over G < 17 on UPK 545 (30 871 positional matches, DR3 moved to J2017.5)
PHOT_OFFSET_G_MAX = 18.0                               # the shift is applied only to stars brighter than this (G); fainter BP / RP differences drift and mix with flux-limit selection
PHOT_ERR_COLUMNS = {'e_Gmag': 'phot_g_mean_flux_over_error', 'e_BPmag': 'phot_bp_mean_flux_over_error', 'e_RPmag': 'phot_rp_mean_flux_over_error'}
MAG_PER_SNR = 2.5 / np.log(10)                         # sigma_mag = 1.0857 / (flux / flux_error)  (small-error limit)
TARGET_PREFIX = 'target_'                              # target block: target_id, target_ra, ..., 'target_separation (deg)'
TARGET_EXTRA = ('epoch',)                              # the archive's 'epoch' is the target's epoch (e.g. 2000), not the data epoch
TARGET_INFO = {'target_id': 'id', 'target_ra': 'ra', 'target_dec': 'dec', 'target_parallax': 'parallax',
               'target_pm_ra': 'pmra', 'target_pm_dec': 'pmdec', 'target_radial_velocity': 'radial_velocity'}
DR4_PARALLAX_NOTE = ('DR4 parallaxes are used uncorrected: the file has no tentative_parallax_bias column. Re-export with that column '
                     '(or pass a justified plx_zp); distances from uncorrected parallaxes read too large by about 2 % (bias median -0.055 mas on UPK 545).')
# a table break: a comment line, or a line made only of commas (VizieR writes both between tables)
TABLE_BREAK = re.compile(r'^(?:#[^\n]*|,+[ \t\r]*)$', re.M)
# --- gmm ---
COL = dict(                                   # VizieR Gaia DR3 column names (do not rename)
    ra='RA_ICRS', dec='DE_ICRS', plx='Plx', e_plx='e_Plx',
    pmra='pmRA', pmde='pmDE', e_pmra='e_pmRA', e_pmde='e_pmDE',
    gmag='Gmag', bp='BPmag', rp='RPmag', color='BP-RP',
    ruwe='RUWE', gofal='gofAL', nper='Nper',
)
QUALITY = dict(RUWE_MAX=1.6, E_PM_MAX=0.1, PLX_SNR_MIN=5, GOFAL_MAX=3, NPER_MIN=10)   # strict </> as in original (= the DR3 preset)
# Quality presets per release. DR3 = the original cuts. DR4 changes only what the longer mission demands, each with its reason:
#   RUWE_MAX 1.4 : DR4 papers use RUWE < 1.4 for clean samples (re-normalised RUWE).
#   NPER_MIN 19  : DR3 required Nper > 10 of a 34-month baseline; DR4's baseline is 66 months (x1.94) -> 10 x 1.94 = 19.4 -> > 19.
#   E_PM_MAX 0.1 : UNCHANGED on purpose. The same absolute precision bar then admits fainter stars, which is the DR4 gain (reported as G_lim shift).
#   DROP_UNRELIABLE : drop stars flagged unreliable_astrometry (only when the column exists in the file).
#   KEEP_UNVETTED : keep stars Gaia gave no quality solution (RUWE missing or Nper == 0) as long as they pass the error and parallax cuts, and mark them
#                   Quality_flag = 'unvetted'. They count for membership / mass function / mass segregation but are left OUT of the velocity fits
#                   (api.compute_velocities). Measured on UPK 545: 3 of the 4 bright DR3 members lost in DR4 are such stars.
QUALITY_BY_RELEASE = dict(
    DR3=dict(QUALITY, DROP_UNRELIABLE=False, KEEP_UNVETTED=False),
    DR4=dict(QUALITY, RUWE_MAX=1.4, NPER_MIN=19, DROP_UNRELIABLE=True, KEEP_UNVETTED=True),
)
G_BINS_BY_RELEASE = dict(DR3=(6.0, 20.0, 0.5), DR4=(6.0, 21.0, 0.5))   # DR4 exports reach G ~ 21; the completeness curve must too
FEATURES = ['pmRA', 'pmDE', 'Plx']
DIST_LIT_PC = 341.0          # literature distance (pc)
HALF_WIDTH_PC = 195.5        # distance window half-width (pc)
CUTOFF_gmm = 0.5                 # member: PMemb >= CUTOFF ; non-member: PMemb <= 1 - CUTOFF
K_DEFAULT = None             # None -> choose K by BIC over K_RANGE (report the K-robustness table) ; 2 = Colab script (cluster + field, no BIC) ; other int -> force that K
K_RANGE = (2, 6)
N_INIT = 5                   # random EM starts per K
N_DENSE_STARTS = 3           # extra EM starts seeded on the densest clumps of the (pmRA, pmDE, Plx) window ('converged' mode). Random k-means starts often miss a
                             # tight cluster in a rich field: UPK 66 gave 69 or 481 members depending on the row order, although the 69-star solution is better by ~250 in ln L
DENSE_NEIGHBOURS = 15        # stars that define a clump: local density = 1 / (distance to the 15th neighbour), standardised units
DENSE_SEPARATION = 4.0       # the next clump must lie > this x that distance away (else the same clump would be used twice)
OPTIMIZER = 'converged'          # 'colab' = sklearn defaults tol=1e-3, max_iter=100 (reproduces the Colab script) ; 'converged' = GMM_TOL / GMM_MAX_ITER below
GMM_TOL = 1e-6               # 'converged' mode: EM convergence tol on mean log-lik. sklearn default 1e-3 stops EM early on overlapping components
GMM_MAX_ITER = 1000          # sklearn default 100 often ends unconverged (ConvergenceWarning)
RANDOM_STATE = 42
PLX_ZP = 0.0                 # parallax zero-point (mas); distance = 1000/(Plx - PLX_ZP). DR3 global ~ -0.017
MIN_STARS_PER_COMPONENT = 10
MIN_COMPONENT_STARS = 5      # a K whose fitted component holds fewer stars is a collapsed (singular) likelihood spike -> excluded from BIC choice
REQUIRED_COLUMNS = [COL[k] for k in ('plx', 'e_plx', 'pmra', 'pmde', 'e_pmra', 'e_pmde',
                                     'gmag', 'color', 'ruwe', 'gofal', 'nper')]
COMPLETE_FRAC = 0.9          # completeness: retained fraction (quality-cut survivors / raw window stars) that still counts as "complete"
G_BINS = (6.0, 20.0, 0.5)    # (G_min, G_max, step) in mag for the completeness curve
G_BIN_MIN_RAW = 5            # a G bin with fewer raw stars than this is too noisy to judge -> treated as not complete
G_LIM_RULE = 'contiguous'    # 'contiguous': G_lim = faintest bin reached before the fraction first drops below COMPLETE_FRAC (robust to a noisy faint tail)
                             # 'faintest'  : G_lim = faintest bin anywhere with fraction >= COMPLETE_FRAC
COMPLETE_PREFILTER = True    # measure completeness on raw stars that are PM/parallax-compatible with the cluster (else on every window star)
WINDOW_LOSS_WARN = 0.10      # distance window: warn when this share of the cluster-like stars lies outside it
WINDOW_CONTROLS = 8          # chance matches (field stars that look like members) are counted at this many places around the cluster in proper motion and subtracted
WINDOW_CONTROL_SHIFT = 8.0   # ... this many sigma away from it. Without this a rich field raises false alarms: HXHWL 13 'lost' 13 % in a 5 sigma window
WINDOW_MIN_LIKE = 10         # ... and only if at least this many cluster-like stars were found
WINDOW_HW_STEP = 10.0        # pc, a calculated half width is rounded up to this step
NOT_COMPACT_RATIO = 3.0      # members whose parallaxes scatter more than this x their median error AND more than NOT_COMPACT_PC along the line of sight
NOT_COMPACT_PC = 20.0        # (robust 1 sigma) are not one cluster: the mixture has picked field stars. The 25 DR4 clusters have ratios of 0.7 to 1.5
HALF_WIDTH_NSIG = 5.0        # calculated half width: the window reaches this many sigma of the member parallaxes (sigma = the larger of their robust scatter and
                             # their median error). Fake clusters with known members in 25 real DR4 fields: 1 / 2 / 3 sigma find 70 / 87 / 91 % of the
                             # members and make Gamma 0.61 / 0.21 / 0.05 flatter than 5 sigma does (the window loses the faint stars first: they have the
                             # largest parallax errors); 4 to 8 sigma give the same members and the same Gamma within 0.02, without more field stars
HALF_WIDTH_MAX_FRAC = 0.6    # ... but never more than this fraction of the parallax itself (a far cluster would get an endless window: 1/plx blows up)
HALF_WIDTH_N_NEAR = 200      # stars nearest in parallax to the typed distance: their median error sets the window of the first pass
HALF_WIDTH_PASS1_NSIG = 3.0  # ... at this many sigma (field stars have larger errors than the members, and a very wide window hides the cluster in a rich field)
HALF_WIDTH_PASS1_FRAC = 0.25 # ... and at least this fraction of the typed distance, because published distances can be off by 10-20 %
G_FRACTION_MODE = 'cumulative'   # 'cumulative': f(<G) = N_clean(<G)/N_raw(<G) (smooth, works for ~30-star clusters) | 'differential': per-bin ratio
COMPLETE_NORM = 'plateau'    # 'plateau': threshold = COMPLETE_FRAC x bright-end plateau (loss that is independent of magnitude -- RUWE / binaries -- does
                             #            not move the limit; only the magnitude-dependent drop does) | 'absolute': threshold = COMPLETE_FRAC as is
LOCAL_CHECK = True           # 'cumulative' mode: also stop at the first bin whose OWN retained fraction is below the threshold (the cumulative curve lags behind)
COMPLETE_NSIG = 2.0          # both checks: a fraction counts as too low only when it is below the threshold by more than this many binomial (counting) errors. 7 of 10
                             # stars kept is 0.70 +- 0.14, not a drop. Simulated clusters with a known limit: 2.0 gives the smallest scatter of Gamma (0 / 1 / 1.5 / 2.5 are worse)
LOCAL_MIN_RAW = 10           # ... judged once at least this many raw stars are available (sparser bins are pooled with the next one)
PLATEAU_MIN_RAW = 10         # a bin enters the plateau estimate only once this many raw stars lie brighter than it
PLATEAU_N_BINS = 6           # plateau = median fraction over the brightest this-many eligible bins
COMPLETE_PM_CHI2 = 11.83     # chi2 (2 dof) limit on the proper-motion offset, ~3 sigma
COMPLETE_PLX_NSIG = 3.0      # parallax offset limit in sigma
CLUSTER_RULE = 'smallest_det'    # which Gaussian is "the cluster": 'smallest_det' (tightest blob) | 'closest_to_literature' (needs LIT_PM + LIT_PLX)
LIT_PM = None                    # literature cluster proper motion (pmRA, pmDE) mas/yr, for CLUSTER_RULE='closest_to_literature'
LIT_PLX = None                   # literature cluster parallax (mas)
N_RESAMPLE = 100                 # PMemb Monte-Carlo draws within the Gaia astrometric errors
RESAMPLE_SEED = 42
HDBSCAN_MIN_CLUSTER_SIZE = 10    # smallest group HDBSCAN may call a cluster
HDBSCAN_MIN_SAMPLES = 5          # core-distance neighbours; the sklearn default (= min_cluster_size) returned 'all noise' on a clean 150-star cluster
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
# from starnest/gaia_release.py
# ====================================================================================================


class ReleaseMismatch(ValueError):
    """The requested release contradicts the columns of the file."""


def detect(columns) -> dict:
    """Return dict(schema='vizier'|'archive'|'unknown', release='DR3'|'DR4'|'unknown', dr4_only=[present DR4-only columns])."""
    cols = set(columns)
    viz = all(c in cols for c in VIZIER_MARKERS)
    arc = all(c in cols for c in ARCHIVE_MARKERS)
    dr4_only = [c for c in DR4_ONLY if c in cols]
    if viz and not arc:
        return dict(schema='vizier', release='DR4' if dr4_only else 'DR3', dr4_only=dr4_only)      # DR4 + internal names = a table StarNest saved (gaia_file.py, member CSV)
    if arc and not viz:
        return dict(schema='archive', release='DR4' if dr4_only else 'DR3', dr4_only=dr4_only)
    return dict(schema='unknown', release='unknown', dr4_only=dr4_only)


def _read_bytes(file_or_path) -> str:
    if hasattr(file_or_path, 'read'):
        if hasattr(file_or_path, 'seek'):
            file_or_path.seek(0)
        raw = file_or_path.read()
    else:
        with open(file_or_path, 'rb') as f:
            raw = f.read()
    return raw if isinstance(raw, str) else raw.decode(ENCODING)


def first_table(text: str):
    """Cut a multi-table export at the first table break. Returns (text of the first table, number of data-like lines dropped)."""
    lead = 0                                            # leading '#' / blank lines are a header comment, not a table break
    while lead < len(text) and text[lead] in '#\r\n':
        nl = text.find('\n', lead)
        lead = len(text) if nl < 0 else nl + 1
    text = text[lead:]
    m = TABLE_BREAK.search(text)
    if m is None:
        return text, 0
    rest = text[m.start():]
    dropped = sum(1 for ln in rest.splitlines() if ln.strip(', \r\t') and not ln.startswith('#'))
    return text[:m.start()], dropped


def _norm_release(release) -> str:
    r = str(release or 'auto').strip().upper()
    if r in ('', 'AUTO'):
        return 'AUTO'
    if r not in RELEASES:
        raise ReleaseMismatch(f"release must be 'auto', 'DR3' or 'DR4' (got {release!r})")
    return r


def _bool_to_float(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(float)
    return s.map(lambda v: {'true': 1.0, 'false': 0.0}.get(str(v).strip().lower(), float('nan')))


def adapt(df: pd.DataFrame, release='auto'):
    """Map a raw DataFrame (as read from CSV, nothing coerced yet) to internal names. Returns (df, info). Raises ReleaseMismatch."""
    want = _norm_release(release)
    d = detect(df.columns)
    warnings = []
    if want == 'DR3' and d['dr4_only']:
        raise ReleaseMismatch(f"release forced to DR3 but the file has DR4-only columns {d['dr4_only']}")
    if want == 'DR4' and d['schema'] == 'vizier' and not d['dr4_only']:
        raise ReleaseMismatch('release forced to DR4 but the file uses VizieR DR3 column names (Plx, pmRA, RUWE, ...)')
    if want != 'AUTO' and d['schema'] == 'unknown':
        warnings.append(f'column names match neither VizieR nor Gaia Archive schema; forced release {want} cannot be checked')
    release_used = want if want != 'AUTO' else d['release']
    info = dict(release=release_used, release_detected=d['release'], release_requested=want.lower() if want != 'AUTO' else 'auto',
                schema=d['schema'], epoch=EPOCH.get(release_used), columns_renamed=0, columns_dropped=[], target=None,
                parallax_correction='none', warnings=warnings)
    if d['schema'] != 'archive':
        flags = [c for c in BOOL_COLUMNS if c in df.columns and df[c].dtype == object]      # true / false as text in a saved DR4 table
        return (df.assign(**{c: _bool_to_float(df[c]) for c in flags}) if flags else df), info
    if release_used == 'DR4' and d['release'] == 'DR3':
        warnings.append('release forced to DR4 but none of the DR4-only columns (tentative_parallax_bias, unreliable_*, *_origin) are present')
    out = df.copy()
    tcols = [c for c in out.columns if c.startswith(TARGET_PREFIX) or c in TARGET_EXTRA]
    if tcols:
        first = out.iloc[0] if len(out) else {}
        info['target'] = {TARGET_INFO[c]: (first[c].item() if hasattr(first[c], 'item') else first[c]) for c in TARGET_INFO if c in out.columns and len(out)}
        out = out.drop(columns=tcols)
        info['columns_dropped'] = tcols
    for c in BOOL_COLUMNS:
        if c in out.columns:
            out[c] = _bool_to_float(out[c])
    ren = {a: b for a, b in ARCHIVE_TO_INTERNAL.items() if a in out.columns and b not in out.columns}
    out = out.rename(columns=ren)
    info['columns_renamed'] = len(ren)
    return out, info


def apply_parallax_correction(df: pd.DataFrame, info: dict, mode: str = 'auto'):
    """Per-star DR4 parallax correction. Plx_raw keeps the archive value; Plx = Plx_raw - tentative_parallax_bias where the bias is finite.
    TERMINOLOGY: parallax bias = Gaia's systematic parallax offset; distance = 1000/Plx, so an uncorrected -0.055 mas offset reads ~5 pc too far at 325 pc.
    WORKFLOW: 1) DR3 or mode 'none' -> untouched; 2) DR4 + bias column -> subtract per star (stars with NaN bias stay uncorrected and are counted);
    3) DR4 without the column -> untouched plus a warning;
    4) a table that already holds Plx_raw (saved by StarNest) is corrected already: nothing is subtracted again, mode 'none' puts Plx_raw back. info['parallax_correction'] / ['parallax_bias_median'] / ['n_parallax_corrected'] record what happened."""
    if mode not in PLX_CORRECTIONS:
        raise ValueError(f'plx_correction must be one of {PLX_CORRECTIONS} (got {mode!r})')
    info['parallax_correction_requested'] = mode
    saved = info.get('release') == 'DR4' and 'Plx_raw' in df.columns
    if info.get('release') != 'DR4' or mode == 'none':
        info['parallax_correction'] = 'none'
        return (df.assign(Plx=df['Plx_raw'].where(df['Plx_raw'].notna(), df['Plx'])) if saved else df), info
    if BIAS_COLUMN not in df.columns:
        info['parallax_correction'] = 'none'
        info['warnings'].append(DR4_PARALLAX_NOTE)
        return df, info
    out = df.copy()
    bias = out[BIAS_COLUMN]
    ok = bias.notna() & out['Plx'].notna()
    if not saved:
        out['Plx_raw'] = out['Plx']
        out.loc[ok, 'Plx'] = out.loc[ok, 'Plx_raw'] - bias[ok]
    info['parallax_correction'] = 'per_star_bias'
    info['n_parallax_corrected'] = int(ok.sum())
    info['n_parallax_uncorrected'] = int(out['Plx_raw'].notna().sum() - ok.sum())
    info['parallax_bias_median'] = float(bias[ok].median()) if ok.any() else None
    if info['n_parallax_uncorrected']:
        info['warnings'].append(f"{info['n_parallax_uncorrected']} stars have a parallax but no bias value and stay uncorrected")
    return out, info


def add_photometric_errors(df: pd.DataFrame):
    """Per-band magnitude errors from the archive's flux S/N (DR4 only; the columns are absent in the VizieR DR3 export, which stays unchanged).
    TERMINOLOGY: flux_over_error = S/N of the mean flux; sigma_mag = 2.5/ln(10) / S/N. Output columns e_Gmag, e_BPmag, e_RPmag (VizieR DR3 names).
    WORKFLOW: 1) for each band whose S/N column exists and whose e_* column does not, convert; 2) non-positive S/N -> NaN (no usable error)."""
    out = df
    for e_col, snr_col in PHOT_ERR_COLUMNS.items():
        if snr_col in df.columns and e_col not in df.columns:
            if out is df:
                out = df.copy()
            snr = df[snr_col].where(df[snr_col] > 0)
            out[e_col] = MAG_PER_SNR / snr
    return out


def apply_photometric_offset(df: pd.DataFrame, info: dict, mode: str = 'none'):
    """Optional DR4 -> DR3-equivalent photometric shift. OFF by default: since CMD 3.9 the isochrone itself is available in the DR4 passbands
    (extinction_isochrone.PHOTSYSTEMS['gaiaDR4'], chosen automatically), which is the preferred route. This shift is a measured empirical bridge, not a
    calibration; a shifted table is paired with the EDR3 isochrone, never with the DR4 one. Raw values stay in Gmag_raw / BPmag_raw / RPmag_raw.
    TERMINOLOGY: shift = median(DR4 - DR3) per band from a positional cross-match; DR4 stars are corrected by SUBTRACTING it so that they sit on the
    DR3 (EDR3-passband) scale the gaiaEDR3 isochrones use.
    WORKFLOW: 1) DR3 or mode 'none' -> untouched; 2) DR4: for stars with G < PHOT_OFFSET_G_MAX subtract the per-band shift; BP-RP recomputed by the same shift;
    3) record mode, shifts, G limit and the number of stars changed in info. Stars fainter than the limit are NOT shifted (their BP / RP differences drift)."""
    if mode not in PHOT_OFFSET_MODES:
        raise ValueError(f'phot_offset must be one of {PHOT_OFFSET_MODES} (got {mode!r})')
    info['photometric_offset_requested'] = mode
    info['photometric_offset'] = 'none'
    if info.get('release') != 'DR4' or mode == 'none':
        return df, info
    if 'Gmag_raw' in df.columns:                       # a saved table: the shift is already in its magnitudes
        info.update(photometric_offset='dr3_equivalent', photometric_offset_values=dict(PHOT_OFFSET_DR4_MINUS_DR3), photometric_offset_g_max=PHOT_OFFSET_G_MAX)
        return df, info
    out = df.copy()
    sel = out['Gmag'] < PHOT_OFFSET_G_MAX
    for col, shift in PHOT_OFFSET_DR4_MINUS_DR3.items():
        if col in out.columns:
            out[col + '_raw'] = out[col]
            out.loc[sel, col] = out.loc[sel, col] - shift
    if 'BP-RP' in out.columns:
        out['BP-RP_raw'] = out['BP-RP']
        out.loc[sel, 'BP-RP'] = out.loc[sel, 'BP-RP'] - (PHOT_OFFSET_DR4_MINUS_DR3['BPmag'] - PHOT_OFFSET_DR4_MINUS_DR3['RPmag'])
    info.update(photometric_offset='dr3_equivalent', photometric_offset_values=dict(PHOT_OFFSET_DR4_MINUS_DR3),
                photometric_offset_g_max=PHOT_OFFSET_G_MAX, n_photometry_shifted=int(sel.sum()))
    info['warnings'].append(f'DR4 photometry shifted to the DR3 scale for G < {PHOT_OFFSET_G_MAX} (empirical; see PHOT_OFFSET_DR4_MINUS_DR3)')
    return out, info


def completeness_check(df: pd.DataFrame) -> dict:
    """Is the file a complete cone? A query that hit a row cap (TOP n / archive limit) returns an arbitrary subset of the sky.
    TERMINOLOGY: row cap = the maximum rows a query returns; sector ratio = (stars in the emptiest of SECTOR_BINS azimuthal sectors) / (mean sector).
    WORKFLOW: 1) n_rows equal to a typical cap -> at_row_cap; 2) split the footprint around its bounding-box centre into sectors, compare counts;
    3) suspect = at_row_cap or sector ratio < SECTOR_MIN_RATIO. Reported only; nothing is dropped."""
    import numpy as np
    n = len(df)
    ra = df['RA_ICRS'] if 'RA_ICRS' in df.columns else df.get('ra')
    de = df['DE_ICRS'] if 'DE_ICRS' in df.columns else df.get('dec')
    out = dict(n_rows=n, at_row_cap=bool(n in ROW_CAPS), sector_min_ratio=None, suspect=False, reason=None)
    if ra is not None and de is not None and n >= SECTOR_MIN_ROWS:
        ok = ra.notna() & de.notna()
        ra, de = ra[ok], de[ok]
        if ra.max() - ra.min() > 180:                        # cone straddles RA = 0/360
            ra = ra.where(ra >= 180, ra + 360)
        cx, cy = (ra.min() + ra.max()) / 2, (de.min() + de.max()) / 2
        ang = np.degrees(np.arctan2(de - cy, (ra - cx) * np.cos(np.radians(cy)))) % 360
        cnt = np.histogram(ang, bins=SECTOR_BINS, range=(0, 360))[0]
        out['sector_min_ratio'] = float(cnt.min() / cnt.mean()) if cnt.mean() else None
    reasons = []
    if out['at_row_cap']:
        reasons.append(f'row count {n} equals a typical query limit')
    if out['sector_min_ratio'] is not None and out['sector_min_ratio'] < SECTOR_MIN_RATIO:
        reasons.append(f"azimuthal density uneven (emptiest sector {out['sector_min_ratio']:.2f} x the mean)")
    out['suspect'] = bool(reasons)
    out['reason'] = '; '.join(reasons) or None
    return out


def load_gaia_csv(file_or_path, release='auto', plx_correction='auto', phot_offset='none'):
    """Read a Gaia DR3/DR4 CSV (path or file-like). Returns (DataFrame with internal names and numeric columns, info dict).
    plx_correction: 'auto' (DR4 per-star bias when the column exists) | 'bias_column' | 'none'. DR3 is never corrected.
    phot_offset: 'none' (default) | 'dr3_equivalent' (DR4 only; see apply_photometric_offset)."""
    text, dropped = first_table(_read_bytes(file_or_path))
    raw = pd.read_csv(io.StringIO(text), low_memory=False)
    df, info = adapt(raw, release)
    keep = [c for c in DR4_TEXT_KEEP if c in df.columns]
    num = df.drop(columns=keep).apply(pd.to_numeric, errors='coerce').replace([float('inf'), float('-inf')], float('nan'))
    for c in keep:
        num[c] = df[c]
    df = num[[c for c in df.columns]]                  # original column order
    info['n_rows'] = len(df)
    info['lines_ignored_after_first_table'] = dropped
    df, info = apply_parallax_correction(df, info, plx_correction)
    df = add_photometric_errors(df)                    # DR4 only: e_Gmag / e_BPmag / e_RPmag from the flux S/N (raw, before any offset)
    df, info = apply_photometric_offset(df, info, phot_offset)
    info['completeness'] = completeness_check(df)
    if info['completeness']['suspect']:
        info['warnings'].append('INCOMPLETE FILE? ' + info['completeness']['reason'] + ': re-run the query without a row limit (async job) before trusting memberships')
    return df, info


# ====================================================================================================
# from starnest/gmm.py
# ====================================================================================================


@dataclass
class GMMResult:
    working: pd.DataFrame                  # distance-window stars incl. PMemb (NaN where features missing)
    members: pd.DataFrame
    non_members: pd.DataFrame
    k: int
    bic: dict = field(default_factory=dict)
    cluster_component: int = -1
    mss: float = float('nan')
    summary: dict = field(default_factory=dict)
    components: list = field(default_factory=list)   # per-component diagnostics for the chosen K
    k_table: list = field(default_factory=list)      # per-K robustness rows: k, bic, members, non_members, min_comp_stars
    model: object = None                             # fitted GaussianMixture of the chosen K (used by resample_pmemb)
    x_median: object = None                          # feature medians / stds used to standardise (pd.Series)
    x_std: object = None
    cutoff: float = CUTOFF_gmm
    features: list = field(default_factory=lambda: list(FEATURES))


def validate_columns(df: pd.DataFrame, required=REQUIRED_COLUMNS) -> list:
    """Return list of missing required columns ([] = OK). Call before anything else on uploads."""
    return [c for c in required if c not in df.columns]


def quality_for(release: str | None) -> dict:
    """Quality preset for a release ('DR3' or 'DR4'; anything else -> DR3). Returns a copy so callers can override single keys."""
    return dict(QUALITY_BY_RELEASE.get(str(release or 'DR3').upper(), QUALITY_BY_RELEASE['DR3']))


def apply_quality_cuts(df: pd.DataFrame, quality: dict = QUALITY) -> pd.DataFrame:
    """RUWE<, e_pm<, Plx/e_Plx>, gofAL<, Nper> cuts (NaN rows are dropped, as in the original). If quality['DROP_UNRELIABLE'] and the file has
    an unreliable_astrometry column, flagged stars (== 1) are dropped too (DR4)."""
    miss = validate_columns(df)
    if miss:
        raise ValueError(f'Missing required columns: {miss}')
    c = COL
    keep = ((df[c['ruwe']] < quality['RUWE_MAX'])
            & (df[c['e_pmra']] < quality.get('E_PMRA_MAX', quality['E_PM_MAX']))
            & (df[c['plx']] / df[c['e_plx']] > quality['PLX_SNR_MIN'])
            & (df[c['e_pmde']] < quality.get('E_PMDE_MAX', quality['E_PM_MAX']))
            & (df[c['gofal']] < quality['GOFAL_MAX'])
            & (df[c['nper']] > quality['NPER_MIN']))
    unv = None
    if quality.get('KEEP_UNVETTED'):
        # unvetted = no quality solution (RUWE missing or Nper == 0): only the error and parallax-S/N cuts can still be applied
        unv = df[c['ruwe']].isna() | (df[c['nper']] == 0)
        loose = ((df[c['e_pmra']] < quality.get('E_PMRA_MAX', quality['E_PM_MAX']))
                 & (df[c['plx']] / df[c['e_plx']] > quality['PLX_SNR_MIN'])
                 & (df[c['e_pmde']] < quality.get('E_PMDE_MAX', quality['E_PM_MAX'])))
        keep = keep | (unv & loose)
    if quality.get('DROP_UNRELIABLE') and 'unreliable_astrometry' in df.columns:
        keep &= ~(df['unreliable_astrometry'] == 1)
    out = df.loc[keep].copy()
    if unv is not None:
        out['Quality_flag'] = np.where(unv.loc[out.index], 'unvetted', 'ok')
    return out


def _standardise(X: pd.DataFrame) -> pd.DataFrame:
    """(x - median)/std per column, as in the original."""
    sd = X.std(ddof=0).replace(0, np.nan)
    if sd.isna().any():
        raise ValueError('Zero variance in a GMM feature column.')
    return (X - X.median()) / sd


def _mss(members, non_members, features, eps=1e-7) -> float:
    if len(members) < 2 or len(non_members) < 2:
        return 0.0
    m = []
    for f in features:
        sm, sn = np.std(members[f]), np.std(non_members[f])
        m.append((sn - sm) / max(sm, sn, eps))
    return float(np.mean(m))


def distance_window(df: pd.DataFrame, distance_lit_pc: float = DIST_LIT_PC, half_width_pc: float = HALF_WIDTH_PC,
                    plx_zp: float = PLX_ZP) -> pd.DataFrame:
    """Stars whose parallax distance lies within the literature window.
    TERMINOLOGY: distance_pc = 1000/(Plx - plx_zp) [pc, Plx in mas]; window = |distance_pc - distance_lit_pc| < half_width_pc.
    WORKFLOW: 1) drop stars with Plx - zp <= 0 (no finite distance); 2) compute distance_pc; 3) keep stars inside the window.
    Shared by run_gmm and completeness_curve so both count exactly the same stars."""
    plx = COL['plx']
    d = df.loc[(df[plx] - plx_zp) > 0].copy()
    d['distance_pc'] = 1000.0 / (d[plx] - plx_zp)
    return d.loc[(d['distance_pc'] - distance_lit_pc).abs() < half_width_pc].copy()


def cluster_compatible(raw_window: pd.DataFrame, members: pd.DataFrame, chi2_pm: float | None = None,
                       nsig_plx: float | None = None, pm_shift=(0.0, 0.0)) -> pd.DataFrame:
    """Raw window stars whose astrometry is consistent with the cluster, judged WITH their own errors.
    TERMINOLOGY: mu_c, sigma_c = median and std of the member pmRA / pmDE / Plx (the intrinsic cluster spread); e = a star's Gaia error;
    chi2_pm = sum over (pmRA, pmDE) of (pm - mu_c)^2 / (sigma_c^2 + e_pm^2) (2 dof); dPlx = |Plx - mu_c| / sqrt(sigma_c^2 + e_Plx^2).
    Why: the plain distance window is ~80 % field stars, whose own cut failures (RUWE, gofAL) say nothing about how completely the CLUSTER
    survives. Inflating sigma by the star's own error keeps noisy cluster members in the denominator instead of silently dropping them.
    WORKFLOW: 1) member medians and stds; 2) per raw star compute chi2_pm and dPlx; 3) keep chi2_pm < limit and dPlx < nsig.
    Stars with a missing proper motion (2-parameter solutions) cannot be tested and are left out -> faint-end fraction is mildly optimistic."""
    chi2_pm = COMPLETE_PM_CHI2 if chi2_pm is None else chi2_pm
    nsig_plx = COMPLETE_PLX_NSIG if nsig_plx is None else nsig_plx
    c = COL
    mu = {k: float(members[c[k]].median()) for k in ('pmra', 'pmde', 'plx')}
    sd = {k: float(members[c[k]].std(ddof=0)) for k in ('pmra', 'pmde', 'plx')}
    def e(col):                                       # missing error -> 0 (star then has to match on the intrinsic spread alone)
        return raw_window[col].fillna(0.0) if col in raw_window else 0.0
    mu['pmra'], mu['pmde'] = mu['pmra'] + pm_shift[0], mu['pmde'] + pm_shift[1]              # (0, 0) = the cluster; other places count chance matches
    chi2 = ((raw_window[c['pmra']] - mu['pmra']) ** 2 / (sd['pmra'] ** 2 + e(c['e_pmra']) ** 2)
            + (raw_window[c['pmde']] - mu['pmde']) ** 2 / (sd['pmde'] ** 2 + e(c['e_pmde']) ** 2))
    dplx = (raw_window[c['plx']] - mu['plx']).abs() / np.sqrt(sd['plx'] ** 2 + e(c['e_plx']) ** 2)
    return raw_window.loc[(chi2 < chi2_pm) & (dplx < nsig_plx)].copy()


def half_width_rule(plx, e_plx, distance_lit_pc: float, nsig: float | None = None) -> dict:
    """Half width (pc) that holds a cluster with these member parallaxes (zero-point already subtracted).
    TERMINOLOGY: scatter = 1.4826 x MAD of the parallaxes (robust sigma); error = median parallax error; sigma = the larger of the two;
    edges = median parallax -+ nsig x sigma turned into distances. The far edge lies further away in pc than the near one because d = 1000 / Plx.
    WORKFLOW: 1) median, scatter, error; 2) edges in mas; 3) edges in pc; 4) the edge farthest from the TYPED distance, rounded up to WINDOW_HW_STEP."""
    nsig = HALF_WIDTH_NSIG if nsig is None else nsig
    x = np.asarray(plx, float)
    ok = np.isfinite(x) & (x > 0)
    x, e = x[ok], np.asarray(e_plx, float)[ok]
    p0 = float(np.median(x))
    scatter = 1.4826 * float(np.median(np.abs(x - p0)))
    error = float(np.nanmedian(e)) if np.isfinite(e).any() else 0.0
    sigma = max(scatter, error)
    depth = 1000.0 * float(np.sqrt(max(0.0, scatter ** 2 - error ** 2))) / p0 ** 2           # pc along the line of sight, errors taken out
    w = min(nsig * sigma, HALF_WIDTH_MAX_FRAC * p0)
    near, far = 1000.0 / (p0 + w), 1000.0 / (p0 - w)
    edge = max(far - distance_lit_pc, distance_lit_pc - near)
    return dict(half_width=float(np.ceil(edge / WINDOW_HW_STEP) * WINDOW_HW_STEP), nsig=float(nsig), sigma_plx=sigma, scatter_plx=scatter, error_plx=error,
                uses='scatter' if scatter > error else 'error', median_distance=1000.0 / p0, near_pc=near, far_pc=far, n=int(len(x)),
                depth_pc=depth, compact=bool(not (scatter > NOT_COMPACT_RATIO * error and depth > NOT_COMPACT_PC)))


def auto_half_width(clean: pd.DataFrame, distance_lit_pc: float, plx_zp: float = PLX_ZP, nsig: float | None = None, **gmm_kw) -> dict:
    """Half width calculated from the file when the user gives only the distance.
    TERMINOLOGY: pass 1 = a first GMM that is used ONLY to measure the parallax scatter and error of the cluster stars.
    WORKFLOW: 1) median parallax error of the quality-cut stars nearest to the typed distance -> starting window (half_width_rule, at least
    HALF_WIDTH_PASS1_FRAC of the distance); 2) pass 1 in that window;
    3) half_width_rule on the pass-1 members -> the half width to use. If pass 1 finds no compact group the starting window is returned (basis 'field').
    No colour, magnitude, isochrone or mass enters, so the window cannot be tuned to a nicer CMD or mass function."""
    plx, err = clean[COL['plx']] - plx_zp, clean[COL['e_plx']]
    p0 = 1000.0 / distance_lit_pc
    near = err[(plx - p0).abs().nsmallest(HALF_WIDTH_N_NEAR).index]
    start = half_width_rule(np.full(len(near), p0), near, distance_lit_pc, HALF_WIDTH_PASS1_NSIG)
    start['half_width'] = max(start['half_width'], float(np.ceil(HALF_WIDTH_PASS1_FRAC * distance_lit_pc / WINDOW_HW_STEP) * WINDOW_HW_STEP))
    out = dict(start, basis='field', pass1_half_width=start['half_width'], n_pass1=0)
    try:
        m = run_gmm(clean, distance_lit_pc, start['half_width'], plx_zp=plx_zp, **gmm_kw).members
    except ValueError:                                       # too few stars or no stable fit: keep the starting window, the main run reports the problem
        return out
    if len(m) < WINDOW_MIN_LIKE:
        return out
    r = half_width_rule(m[COL['plx']] - plx_zp, m[COL['e_plx']], distance_lit_pc, nsig)
    if not r['compact']:                                     # field stars, not a cluster: their spread says nothing about the cluster
        return out
    return dict(r, basis='members', pass1_half_width=start['half_width'], n_pass1=int(len(m)))


def window_check(clean: pd.DataFrame, members: pd.DataFrame, distance_lit_pc: float, half_width_pc: float, plx_zp: float = PLX_ZP) -> dict:
    """Did the typed distance window cut the cluster? (A wrong distance still returns a member list that looks fine.)
    TERMINOLOGY: cluster-like stars = quality-cut stars ANYWHERE along the line of sight whose proper motion and parallax agree with the members within
    their own errors (cluster_compatible); chance matches = field stars that pass the same test at WINDOW_CONTROLS places around the cluster in proper motion;
    lost_frac = share of the cluster-like stars outside the window, chance matches subtracted. A window that holds the whole cluster gives about 0; one that
    cuts it gives about the share of members lost, because the stars just beyond the edge still match the members within their parallax errors.
    WORKFLOW: 1) are the members one compact group (half_width_rule)? 2) cluster-like stars over all distances minus chance matches; 3) lost_frac;
    4) message + suggested window (half_width_rule on these stars) if lost_frac >= WINDOW_LOSS_WARN, or if the typed distance lies outside that window."""
    out = dict(lost_frac=None, n_like=0, n_field=None, suggest_distance=None, suggest_half_width=None, message=None)
    if len(members) < 5:
        return out
    c = COL
    own = half_width_rule(members[c['plx']] - plx_zp, members[c['e_plx']], distance_lit_pc)
    if not own['compact']:
        out['message'] = (f'These {len(members)} stars are not one compact group: their parallaxes scatter {own["scatter_plx"] / max(own["error_plx"], 1e-9):.0f} times more than their errors '
                          f'(about {own["depth_pc"]:.0f} pc in depth), so they are probably field stars. Check the distance, or choose the rule "Closest to literature" and give the proper motion and parallax of the cluster.')
        return out

    def count(shift=(0.0, 0.0)):
        x = cluster_compatible(clean, members, pm_shift=shift)
        x = x[(x[c['plx']] - plx_zp) > 0]
        return x, int(((1000.0 / (x[c['plx']] - plx_zp) - distance_lit_pc).abs() >= half_width_pc).sum())
    like, n_out = count()
    if len(like) < WINDOW_MIN_LIKE:
        return out
    size = [WINDOW_CONTROL_SHIFT * float(np.hypot(members[c[k]].std(ddof=0), members[c[e]].median())) for k, e in (('pmra', 'e_pmra'), ('pmde', 'e_pmde'))]
    ctrl = [count((size[0] * np.cos(t), size[1] * np.sin(t))) for t in 2 * np.pi * np.arange(WINDOW_CONTROLS) / WINDOW_CONTROLS]
    f_all, f_out = float(np.mean([len(x) for x, _ in ctrl])), float(np.mean([o for _, o in ctrl]))
    lost = min(1.0, max(0.0, n_out - f_out) / max(1.0, len(like) - f_all))
    out.update(lost_frac=round(lost, 4), n_like=int(len(like)), n_field=round(f_all, 1))
    x, e = (like[c['plx']] - plx_zp).to_numpy(float), like[c['e_plx']].to_numpy(float)
    r = half_width_rule(np.full(len(x), np.median(x)), e, 1000.0 / float(np.median(x)))
    for _ in range(5):                                       # leave out chance matches far from the cluster before measuring its distance and spread
        ok = np.abs(x - 1000.0 / r['median_distance']) < HALF_WIDTH_NSIG * r['sigma_plx']
        r = half_width_rule(x[ok], e[ok], 1000.0 / float(np.median(x[ok])))
    d0, hw = r['median_distance'], r['half_width']
    if lost >= WINDOW_LOSS_WARN:
        out['message'] = (f'About {100 * lost:.0f} % of the stars that share the motion and parallax of these members lie outside your window ({distance_lit_pc:g} \u00b1 {half_width_pc:g} pc). '
                          f'These stars centre on {d0:.0f} pc. Check the distance of this cluster; {d0:.0f} \u00b1 {hw:g} pc would hold them.')
    elif abs(distance_lit_pc - d0) > hw:                     # a wide window can hold a cluster that is not at the typed distance: is it the right cluster?
        out['message'] = (f'The stars found centre on {d0:.0f} pc ({r["near_pc"]:.0f} to {r["far_pc"]:.0f} pc), but you typed {distance_lit_pc:g} pc. '
                          f'Check the distance, or whether this is the cluster you want; {d0:.0f} \u00b1 {hw:g} pc would hold these stars.')
    if out['message']:
        out.update(suggest_distance=round(d0), suggest_half_width=hw)
    return out


def completeness_curve(raw_window: pd.DataFrame, clean_window: pd.DataFrame, bins=G_BINS, frac: float | None = None,
                       rule: str | None = None, min_raw: int | None = None, mode: str | None = None, norm: str | None = None) -> dict:
    """Measured sample completeness vs apparent G (replaces the assumed logistic curve).
    A fraction k/n has a counting error sqrt(f (1 - f) / n): a bin ends the walk only when f + COMPLETE_NSIG x error is still below the threshold.
    TERMINOLOGY: raw_window = window stars BEFORE the Gaia quality cuts; clean_window = the same stars AFTER; f(G) = N_clean/N_raw
    ('cumulative' mode counts everything brighter than G, 'differential' mode counts one bin); plateau = bright-end value of f;
    threshold = frac (norm 'absolute') or frac x plateau (norm 'plateau'); G_lim = faintest G before f first falls below the threshold.
    Faint stars fail the RUWE / e_pm / Plx-SNR / Nper cuts first, so f falls with G: the cuts, not the detector, set the usable depth.
    NOTE: this measures completeness of the QUALITY-SELECTED sample relative to what Gaia lists; it cannot see stars Gaia itself missed.
    WORKFLOW: 1) histogram both samples in G bins; 2) cumulate if requested; 3) f = clean/raw (NaN where raw < min_raw); 4) plateau from
    the brightest eligible bins; 5) G_lim by `rule` ('contiguous' walks bright -> faint and stops at the first failing bin);
    6) return the curve table, G_lim, threshold and plateau."""
    frac, rule, min_raw = (COMPLETE_FRAC if frac is None else frac, G_LIM_RULE if rule is None else rule,
                           G_BIN_MIN_RAW if min_raw is None else min_raw)       # config read at call time so edits take effect
    mode, norm = G_FRACTION_MODE if mode is None else mode, COMPLETE_NORM if norm is None else norm
    g = COL['gmag']
    lo, hi, step = bins
    edges = np.arange(lo, hi + step / 2, step)
    n_raw, _ = np.histogram(raw_window[g].dropna(), bins=edges)
    n_cln, _ = np.histogram(clean_window[g].dropna(), bins=edges)
    d_raw, d_cln = n_raw.copy(), n_cln.copy()               # per-bin counts, kept for the local check
    if mode == 'cumulative':
        n_raw, n_cln = np.cumsum(n_raw), np.cumsum(n_cln)
        ctr = edges[1:]                                     # a cumulative bin is labelled by its faint edge ("brighter than G")
    else:
        ctr = edges[:-1] + step / 2
    has = n_raw >= min_raw
    with np.errstate(invalid='ignore', divide='ignore'):
        f = np.where(has, n_cln / np.where(n_raw > 0, n_raw, 1), np.nan)
    curve = pd.DataFrame({'Gmag': ctr, 'n_raw': n_raw, 'n_clean': n_cln, 'fraction': f})
    plateau = np.nan
    if norm == 'plateau':
        elig = np.where(n_raw >= PLATEAU_MIN_RAW)[0][:PLATEAU_N_BINS]
        plateau = float(np.nanmedian(f[elig])) if len(elig) else np.nan
    thr = frac * plateau if norm == 'plateau' and np.isfinite(plateau) else frac
    ok = np.isfinite(f) & (f >= thr)
    low = lambda k, n: k / n + COMPLETE_NSIG * np.sqrt(max(k / n * (1 - k / n), 1e-9) / n) < thr          # significantly below the threshold
    if rule == 'faintest':
        g_lim = float(ctr[ok].max()) if ok.any() else np.nan
    else:                                                   # contiguous from the bright end, ignoring bins with too few stars
        g_lim = np.nan
        p_raw = p_cln = 0
        for i in range(len(ctr)):
            if not has[i] or (norm == 'plateau' and n_raw[i] < PLATEAU_MIN_RAW):     # bins too sparse to define the plateau cannot judge against it
                continue
            if low(n_cln[i], n_raw[i]):
                break
            if LOCAL_CHECK and mode == 'cumulative':          # this bin alone (pooled with sparse neighbours) must be complete too, within its counting error
                p_raw, p_cln = p_raw + d_raw[i], p_cln + d_cln[i]
                if p_raw >= LOCAL_MIN_RAW:
                    if low(p_cln, p_raw):
                        break
                    p_raw = p_cln = 0
            g_lim = float(ctr[i])
    return dict(curve=curve, g_lim=g_lim, frac=frac, threshold=float(thr), plateau=plateau, rule=rule, mode=mode, norm=norm,
                n_raw=int(n_raw[-1]), n_clean=int(n_cln[-1]))


def _cluster_component(g: GaussianMixture, x_med: pd.Series, x_sd: pd.Series, rule: str, lit_pm, lit_plx, features) -> int:
    """Index of the Gaussian that is "the cluster".
    TERMINOLOGY: smallest_det = component whose covariance has the smallest determinant (the tightest blob in PM + parallax);
    closest_to_literature = component whose MEAN is nearest the literature (pmRA, pmDE, Plx), in standardised units (each axis divided by the
    sample std so a mas/yr and a mas are comparable).
    Why a second rule: with K > 2 a tight FIELD sub-structure can beat the real cluster on determinant; anchoring on a published
    PM + parallax removes that ambiguity (at the price of trusting the literature value).
    WORKFLOW: 1) smallest_det -> argmin det; 2) closest_to_literature -> standardise the literature point with the sample median / std,
    take the nearest component mean."""
    if rule == 'smallest_det':
        return int(np.argmin([np.linalg.det(s) for s in g.covariances_]))
    if rule != 'closest_to_literature':
        raise ValueError(f"cluster_rule must be 'smallest_det' or 'closest_to_literature', got {rule!r}")
    if lit_pm is None or lit_plx is None:
        raise ValueError("cluster_rule='closest_to_literature' needs lit_pm=(pmRA, pmDE) and lit_plx.")
    point = {COL['pmra']: lit_pm[0], COL['pmde']: lit_pm[1], COL['plx']: lit_plx}
    try:
        lit = np.array([(point[f] - x_med[f]) / x_sd[f] for f in features], float)
    except KeyError as e:
        raise ValueError(f'closest_to_literature needs features among pmRA, pmDE, Plx; missing {e}')
    return int(np.argmin(np.linalg.norm(g.means_ - lit, axis=1)))


def resample_pmemb(res: GMMResult, n_resample: int | None = None, seed: int | None = None) -> pd.DataFrame:
    """Per-star membership uncertainty from the Gaia astrometric errors.
    TERMINOLOGY: each draw perturbs (pmRA, pmDE, Plx) by N(0, e_pmRA), N(0, e_pmDE), N(0, e_Plx) (errors treated as independent: the
    VizieR table has no correlation columns, so this slightly UNDER-states the scatter); PMemb_mean / PMemb_std = mean and std of the
    cluster posterior over the draws; PMemb_frac_member = fraction of draws with PMemb >= cutoff.
    WORKFLOW: 1) standardise with the ORIGINAL median/std; 2) draw n_resample noisy copies; 3) evaluate the already-fitted mixture's
    posterior for the cluster component (no refit: this isolates the astrometric error from the fit variance); 4) summarise per star.
    A star with PMemb ~0.55 but frac_member ~0.5 is a coin flip, not a member."""
    n_resample = N_RESAMPLE if n_resample is None else n_resample
    rng = np.random.default_rng(RESAMPLE_SEED if seed is None else seed)
    if res.model is None:
        raise ValueError('GMMResult carries no fitted model (was it produced by an older run_gmm?).')
    c, feats = COL, res.features
    err_col = {c['pmra']: c['e_pmra'], c['pmde']: c['e_pmde'], c['plx']: c['e_plx']}
    w = res.working.dropna(subset=feats)
    X = w[feats].to_numpy(float)
    E = np.column_stack([w[err_col[f]].fillna(0.0).to_numpy(float) for f in feats])
    draws = X[None, :, :] + rng.normal(size=(n_resample,) + X.shape) * E[None, :, :]
    Z = (draws - res.x_median[feats].to_numpy(float)) / res.x_std[feats].to_numpy(float)
    post = res.model.predict_proba(pd.DataFrame(Z.reshape(-1, X.shape[1]), columns=feats))[:, res.cluster_component].reshape(n_resample, -1)
    return pd.DataFrame({'PMemb_mean': post.mean(0), 'PMemb_std': post.std(0, ddof=1),
                         'PMemb_frac_member': (post >= res.cutoff).mean(0)}, index=w.index)


def hdbscan_crosscheck(res: GMMResult, min_cluster_size: int | None = None, min_samples: int | None = None) -> dict:
    """Independent density-based membership to cross-check the GMM.
    TERMINOLOGY: HDBSCAN = hierarchical density clustering (no assumed Gaussian shape, no K); label -1 = noise; HDBSCAN_in_cluster = star lies
    in the HDBSCAN group that overlaps the GMM members most; jaccard = |A and B| / |A or B| between that group and the GMM members.
    WORKFLOW: 1) standardise the window features exactly as the GMM did; 2) run sklearn HDBSCAN; 3) choose the group sharing the most
    stars with the GMM members; 4) report the overlap. A low jaccard means the GMM and a shape-free method disagree about who the cluster is."""
    from sklearn.cluster import HDBSCAN
    mcs = HDBSCAN_MIN_CLUSTER_SIZE if min_cluster_size is None else min_cluster_size
    w = res.working.dropna(subset=res.features)
    Z = ((w[res.features] - res.x_median[res.features]) / res.x_std[res.features]).to_numpy(float)
    lab = HDBSCAN(min_cluster_size=mcs, min_samples=HDBSCAN_MIN_SAMPLES if min_samples is None else min_samples, copy=True).fit_predict(Z)
    is_gmm = (w['PMemb'] >= res.cutoff).to_numpy()
    groups = [g for g in np.unique(lab) if g >= 0]
    best, ov = -1, 0
    for g in groups:
        o = int(((lab == g) & is_gmm).sum())
        if o > ov:
            best, ov = g, o
    in_h = (lab == best) if best >= 0 else np.zeros(len(lab), bool)
    union = int((in_h | is_gmm).sum())
    out = pd.DataFrame({'HDBSCAN_label': lab, 'HDBSCAN_in_cluster': in_h}, index=w.index)
    stats = dict(n_groups=len(groups), n_hdbscan=int(in_h.sum()), n_gmm=int(is_gmm.sum()), n_both=int((in_h & is_gmm).sum()),
                 jaccard=(float((in_h & is_gmm).sum() / union) if union else float('nan')), min_cluster_size=mcs)
    return dict(table=out, stats=stats)


def _dense_cores(Z: np.ndarray, n_cores: int | None = None) -> list:
    """Index arrays of the densest, mutually separated clumps of the standardised window (candidate cluster cores).
    WORKFLOW: 1) distance of every star to its DENSE_NEIGHBOURS-th neighbour; 2) smallest distance = densest clump; 3) blank its surroundings, repeat."""
    n_cores = N_DENSE_STARTS if n_cores is None else n_cores
    if n_cores < 1 or len(Z) <= DENSE_NEIGHBOURS:
        return []
    dist, idx = NearestNeighbors(n_neighbors=DENSE_NEIGHBOURS).fit(Z).kneighbors(Z)
    r_m, used, cores = dist[:, -1], np.zeros(len(Z), bool), []
    for i in np.argsort(r_m, kind='stable'):
        if used[i]:
            continue
        cores.append(idx[i])
        if len(cores) == n_cores:
            break
        used |= np.linalg.norm(Z - Z[i], axis=1) < DENSE_SEPARATION * r_m[i]
    return cores


def _core_start(Z: np.ndarray, k: int, core: np.ndarray, rng) -> dict:
    """First guess for EM: component 0 = one dense clump, the other k - 1 = k-means groups of the remaining stars. Only a start: EM and the likelihood decide."""
    lab = np.zeros(len(Z), int)
    rest = np.setdiff1d(np.arange(len(Z)), core)
    lab[rest] = 1 + (KMeans(k - 1, n_init=1, random_state=rng.randint(2 ** 31 - 1)).fit_predict(Z[rest]) if k > 2 else 0)
    dim, whole = Z.shape[1], np.cov(Z.T)
    cov = [np.cov(Z[lab == j].T) if (lab == j).sum() > dim + 1 else whole for j in range(k)]
    return dict(weights_init=np.array([(lab == j).mean() for j in range(k)]), means_init=np.array([Z[lab == j].mean(axis=0) for j in range(k)]),
                precisions_init=np.array([np.linalg.inv(c + 1e-4 * np.eye(dim)) for c in cov]))


def _fit_k(Z: pd.DataFrame, k: int, tol: float, max_iter: int, random_state: int, cores: list):
    """Best NON-DEGENERATE fit of a k-component mixture over N_INIT random + len(cores) dense-clump starts -> (model, n_starts, n_valid).
    Every start is judged on its own: one start that collapses onto < MIN_COMPONENT_STARS stars has a huge likelihood and used to hide the good
    starts of the same K. model = the collapsed one only when no start is valid (the caller then skips this K)."""
    rng = np.random.RandomState(random_state)
    best = spike = None
    n_valid = 0
    for init in [None] * N_INIT + (list(cores) if k > 1 else []):
        kw = {} if init is None else _core_start(Z.to_numpy(), k, init, rng)
        g = GaussianMixture(n_components=k, covariance_type='full', n_init=1, tol=tol, max_iter=max_iter, random_state=rng, **kw).fit(Z)
        if g.weights_.min() * len(Z) < MIN_COMPONENT_STARS:
            spike = g if spike is None or g.lower_bound_ > spike.lower_bound_ else spike
            continue
        n_valid += 1
        best = g if best is None or g.lower_bound_ > best.lower_bound_ else best
    return (best if best is not None else spike), N_INIT + (len(cores) if k > 1 else 0), n_valid


def run_gmm(df_clean: pd.DataFrame, distance_lit_pc: float = DIST_LIT_PC, half_width_pc: float = HALF_WIDTH_PC,
            cutoff: float = CUTOFF_gmm, k: int | None = K_DEFAULT, k_range=K_RANGE, features=FEATURES,
            plx_zp: float = PLX_ZP, random_state: int = RANDOM_STATE, optimizer: str = OPTIMIZER,
            cluster_rule: str = CLUSTER_RULE, lit_pm=LIT_PM, lit_plx=LIT_PLX) -> GMMResult:
    """Distance window -> standardise -> GMM (K by BIC unless k given) -> cluster component by `cluster_rule` (default: tightest, smallest det)."""
    plx = COL['plx']
    wd = distance_window(df_clean, distance_lit_pc, half_width_pc, plx_zp)
    X = wd[list(features)].dropna()
    k_lo, k_hi = (k, k) if k is not None else k_range
    if len(X) < MIN_STARS_PER_COMPONENT * k_hi:
        px = df_clean[plx] - plx_zp
        lo, hi = np.percentile(1000.0 / px[px > 0], [5, 95]) if (px > 0).any() else (np.nan, np.nan)
        raise ValueError(f'Only {len(X)} stars in distance window ({distance_lit_pc:g} \u00b1 {half_width_pc:g} pc); need >= {MIN_STARS_PER_COMPONENT * k_hi}. Check distance / half-width / quality cuts.'
                         + (f' Most stars of this file lie between {lo:.0f} and {hi:.0f} pc.' if np.isfinite(lo) else ''))
    Z = _standardise(X)
    x_med, x_sd = X.median(), X.std(ddof=0)
    pick = lambda g: _cluster_component(g, x_med, x_sd, cluster_rule, lit_pm, lit_plx, list(features))

    tol, max_iter = (GMM_TOL, GMM_MAX_ITER) if optimizer == 'converged' else (1e-3, 100)
    models, bic, k_table = {}, {}, []
    robust = optimizer == 'converged'                                       # 'colab' keeps the plain scikit-learn call of the original script
    Zs = Z.iloc[np.lexsort(Z.to_numpy().T)]                                 # fixed star order: the result cannot depend on the row order of the file
    cores = _dense_cores(Zs.to_numpy()) if robust else []
    for kk in range(k_lo, k_hi + 1):
        if robust:
            g, n_starts, n_valid = _fit_k(Zs, kk, tol, max_iter, random_state, cores)
        else:
            g = GaussianMixture(n_components=kk, covariance_type='full', n_init=N_INIT,
                                tol=tol, max_iter=max_iter, random_state=random_state).fit(Z)
            n_starts, n_valid = N_INIT, None                                # scikit-learn returns the best start only
        if g.weights_.min() * len(Z) < MIN_COMPONENT_STARS:      # degenerate: skip this K
            k_table.append(dict(k=kk, bic=None, members=None, non_members=None, min_comp_stars=int(round(g.weights_.min() * len(Z))), converged=bool(g.converged_), degenerate=True, n_starts=n_starts, n_valid=n_valid))
            continue
        models[kk], bic[kk] = g, float(g.bic(Z))
        pm_k = g.predict_proba(Z)[:, pick(g)]
        k_table.append(dict(k=kk, bic=bic[kk], members=int((pm_k >= cutoff).sum()), non_members=int((pm_k <= 1 - cutoff).sum()),
                            min_comp_stars=int(round(g.weights_.min() * len(Z))), converged=bool(g.converged_), degenerate=False, n_starts=n_starts, n_valid=n_valid))
    if not bic:
        raise ValueError(f'Every K in {k_lo}..{k_hi} gave a component with < {MIN_COMPONENT_STARS} stars '
                         f'({len(X)} stars in window). Widen half-width or relax quality cuts.')
    k_best = min(bic, key=bic.get)
    gmm = models[k_best]

    c_idx = pick(gmm)                                                      # tightest blob (or the one nearest the literature) = cluster
    wd['PMemb'] = np.nan
    wd.loc[X.index, 'PMemb'] = gmm.predict_proba(Z)[:, c_idx]
    wd['gmm_label'] = np.nan
    wd.loc[X.index, 'gmm_label'] = (wd.loc[X.index, 'PMemb'] >= cutoff).astype(int)

    members = wd.loc[wd['PMemb'] >= cutoff].copy()
    non_members = wd.loc[wd['PMemb'] <= (1 - cutoff)].copy()
    mss = _mss(members, non_members, list(features))

    summary = dict(
        n_input=len(df_clean), n_in_window=len(wd), n_fit=len(X), k=k_best, n_members=len(members),
        n_non_members=len(non_members), mss=mss,
        median_plx=float(members[plx].median()) if len(members) else float('nan'),
        median_pmRA=float(members[COL['pmra']].median()) if len(members) else float('nan'),
        median_pmDE=float(members[COL['pmde']].median()) if len(members) else float('nan'),
        distance_from_members_pc=float(1000.0 / (members[plx].median() - plx_zp)) if len(members) else float('nan'),
    )
    mu = gmm.means_ * X.std(ddof=0).values + X.median().values          # back to pmRA/pmDE/Plx units
    comps = [dict(k=i, weight=float(gmm.weights_[i]), n_hard=int((gmm.predict(Z) == i).sum()), det=float(np.linalg.det(gmm.covariances_[i])),
                  pmRA=float(mu[i][0]), pmDE=float(mu[i][1]), Plx=float(mu[i][2]),
                  sd_pmRA=float(np.sqrt(gmm.covariances_[i][0, 0]) * X.std(ddof=0).values[0]),
                  sd_pmDE=float(np.sqrt(gmm.covariances_[i][1, 1]) * X.std(ddof=0).values[1]),
                  sd_Plx=float(np.sqrt(gmm.covariances_[i][2, 2]) * X.std(ddof=0).values[2]), is_cluster=(i == c_idx))
             for i in range(k_best)]
    return GMMResult(wd, members, non_members, k_best, bic, c_idx, mss, summary, comps, k_table,
                     model=gmm, x_median=x_med, x_std=x_sd, cutoff=cutoff, features=list(features))


# ====================================================================================================
# from starnest/stars.py
# ====================================================================================================


def classify_star(mg: float, bprp0: float) -> str:
    """Same heuristic thresholds as the front end (classifyStarRow)."""
    if not (np.isfinite(mg) and np.isfinite(bprp0)):
        return 'Main Sequence'
    if mg > 10.0 and bprp0 < 0.6:
        return 'White Dwarf'
    if mg < 3.0 and bprp0 > 0.8:
        return 'Red Giant / Supergiant'
    if 4.0 < mg < 3.0 * bprp0 + 2.0:
        return 'Pre-Main Sequence'
    return 'Main Sequence'


def provisional_types(df: pd.DataFrame, dm: float) -> pd.DataFrame:
    """Star types before the extinction is known: from observed colours, so provisional. Adds M_G_obs, bp_rp_obs, Star_Type; no masses and no corrected columns."""
    d = df.copy()
    d['M_G_obs'], d['bp_rp_obs'] = d['Gmag'] - dm, d['BP-RP']
    d['Star_Type'] = [classify_star(a, b) for a, b in zip(d['M_G_obs'], d['bp_rp_obs'])]
    d['Star_Type_src'], d['Star_Type_plane'] = 'auto', 'observed (provisional)'
    d['type of stars'] = d['Star_Type']
    return d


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


# ------------------------------ result tables -> traces (the same plots as on the page) ------------------------------
def membership_traces(members, field) -> dict:
    """{kind: (traces, layout)} of the membership step: sky, proper motions, parallaxes, colour-magnitude diagram. members / field: tables with VizieR names."""
    groups = [(f'Non-member ({len(field)})', field), (f'Member ({len(members)})', members)]
    two = lambda x, y: [dict(x=d[x].to_numpy(float), y=d[y].to_numpy(float), mode='markers', name=n) for n, d in groups]
    dec = float(np.nanmedian(members['DE_ICRS'])) if len(members) else 0.0
    out = {'plot-vpd': (two('pmRA', 'pmDE'), dict(xaxis=dict(title='pmRA (mas/yr)'), yaxis=dict(title='pmDE (mas/yr)')))}
    if 'RA_ICRS' in members:
        tr = two('RA_ICRS', 'DE_ICRS')
        every = np.concatenate([t['x'] for t in tr])
        if np.nanmax(every) - np.nanmin(every) > 180:                                                  # field across RA = 0
            for t in tr:
                t['x'] = np.where(t['x'] > 180, t['x'] - 360, t['x'])
        out['plot-ra-dec'] = (tr, dict(xaxis=dict(title='RA (deg)', autorange='reversed'), yaxis=dict(title='DEC (deg)', scaleanchor='x', scaleratio=1 / max(0.1, np.cos(np.radians(dec))))))
    allp = np.concatenate([d['Plx'].dropna().to_numpy(float) for _, d in groups])
    bins = dict(start=float(allp.min()), end=float(allp.max()), size=float((allp.max() - allp.min()) / 40) or 0.05)
    out['plot-gmm-plx'] = ([dict(x=d['Plx'].to_numpy(float), type='histogram', histnorm='probability density', xbins=bins, name=n.split(' (')[0]) for n, d in groups],
                           dict(xaxis=dict(title='Parallax (mas)'), yaxis=dict(title='Probability density')))
    out['plot-gmm-cmd-mem'] = ([dict(x=members['BP-RP'].to_numpy(float), y=members['Gmag'].to_numpy(float), mode='markers', name='Member')],
                               dict(xaxis=dict(title='BP - RP (mag)'), yaxis=dict(title='G (mag)', autorange='reversed')))
    return out


# ====================================================================================================
# from starnest/steps/_terminal.py
# ====================================================================================================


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


def run(path: str, distance: float, half_width='auto', release: str = RELEASE, cuts: dict | None = None, cutoff: float = CUTOFF, k: int | None = None, plx_zp: float = PARALLAX_ZERO_POINT,
        plx_correction: str = 'auto', cluster_rule: str | None = None, lit_pm=None, lit_plx: float | None = None) -> dict:
    """Returns dict(members, field, result, info, completeness, window, distance_pc, half_width_pc, auto, cuts)."""
    raw, info = load_gaia_csv(path, release, plx_correction)
    miss = validate_columns(raw)
    if miss:
        raise ValueError(f'columns missing in {path}: {miss}')
    rel = info['release'] if info['release'] in QUALITY_BY_RELEASE else 'DR3'
    q = dict(quality_for(rel), **(CUTS if cuts is None else cuts))
    clean = apply_quality_cuts(raw, q)
    kw = dict(cutoff=cutoff, k=k, plx_zp=plx_zp, optimizer=OPTIMIZER, cluster_rule=cluster_rule or CLUSTER_RULE, lit_pm=lit_pm, lit_plx=lit_plx)
    auto = auto_half_width(clean, distance, **kw) if half_width == 'auto' else None
    hw = auto['half_width'] if auto else float(half_width)
    res = run_gmm(clean, distance_lit_pc=distance, half_width_pc=hw, **kw)
    d = res.summary['distance_from_members_pc']
    members = provisional_types(res.members, 5 * math.log10(d) - 5 if math.isfinite(d) else 0.0)
    raw_win, clean_win = distance_window(raw, distance, hw, plx_zp), res.working
    if COMPLETE_PREFILTER and len(res.members) >= 5:                          # same cluster-like stars before and after the cuts
        raw_win, clean_win = cluster_compatible(raw_win, res.members), cluster_compatible(clean_win, res.members)
    comp = completeness_curve(raw_win, clean_win, bins=G_BINS_BY_RELEASE.get(rel, G_BINS))
    return dict(members=members, field=res.non_members, result=res, info=info, completeness=comp, window=window_check(clean, res.members, distance, hw, plx_zp), distance_pc=d,
                half_width_pc=hw, auto=auto, cuts=q, n_raw=len(raw), n_clean=len(clean))


def check(res, n_draws: int | None = None) -> tuple:
    """Reliability: PMemb again for proper motions and parallaxes moved within their errors, and a second method (HDBSCAN). Returns (table, HDBSCAN numbers)."""
    rs, hd = resample_pmemb(res, n_draws), hdbscan_crosscheck(res)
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
    write_figures(membership_traces(m, r['field']), a.out, name, a.journal, a.fig_width, a.formats)


if __name__ == '__main__':
    finish(main)
