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

ONE FILE, NOTHING ELSE OF STARNEST NEEDED: copy it, install the packages, run it.
  pip install matplotlib numpy pandas pillow        # optional: astropy (E(B-V) from IRSA, orbit), astroquery (E(B-V) from IRSA, literature lookup), pyarrow (local isochrone grid), requests (isochrones from CMD)
  python isochrone_cmd.py --help            all options;  in Python or a notebook:  from isochrone_cmd import run
Settings: RUN SETTINGS (your data) and METHOD SETTINGS (thresholds) below. Made from the package StarNest by tools/build_standalone.py (source: starnest/steps/isochrone_cmd.py).
"""
from __future__ import annotations

from datetime import datetime, timezone
import argparse
import gzip
import io
import json
import os
import re
import sys
import threading
import time
import urllib.parse
import zlib

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import AutoMinorLocator, LogLocator, MaxNLocator, NullFormatter, ScalarFormatter
import matplotlib
import numpy as np
import pandas as pd

# ===================== GLOBAL CONFIGURATION: RUN SETTINGS (change these) =====================
INPUT_FILE = ''                     # members CSV with RA_ICRS, DE_ICRS, Plx, Gmag, BPmag, RPmag
LOG_AGE = None                      # log10(age / yr); required
METALLICITY = 0.0                   # [M/H]
ISOCHRONE_FILE = ''                 # '' = download from CMD 3.9; else a CMD table (.dat, A_V = 0) or a CSV with Gmag, G_BPmag, G_RPmag, Mass, label
HANDLING = 'reddened'               # reddened | intrinsic
OUT_FOLDER = 'starnest_output'
FIGURE_FORMATS = ('pdf',)               # pdf, eps, tiff, png
E_BV = 'irsa'                       # a number | 'irsa' (one value per star, averaged) | 'center' (value at the cluster centre) | 'per_star'
PARALLAX_ZERO_POINT = 0.0           # mas
SCALE_DUST = False                  # True: map value x share of the dust in front of the cluster

# ===================== GLOBAL CONFIGURATION: METHOD SETTINGS (same values as the web app) =====================
# --- gaia_release ---
DR4_ONLY = ('tentative_parallax_bias', 'unreliable_astrometry', 'unreliable_g_photometry',
            'astrometry_origin', 'ap_origin', 'radial_velocity_origin', 'extinction_origin')   # exist in DR4 only (flag columns + *_origin provenance columns)
# --- ext_law ---
EXT_LAW = 'cmd'                                   # 'cmd' (colour-dependent, consistent with the CMD isochrone) | 'fixed' (reference-code constants)
FIXED = dict(G=0.789, BP=1.002, RP=0.589)         # A_band / A_V of the original script
C0_RANGE = (-0.47, 3.93)                          # colours covered by the fit; outside, the nearest edge is used
AV_RANGE = (0.0, 5.0)                             # A_V covered by the fit (extrapolated below 0.3); above 5 the value at 5 is used
# coefficients of 1, C, C^2, C^3, C^4, A, A^2, A^3, A C, A C^2, A^2 C   (C = (BP-RP)_0, A = A_V)
COEF = {
    'gaiaEDR3': dict(
        G=(0.98538, -0.15476, 0.00683, 0.00399, -0.00055, -0.01516, -0.01039, 0.00155, 0.01253, -0.00122, -0.00038),
        BP=(1.14595, -0.11631, 0.00066, 0.01239, -0.00206, -0.00687, -0.00727, 0.00104, 0.00803, -0.00114, -0.00018),
        RP=(0.66632, -0.01942, -0.00031, -0.00318, 0.00064, -0.00084, -0.00371, 0.00051, -6e-05, 0.00022, 2e-05)),
    'gaiaDR4': dict(
        G=(0.98341, -0.14744, 0.00544, 0.0027, -0.00028, -0.01267, -0.01119, 0.00163, 0.01094, -0.0009, -0.00035),
        BP=(1.14473, -0.11188, -0.00137, 0.01262, -0.00205, -0.00603, -0.00742, 0.00105, 0.00728, -0.00105, -0.00014),
        RP=(0.66412, -0.02197, 0.00176, -0.00398, 0.00075, -0.00063, -0.00389, 0.00052, -7e-05, 0.00016, 7e-05)),
}
N_ITER, TOL = 40, 1e-6                            # fixed-point iteration for C0 (contraction factor < 0.35 at A_V = 5)
# --- parsec_grid ---
_DIR = os.environ.get('STARNEST_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root (data/ lives next to the package)
GRID_PATH = os.environ.get('STARNEST_PARSEC_GRID') or os.path.join(_DIR, 'data', 'parsec_grid.parquet')
GRID_PHOTSYS = 'gaiaEDR3'                                                # system of GRID_PATH; any other system lives in <GRID_PATH stem>_<photsys>.parquet
ALLOW_MOCK = os.environ.get('STARNEST_ALLOW_MOCK_GRID', '0') == '1'     # a grid whose metadata says source='MOCK' is refused unless this is set
GRID_NODE_COLS = ['logAge_node', 'MH_node']                              # exact node coordinates stored with every row
DATA_COLS = ['Mini', 'Mass', 'logL', 'logTe', 'logg', 'Gmag', 'G_BPmag', 'G_RPmag']   # blended columns
LOG_COLS = ('Mini', 'Mass')                                              # blended in log10 (positive, span >1 dex)
OUT_COLS = ['logAge', 'MH'] + DATA_COLS[:1] + DATA_COLS[1:] + ['label']  # columns of the returned isochrone (EXT.select_iso_columns + extras)
INTERP_MAX_POINTS = 400                                                  # points per label segment after resampling
LABEL_MIN_WEIGHT = 0.5                                                   # a label missing from some corners is kept if >= this weight has it
EDGE_TOL = 1e-9                                                          # weight below this = exact node
META_KEY = b'starnest_grid'
# --- extinction_isochrone ---
COL = dict(ra='RA_ICRS', dec='DE_ICRS', g='Gmag', bp='BPmag', rp='RPmag', plx='Plx')
# --- network (change here, or set the environment variable shown) ---
NET_USE_SYSTEM_PROXY = os.environ.get('STARNEST_NO_PROXY', '0') != '1'   # False: ignore HTTP(S)_PROXY / Windows proxy settings (set STARNEST_NO_PROXY=1)
NET_PROXY_URL = os.environ.get('STARNEST_PROXY') or None                 # e.g. 'http://proxy.du.ac.in:3128' : force this proxy for IRSA and CMD
NET_IPV4_ONLY = os.environ.get('STARNEST_IPV4_ONLY', '0') == '1'         # True: never use IPv6 (fixes hanging connections on broken IPv6 routes)
NET_CONNECT_TIMEOUT_S = 30                                             # TCP connect timeout (a blocked host is reported after ~this x retries)
# --- IRSA dust (E(B-V)) ---
EBV_MODE = 'irsa_table'        # 'irsa_table' (member table uploaded to IRSA: one E(B-V) per star, their AVERAGE is used) | 'center' (ONE IRSA call at the cluster centre)
                               # | 'per_star' (one call per sky cell, each star keeps its own value) | 'fixed' (typed value)
EBV_FIXED = None               # float used when EBV_MODE == 'fixed'
EBV_KEY = 'ext SFD mean'       # IRSA ebv-section column ('ext SandF mean' for the Schlafly&Finkbeiner map)
IRSA_RETRIES, IRSA_WAIT_S = 4, 3.0           # connection failures only (flaky networks); bad answers are not retried
IRSA_ROUND_DEG = 0.05          # per_star: stars inside the same 0.05 deg cell share ONE IRSA query (SFD beam is ~6 arcmin)
IRSA_MAX_QUERIES = 150         # per_star: refuse more unique cells than this (use 'center')
IRSA_MIN_INTERVAL_S = 0.3      # pause between consecutive IRSA calls
# table upload (mode 'irsa_table'): the form behind "Upload Table" on https://irsa.ipac.caltech.edu/applications/DUST/ (a web form, not part of IRSA's documented program interface)
IRSA_HOST = 'https://irsa.ipac.caltech.edu'
IRSA_TABLE_URL = IRSA_HOST + '/cgi-bin/bgTools/nph-bgExec'          # receives the upload and runs the job
IRSA_TABLE_MONITOR = IRSA_HOST + '/cgi-bin/bgTools/nph-bgMonitor'   # status page of a job that takes longer than ~18 s
IRSA_TABLE_FORM = {'bgApp': '/DUST/nph-dust', 'allskyhdr': 'dust.fits', 'mode': 'cgi', 'outtype': 'table', 'locstr': '', 'regSize': '5.0'}   # hidden fields of that form
IRSA_TABLE_MAX_ROWS = 20000    # IRSA limit per upload
IRSA_TABLE_POLL_S = 15.0       # the status page itself refreshes every 15 s
IRSA_TABLE_MAX_WAIT_S = 1800   # give up after this (IRSA needs ~0.2 s per star)
IRSA_TABLE_KEYS = ('E_B_V_SFD', 'mean_E_B_V_SFD', 'stdev_E_B_V_SFD', 'E_B_V_SandF', 'mean_E_B_V_SandF', 'stdev_E_B_V_SandF')   # columns copied into the member CSV
IRSA_TABLE_USE = {'ext SFD mean': 'mean_E_B_V_SFD', 'ext SFD ref': 'E_B_V_SFD'}                  # EBV_KEY -> table column averaged (SFD scale, goes with AV_PER_EBV = 2.742)
IRSA_TABLE_POS_TOL_DEG = 2e-4  # a returned row must have the position that was sent
# --- extinction law used for the de-reddened columns ---
LOGAGE_CEIL = 10.13            # upper PARSEC logAge accepted
AV_PER_EBV = 2.742             # SFD E(B-V) -> A_V (S&F 2011). Original code used 3.1 (=13% too high for SFD)
AG_AV, ABP_AV, ARP_AV = (FIXED[_b] for _b in ('G', 'BP', 'RP'))   # reference-code constants, used only with ext_law='fixed'
DUST_DISTANCE_CORR = False     # False = use the IRSA value as it is (total Galactic dust); True = scale it to the part in front of the cluster. An average dust layer:
                               # right for NGC 2910 (A_V 0.90 against 0.75 from the CMD), wrong for Ruprecht 147 (0.15 against 0.34; the unscaled value is 0.35)
DUST_SCALE_HEIGHT_PC = 125.0   # scale height h of the dust layer (Bonifacio, Monai & Beers 2000)
USE_CLUSTER_DM = True          # True: one DM from median member parallax; False: per-star DM
PLX_ZP = 0.0                   # parallax zero-point (mas)
BPRP0_RANGE = (-0.8, 5.0)      # plausible intrinsic BP-RP; outside -> bprp_corr_ok = False (over-correction flag)
# --- CMD 3.9 / PARSEC ---
CMD_VERSION = '3.9'                                      # 3.9 (17 Dec 2026) added the Gaia DR4 passbands; its EDR3 isochrones equal those of 3.8
CMD_URL = f'https://stev.oapd.inaf.it/cgi-bin/cmd_{CMD_VERSION}'   # where the form at /cgi-bin/cmd posts to; versioned, so a later CMD release cannot change results silently
CMD_URL_FALLBACKS = {}                                   # {primary_url: [other urls]}
CMD_SEND_VARIANTS = ('body', 'query')                      # 'body': form-encoded POST body (the one CMD 3.9 reads); 'query': fields in the URL (ignored by CMD 3.9, kept as a fallback). Tried in this order, only while no output link comes back
PARSEC_SOURCE = os.environ.get('STARNEST_PARSEC_SOURCE', 'auto')   # 'auto' = local grid (parsec_grid.py) when it covers the request, else CMD | 'grid' = grid only | 'cmd' = CMD only
PHOTSYSTEMS = {                # key -> form value (copied from the CMD 3.9 form: the DR4 table has NO 'YBC_' prefix), text the server must echo, labels
    'gaiaEDR3': dict(file='YBC_tab_mag_odfnew/tab_mag_gaiaEDR3.dat', echo='Gaia EDR3', short='Gaia EDR3 = DR3', label='Gaia EDR3 = Gaia DR3 photometry, Vega'),
    'gaiaDR4': dict(file='tab_mag_odfnew/tab_mag_gaiaDR4.dat', echo='Gaia DR4', short='Gaia DR4', label='Gaia DR4 photometry, Vega (DR4 passbands)')}
PHOTSYS_BY_RELEASE = {'DR3': 'gaiaEDR3', 'DR4': 'gaiaDR4'}   # used by photsys = 'auto'
PHOTSYS = 'gaiaEDR3'                                  # default of the Python functions when no system is given
PHOTSYS_VERSION = 'YBCnewVega'                        # YBC bolometric corrections + Vega SED of Bohlin et al. 2020
CMD_TIMEOUT_S = 180
CMD_MIN_INTERVAL_S = 2.0       # pause between consecutive CMD requests
ISO_RETRIES, ISO_WAIT_S = 4, 5.0
LOGAGE_RANGE = (6.6, 10.13)    # PARSEC range accepted by the form
MH_RANGE = (-2.5, 0.8)         # loose sanity range for [M/H]; the server rejects anything it cannot interpolate
LOGAGE_FLOOR = LOGAGE_RANGE[0]
ISO_COLS = ['Gmag', 'G_BPmag', 'G_RPmag', 'Mass', 'logL', 'logTe', 'logg']
ISO_EXTRA = ['logAge', 'MH', 'Mini', 'label']          # kept if present in the download
ISO_NAME_ALIASES = {'Gmag': ['Gmag'], 'G_BPmag': ['G_BPmag', 'G_BPmag_bright', 'BPmag'],
                    'G_RPmag': ['G_RPmag', 'RPmag'], 'Mass': ['Mass'], 'logL': ['logL'],
                    'logTe': ['logTe'], 'logg': ['logg']}
ISO_MAX_LABEL = 7              # PARSEC evolutionary labels drawn: 0 PMS, 1 MS, 2 SGB, 3 RGB, 4 core-He, 5-7 E-AGB (8, 9 = TP-AGB, post-AGB dropped)
CMD_BASE_PARAMS = {            # every field of the CMD 3.9 form (defaults of the form), so nothing is left to server-side guessing
    'cmd_version': CMD_VERSION, 'track_omegai': '0.00', 'track_parsec': 'parsec_CAF09_v1.2S',
    'track_colibri': 'parsec_CAF09_v1.2S_S_LMC_08_web', 'track_postagb': 'no', 'n_inTPC': '10', 'eta_reimers': '0.2',
    'kind_interp': '1', 'kind_postagb': '-1', 'dust_sourceM': 'dpmod60alox40', 'dust_sourceC': 'AMCSIC15',
    'kind_mag': '2', 'kind_dust': '0', 'extinction_coeff': 'constant', 'extinction_curve': 'cardelli', 'kind_LPV': '4',
    'imf_file': 'tab_imf/imf_kroupa_orig.dat', 'output_kind': '0', 'output_evstage': '1',
    'lf_maginf': '-15', 'lf_magsup': '20', 'lf_deltamag': '0.5', 'sim_mtot': '1.0e4', 'submit_form': 'Submit'}
# --- reddening self-check (reddened isochrone must be shifted by roughly the Gaia extinction coefficients) ---
CHECK_DG_RANGE = (0.55, 1.10)  # expected  dG   / A_V
CHECK_DC_RANGE = (0.25, 0.65)  # expected  d(BP-RP) / A_V
FIT_NEAR_MAG = 0.2             # a star "fits" when it lies within this many mag of the isochrone in the CMD plane
DUST_WARN_B_DEG = 5.0          # |b| below this: the 2-D SFD column is the TOTAL Galactic column and can exceed the cluster's reddening several-fold
NGP_RA_DEG, NGP_DEC_DEG = 192.85948, 27.12825   # J2000 north Galactic pole (ICRS), for b without astropy
BP_FAINT_LIMIT = 20.3          # mag: fainter BP magnitudes are biased bright (flux threshold; Riello et al. 2021), which bends the red end of the CMD to the blue
ISO_GAP_MAG = 0.5              # consecutive isochrone points in different evolutionary phases farther apart than this are not connected (helium flash: RGB tip -> red clump)
CSTAR_NSIG = 5.0               # BP/RP flux excess: |C*| beyond this many sigma_C* = contaminated colour (Riello et al. 2021, Eqs. 6 and 18; EDR3 / DR3 only)
CSTAR_COLUMNS = ('phot_bp_rp_excess_factor', 'E(BP/RP)', 'E_BP_RP_')      # Gaia Archive / VizieR names
OUT_DIR = './starnest_output'
# --- stars ---
EVOLVED_TYPES = {'White Dwarf', 'Red Giant / Supergiant'}      # masses from L(M)/MS-interp invalid for these
MASS_QUALITY_OK = ('isochrone', 'user')                          # MC_Mass_src values whose masses are trusted (approx_ML = crude L(M) fallback)
EVOLVED_MIN_LABEL = 2                                          # PARSEC label >= 2 = past the main sequence
PMS_MAX_LOGAGE = 8.7                                           # 0.2 Msun stars reach the main sequence by ~0.5 Gyr: no 'Pre-Main Sequence' label for older clusters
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
# from starnest/ext_law.py
# ====================================================================================================


def _law(law: str | None) -> str:
    law = law or EXT_LAW
    if law not in ('cmd', 'fixed'):
        raise ValueError(f"ext_law must be 'cmd' or 'fixed' (got {law!r})")
    return law


def ratios(c0, av, photsys: str | None = None, law: str | None = None) -> tuple:
    """(k_G, k_BP, k_RP) for intrinsic colours c0 at extinction av (scalars or arrays). A NaN colour gives NaN."""
    c0, av = np.broadcast_arrays(np.asarray(c0, float), np.asarray(av, float))
    if _law(law) == 'fixed':
        return tuple(np.full(c0.shape, FIXED[b]) for b in ('G', 'BP', 'RP'))
    c, a = np.clip(c0, *C0_RANGE), np.clip(av, *AV_RANGE)
    X = (np.ones_like(c), c, c ** 2, c ** 3, c ** 4, a, a ** 2, a ** 3, a * c, a * c ** 2, a ** 2 * c)
    co = COEF.get(photsys or 'gaiaEDR3', COEF['gaiaEDR3'])
    return tuple(sum(k * x for k, x in zip(co[b], X)) for b in ('G', 'BP', 'RP'))


def intrinsic_colour(c_obs, av, photsys: str | None = None, law: str | None = None) -> np.ndarray:
    """(BP-RP)_0 of stars with observed colour c_obs behind extinction av: solves C0 = c_obs - (k_BP(C0) - k_RP(C0)) av."""
    c_obs, av = np.broadcast_arrays(np.asarray(c_obs, float), np.asarray(av, float))
    c0 = c_obs - (FIXED['BP'] - FIXED['RP']) * av
    for _ in range(N_ITER):
        _, kb, kr = ratios(c0, av, photsys, law)
        new = c_obs - (kb - kr) * av
        done = np.nanmax(np.abs(new - c0), initial=0.0) < TOL
        c0 = new
        if done:
            break
    return c0


def redden(iso: pd.DataFrame, av: float, photsys: str | None = None, law: str | None = None) -> pd.DataFrame:
    """Intrinsic isochrone -> the same isochrone behind av magnitudes of dust (columns Gmag, G_BPmag, G_RPmag; every point gets its own k)."""
    out = iso.copy()
    if av:
        kg, kb, kr = ratios((iso['G_BPmag'] - iso['G_RPmag']).to_numpy(float), float(av), photsys, law)
        out['Gmag'], out['G_BPmag'], out['G_RPmag'] = iso['Gmag'] + kg * av, iso['G_BPmag'] + kb * av, iso['G_RPmag'] + kr * av
    return out


# ====================================================================================================
# from starnest/parsec_grid.py
# ====================================================================================================


class GridUnavailable(Exception):
    """No usable local grid for this request (file missing, request outside the grid, mock refused). The caller falls back to CMD."""


class Grid:
    """In-memory grid: axes + {(i_age, j_mh): {column: ndarray}} + metadata."""
    def __init__(self, ages, mhs, tables, meta, path):
        self.ages, self.mhs, self.tables, self.meta, self.path = ages, mhs, tables, meta, path


_CACHE: dict = {}


_LOCK_parsec_grid = threading.Lock()


def grid_path_for(photsys: str | None = None) -> str:
    """File that holds the grid of one photometric system (the default system keeps the original file name)."""
    if photsys in (None, GRID_PHOTSYS):
        return GRID_PATH
    stem, ext = os.path.splitext(GRID_PATH)
    return f'{stem}_{photsys}{ext}'


def grid_available(path: str | None = None) -> bool:
    return os.path.isfile(path or GRID_PATH)


def load_grid(path: str | None = None, allow_mock: bool | None = None) -> Grid:
    """Read the parquet grid once per file version (path + mtime) and index it by node."""
    path = path or GRID_PATH
    allow_mock = ALLOW_MOCK if allow_mock is None else allow_mock
    if not os.path.isfile(path):
        raise GridUnavailable(f'grid file not found: {path}')
    key = (path, os.path.getmtime(path), allow_mock)
    with _LOCK_parsec_grid:
        if key in _CACHE:
            return _CACHE[key]
        import pyarrow.parquet as pq
        t = pq.read_table(path)
        raw_meta = (t.schema.metadata or {}).get(META_KEY)
        meta = json.loads(raw_meta.decode()) if raw_meta else {}
        df = t.to_pandas()
        miss = [c for c in GRID_NODE_COLS + DATA_COLS + ['label'] if c not in df.columns]
        if miss:
            raise GridUnavailable(f'grid file lacks columns {miss}')
        if str(meta.get('source', '')).upper() == 'MOCK' and not allow_mock:
            raise GridUnavailable('grid is a MOCK test grid (set STARNEST_ALLOW_MOCK_GRID=1 only for tests)')
        ages = np.array(sorted(df['logAge_node'].round(4).unique()), float)
        mhs = np.array(sorted(df['MH_node'].round(4).unique()), float)
        ai = {round(a, 4): i for i, a in enumerate(ages)}
        mi = {round(m, 4): j for j, m in enumerate(mhs)}
        tables = {}
        for (a, m), g in df.groupby([df['logAge_node'].round(4), df['MH_node'].round(4)], sort=False):
            tables[(ai[a], mi[m])] = {c: g[c].to_numpy(float) for c in DATA_COLS} | {'label': g['label'].to_numpy(int)}
        _CACHE.clear()                                          # keep one grid in memory
        _CACHE[key] = Grid(ages, mhs, tables, meta, path)
        return _CACHE[key]


def _bracket(axis: np.ndarray, x: float):
    """(lower index, upper index, weight of upper) of x on a sorted axis; raises GridUnavailable outside it."""
    if x < axis[0] - EDGE_TOL or x > axis[-1] + EDGE_TOL:
        raise GridUnavailable(f'{x:.4f} outside the grid range {axis[0]:.3f}..{axis[-1]:.3f}')
    x = float(np.clip(x, axis[0], axis[-1]))
    if len(axis) == 1:
        return 0, 0, 0.0
    i1 = int(np.clip(np.searchsorted(axis, x, side='right'), 1, len(axis) - 1))
    i0 = i1 - 1
    w = (x - axis[i0]) / (axis[i1] - axis[i0])
    return i0, i1, float(w)


def _arc(logte: np.ndarray, logl: np.ndarray) -> np.ndarray:
    """Normalised path length 0..1 along a segment in the (logTe, logL) plane (equal spacing if the segment is a single point)."""
    n = len(logte)
    if n < 2:
        return np.zeros(n)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(logte), np.diff(logl)))])
    return s / s[-1] if s[-1] > 0 else np.linspace(0, 1, n)


def _segment(tab: dict, label: int):
    m = tab['label'] == label
    return None if not m.any() else {c: tab[c][m] for c in DATA_COLS}


def interpolate_isochrone(grid: Grid, logage: float, mh: float):
    """Bilinear isochrone at (logage, mh). Returns (DataFrame with OUT_COLS, info dict)."""
    i0, i1, wa = _bracket(grid.ages, logage)
    j0, j1, wm = _bracket(grid.mhs, mh)
    corners = [((i, j), (1 - wa if i == i0 else wa) * (1 - wm if j == j0 else wm))
               for i in sorted({i0, i1}) for j in sorted({j0, j1})]
    if i0 == i1:                                                                    # degenerate axis: weights collapse onto the single node
        corners = [((i0, j), (1 - wm if j == j0 else wm)) for j in sorted({j0, j1})]
    corners = [(k, w) for k, w in corners if w > EDGE_TOL]
    info = dict(interpolated=len(corners) > 1, corners=[dict(logAge=float(grid.ages[k[0]]), MH=float(grid.mhs[k[1]]), weight=round(w, 6))
                                                       for k, w in corners], labels_partial=[])
    for k, _ in corners:
        if k not in grid.tables:
            raise GridUnavailable(f'grid node {k} missing')
    if len(corners) == 1:
        tab = grid.tables[corners[0][0]]
        out = pd.DataFrame({c: tab[c] for c in DATA_COLS})
        out['label'] = tab['label']
    else:
        labels = sorted({int(l) for k, _ in corners for l in np.unique(grid.tables[k]['label'])})
        parts = []
        for lab in labels:
            segs = [(_segment(grid.tables[k], lab), w) for k, w in corners]
            have = [(s, w) for s, w in segs if s is not None]
            wsum = sum(w for _, w in have)
            if wsum < LABEL_MIN_WEIGHT:                                              # phase mostly absent at this age / metallicity
                info['labels_partial'].append(lab)
                continue
            if len(have) < len(segs):
                info['labels_partial'].append(lab)
            n = int(np.clip(max(len(s['logTe']) for s, _ in have), 2, INTERP_MAX_POINTS))
            u = np.linspace(0.0, 1.0, n)
            acc = {c: np.zeros(n) for c in DATA_COLS}
            for s, w in have:
                su = _arc(s['logTe'], s['logL'])
                for c in DATA_COLS:
                    v = np.log10(np.clip(s[c], 1e-12, None)) if c in LOG_COLS else s[c]
                    acc[c] += (w / wsum) * np.interp(u, su, v)                       # weights renormalised over the corners that have this label
            p = pd.DataFrame({c: (10 ** acc[c] if c in LOG_COLS else acc[c]) for c in DATA_COLS})
            p['label'] = lab
            parts.append(p)
        if not parts:
            raise GridUnavailable('no evolutionary phase survived the interpolation')
        out = pd.concat(parts, ignore_index=True)
    out.insert(0, 'MH', float(mh))
    out.insert(0, 'logAge', float(logage))
    return out[OUT_COLS].round(6), info


def apply_av_shift(iso: pd.DataFrame, av: float, coeffs: dict, photsys: str | None = None) -> pd.DataFrame:
    """Add interstellar extinction to an A_V = 0 isochrone: each Gaia band moves by (A_band / A_V) * A_V. coeffs['law'] == 'cmd': colour-dependent
    ratios (ext_law.py), as CMD itself does; else one coefficient per band."""
    if coeffs.get('law') == 'cmd':
        return redden(iso, av, photsys, 'cmd').round(6)
    out = iso.copy()
    if av:
        out['Gmag'] = out['Gmag'] + coeffs['AG_AV'] * av
        out['G_BPmag'] = out['G_BPmag'] + coeffs['ABP_AV'] * av
        out['G_RPmag'] = out['G_RPmag'] + coeffs['ARP_AV'] * av
    return out.round(6)


def _provenance_text(iso: pd.DataFrame, logage: float, mh: float, av: float, info: dict, meta: dict, coeffs: dict) -> bytes:
    """Re-parseable '#'-commented file (extinction_isochrone.parse_parsec reads it) recording exactly how this isochrone was produced."""
    head = ['# ---- StarNest web app: PARSEC file provenance (LOCAL GRID) ----',
            f'# produced_utc    : {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}',
            f'# service         : local PARSEC grid built from {meta.get("service", "CMD")} on {meta.get("built_utc", "?")}',
            f'# photometric sys : {meta.get("photsys", "Gaia EDR3 = Gaia DR3 photometry, Vega")}',
            f'# logAge / [M/H]  : {logage:.4f} / {mh:+.4f}  ({"bilinear blend of 4 nodes" if info["interpolated"] else "exact grid node"})',
            f'# interstellar A_V: {av:.4f} mag, applied analytically, A_G/A_V={coeffs["AG_AV"]:.4f} A_BP/A_V={coeffs["ABP_AV"]:.4f} A_RP/A_V={coeffs["ARP_AV"]:.4f}'
            f' ({coeffs.get("source", "?")})',
            f'# nodes used      : {json.dumps(info["corners"])}',
            f'# grid source     : {meta.get("source", "?")}']
    if coeffs.get('law') == 'cmd':
        head[6] = f'# interstellar A_V: {av:.4f} mag, applied point by point with colour-dependent ratios (starnest/ext_law.py, fitted to CMD 3.9)'
    cols = list(iso.columns)
    body = '\n'.join(' '.join(f'{v:.6g}' if isinstance(v, float) else str(v) for v in row) for row in iso.itertuples(index=False))
    return ('\n'.join(head) + '\n# ' + ' '.join(cols) + '\n' + body + '\n').encode()


def get_parsec_from_grid(logage: float, mh: float, av: float, default_coeffs: dict, path: str | None = None, photsys: str | None = None) -> dict:
    """Same return shape as extinction_isochrone.get_parsec (iso, raw, params, info) but served from the local grid. Raises GridUnavailable."""
    photsys = photsys or GRID_PHOTSYS
    g = load_grid(path or grid_path_for(photsys))
    have = g.meta.get('photsys_file')
    if have and not str(have).endswith(f'tab_mag_{photsys}.dat'):
        raise GridUnavailable(f'grid holds {have}, requested {photsys}')
    iso0, info = interpolate_isochrone(g, float(logage), float(mh))
    cm = g.meta.get('ext_coeff')
    coeffs = dict(AG_AV=cm['AG_AV'], ABP_AV=cm['ABP_AV'], ARP_AV=cm['ARP_AV'], source='measured from CMD at build time') if cm else \
        dict(default_coeffs, source='StarNest defaults (grid has no measured coefficients)')
    if EXT_LAW == 'cmd' and g.meta.get('source') != 'MOCK':               # the mock grid is not PARSEC: it keeps its own invented coefficients
        coeffs.update(law='cmd', source='colour-dependent, starnest/ext_law.py')
    iso = apply_av_shift(iso0, float(av), coeffs, photsys)
    info.update(source='local_grid', service=f'local PARSEC grid ({g.meta.get("service", "CMD")})', photsys=photsys, ssl_verified=None, source_url=None, grid_path=g.path,
                grid_source=g.meta.get('source'), grid_built_utc=g.meta.get('built_utc'), av_shift='analytic', ext_coeff=coeffs)
    params = dict(isoc_lagelow=f'{logage:.4f}', isoc_metlow=f'{mh:.4f}', extinction_av=f'{av:.4f}', extinction_curve='cardelli',
                  extinction_coeff='constant (analytic shift)', photsys_file=g.meta.get('photsys_file'), photsys_version=g.meta.get('photsys_version'))
    return dict(iso=iso, raw=_provenance_text(iso, logage, mh, av, info, g.meta, coeffs), params=params, info=info)


# ====================================================================================================
# from starnest/extinction_isochrone.py
# ====================================================================================================


class CMDRequestError(RuntimeError):
    """Deterministic CMD / IRSA failure (bad parameters / unexpected page): NOT retried, so the shared server is not hammered."""


class NetworkNotAllowed(RuntimeError):
    """Raised in cache-only mode when a value is not cached yet (nothing was fetched)."""


def _net_setup():
    """Apply the NET_* settings once: IPv4-only resolution for urllib3 (requests/astroquery)."""
    if NET_IPV4_ONLY:
        import socket
        import urllib3.util.connection as _c
        _c.allowed_gai_family = lambda: socket.AF_INET


def _proxies():
    return {'http': NET_PROXY_URL, 'https': NET_PROXY_URL} if NET_PROXY_URL else None


def _retry(fn, n, wait, what, fatal=(CMDRequestError, NetworkNotAllowed, ImportError)):
    last = None
    for i in range(n):
        try:
            return fn()
        except fatal:
            raise
        except Exception as e:           # network / server errors
            last = e
            if i < n - 1:
                time.sleep(wait * (i + 1))
    raise RuntimeError(f'{what} failed after {n} attempts: {last}')


# ------------------------------ step 2: IRSA dust ------------------------------
_IRSA_CACHE: dict = {}


_IRSA_LOCK = threading.Lock()


_irsa_last = [0.0]


def _irsa_ebv_value(ra: float, dec: float) -> float:
    """THE single IRSA network call: E(B-V) from the SFD map at (ra, dec) in degrees."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.ipac.irsa.irsa_dust import IrsaDust
    wait = IRSA_MIN_INTERVAL_S - (time.time() - _irsa_last[0])
    if wait > 0:
        time.sleep(wait)
    _net_setup()
    IrsaDust.TIMEOUT = NET_CONNECT_TIMEOUT_S
    sess = getattr(IrsaDust, '_session', None)
    if sess is not None:
        sess.trust_env = NET_USE_SYSTEM_PROXY
        if NET_PROXY_URL:
            sess.proxies.update(_proxies())
    c = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame='icrs')
    tab = IrsaDust.get_query_table(c, section='ebv')
    _irsa_last[0] = time.time()
    if EBV_KEY not in tab.colnames:
        raise KeyError(f"IRSA table has no column '{EBV_KEY}'. Columns: {tab.colnames}")
    return float(tab[EBV_KEY][0])


def _ra_median(ra) -> float:
    """Median right ascension (deg) that stays correct when the cluster straddles RA = 0/360."""
    ra = np.asarray(ra, float)
    ra = ra[np.isfinite(ra)]
    if len(ra) and ra.max() - ra.min() > 180:
        ra = np.where(ra < 180, ra + 360, ra)
    return float(np.median(ra) % 360) if len(ra) else float('nan')


def _irsa_cell(ra: float, dec: float) -> tuple:
    g = IRSA_ROUND_DEG
    return (round(round(ra / g) * g, 4), round(round(dec / g) * g, 4))


def _irsa_cached(cell: tuple, cache_only: bool) -> float:
    with _IRSA_LOCK:
        if cell in _IRSA_CACHE:
            return _IRSA_CACHE[cell]
    if cache_only:
        raise NetworkNotAllowed('IRSA value not cached')
    v = _retry(lambda: _irsa_ebv_value(*cell), IRSA_RETRIES, IRSA_WAIT_S, 'IRSA query')
    with _IRSA_LOCK:
        _IRSA_CACHE[cell] = v
    return v


_IRSA_STARS: dict = {}          # (ra, dec) rounded to 1e-5 deg -> tuple of IRSA_TABLE_KEYS values


def irsa_table_text(ra, dec) -> str:
    """Positions as an IPAC table (fixed-width columns, lower-case ra / dec), the format the IRSA upload form asks for."""
    rows = ''.join(f' {a:14.6f} {b:14.6f}\n' for a, b in zip(ra, dec))
    return '|      ra      |      dec     |\n|    double    |    double    |\n|      deg     |      deg     |\n' + rows


def _irsa_table_link(html: str) -> str | None:
    """Address of extinction.tbl on the result page (IRSA host only), or None while the job is running."""
    m = re.search(r'href="([^"]+/extinction\.tbl)"', html)
    if m is None:
        return None
    url = urllib.parse.urljoin(IRSA_HOST, m.group(1)).replace(':443/', '/')
    if urllib.parse.urlparse(url).hostname != urllib.parse.urlparse(IRSA_HOST).hostname:
        raise CMDRequestError(f'IRSA result link points to another host: {url}')
    return url


def _irsa_table_upload(ra: np.ndarray, dec: np.ndarray) -> pd.DataFrame:
    """THE network step of mode 'irsa_table': upload the positions, wait for the job, download IRSA's table. Returns one row per star, in the order sent.
    TERMINOLOGY: S&F = Schlafly & Finkbeiner 2011 recalibration (0.86 x SFD); ref value = map pixel at the star; mean = average within 5 arcmin of it.
    WORKFLOW: 1) POST the IPAC table with the form's own fields (a new session each time, so that two users never share an IRSA workspace); 2) short jobs answer
    with the result page, longer ones with a status page that names the job: ask the monitor every IRSA_TABLE_POLL_S; 3) download extinction.tbl; 4) check that
    every row has the position that was sent."""
    from astropy.io import ascii as _ascii
    head = {'User-Agent': 'StarNest (python-requests)'}
    r, _ = _http('POST', IRSA_TABLE_URL, data=IRSA_TABLE_FORM, files={'upload': ('members.tbl', irsa_table_text(ra, dec), 'text/plain')}, headers=head, timeout=180)
    r.raise_for_status()
    html, t0 = r.text, time.time()
    link = _irsa_table_link(html)
    while link is None:
        ws = re.search(r'name="ws"\s+value="(/[\w./-]+)"', html)
        if ws is None:                                       # neither a result nor a job: the page holds an error message
            raise CMDRequestError(f'IRSA table upload was refused: {_page_text(html)[:300]}')
        if time.time() - t0 > IRSA_TABLE_MAX_WAIT_S:
            raise CMDRequestError(f'IRSA table job not finished after {IRSA_TABLE_MAX_WAIT_S} s')
        time.sleep(IRSA_TABLE_POLL_S)
        r, _ = _http('GET', IRSA_TABLE_MONITOR, params={'ws': ws.group(1)}, headers=head, timeout=180)
        r.raise_for_status()
        html = r.text
        link = _irsa_table_link(html)
    r, _ = _http('GET', link, headers=head, timeout=180)
    r.raise_for_status()
    t = _ascii.read(r.text, format='ipac').to_pandas()
    miss = [c for c in IRSA_TABLE_KEYS if c not in t]
    if miss or len(t) != len(ra):
        raise CMDRequestError(f'IRSA returned {len(t)} rows for {len(ra)} stars' + (f'; missing columns {miss}' if miss else ''))
    off = np.maximum(np.abs((t['ra'].to_numpy(float) - ra + 180) % 360 - 180), np.abs(t['dec'].to_numpy(float) - dec))
    if not (off <= IRSA_TABLE_POS_TOL_DEG).all():
        raise CMDRequestError('IRSA returned the stars in a different order or at other positions')
    return t[list(IRSA_TABLE_KEYS)].apply(pd.to_numeric, errors='coerce')


def irsa_star_table(df: pd.DataFrame, cache_only: bool = False) -> tuple:
    """IRSA E(B-V) columns for every star of df: (DataFrame with IRSA_TABLE_KEYS on df.index, info).
    WORKFLOW: 1) a file that already carries the columns (the CSV this app wrote) is used as it is; 2) stars seen before come from the cache; 3) the rest go to IRSA
    in one upload. Only sky positions are sent; Gaia DR3 (epoch 2016.0) and DR4 (2017.5) positions differ by far less than one map pixel (2.4 arcmin)."""
    if all(k in df for k in IRSA_TABLE_KEYS) and df[list(IRSA_TABLE_KEYS)].notna().any().all():
        return df[list(IRSA_TABLE_KEYS)].apply(pd.to_numeric, errors='coerce'), dict(n_queries=0, n_failed=0, source='file')
    ra, dec = df[COL['ra']].to_numpy(float), df[COL['dec']].to_numpy(float)
    keys = [(round(a, 5), round(b, 5)) if np.isfinite(a) and np.isfinite(b) else None for a, b in zip(ra, dec)]
    todo = sorted({k for k in keys if k is not None and k not in _IRSA_STARS})
    if todo:
        if cache_only:
            raise NetworkNotAllowed('IRSA values not cached')
        if len(todo) > IRSA_TABLE_MAX_ROWS:
            raise ValueError(f"{len(todo)} stars exceed the IRSA limit of {IRSA_TABLE_MAX_ROWS} per upload. Use E(B-V) mode center.")
        pos = np.array(todo, float)
        t = _retry(lambda: _irsa_table_upload(pos[:, 0], pos[:, 1]), 2, IRSA_WAIT_S, 'IRSA table upload')
        with _IRSA_LOCK:
            _IRSA_STARS.update(zip(todo, t.itertuples(index=False, name=None)))
    nan = (np.nan,) * len(IRSA_TABLE_KEYS)
    out = pd.DataFrame([_IRSA_STARS[k] if k is not None else nan for k in keys], columns=list(IRSA_TABLE_KEYS), index=df.index)
    return out, dict(n_queries=int(bool(todo)), n_failed=int(out.isna().any(axis=1).sum()), source='upload' if todo else 'cache')


def get_ebv_info(df: pd.DataFrame, mode: str = EBV_MODE, ebv_fixed: float | None = EBV_FIXED,
                 progress=None, cache_only: bool = False):
    """E(B-V) per star + info dict(n_queries, n_failed, cells). progress: optional callable(frac) for per_star.
    Mode 'irsa_table' returns the AVERAGE of the per-star IRSA values for every star; the individual values are in info['table']. If the upload form fails, the
    documented one-position service is asked for the cluster centre instead (info['fallback'])."""
    n = len(df)
    if mode == 'irsa_table':
        try:
            t, info = irsa_star_table(df, cache_only)
        except NetworkNotAllowed:                            # automatic refresh: use the centre value if this session already has it (e.g. the upload failed before)
            v, info = get_ebv_info(df, 'center', None, progress, True)
            return v, dict(info, fallback='No star-by-star IRSA values for these stars yet; the value at the cluster centre is used.')
        except RuntimeError as e:
            v, info = get_ebv_info(df, 'center', None, progress, cache_only)
            return v, dict(info, fallback=f'IRSA table upload failed ({e}); the value at the cluster centre is used instead.')
        v = t[IRSA_TABLE_USE[EBV_KEY]].to_numpy(float)
        if not np.isfinite(v).any():
            raise RuntimeError('IRSA returned no E(B-V) for these positions')
        return np.full(n, np.nanmean(v)), dict(info, table=t, stars=v)
    if mode == 'fixed':
        if ebv_fixed is None:
            raise ValueError("mode='fixed' requires ebv_fixed")
        return np.full(n, float(ebv_fixed)), dict(n_queries=0, n_failed=0)
    ra, dec = df[COL['ra']].to_numpy(float), df[COL['dec']].to_numpy(float)
    if mode == 'center':
        v = _irsa_cached(_irsa_cell(_ra_median(ra), float(np.nanmedian(dec))), cache_only)
        return np.full(n, v), dict(n_queries=1, n_failed=0)
    if mode == 'per_star':
        cells = [_irsa_cell(a, b) if np.isfinite(a) and np.isfinite(b) else None for a, b in zip(ra, dec)]
        uniq = sorted({c for c in cells if c is not None})
        todo = [c for c in uniq if c not in _IRSA_CACHE]
        if cache_only and todo:
            raise NetworkNotAllowed('IRSA values not cached')
        if len(todo) > IRSA_MAX_QUERIES:
            raise ValueError(f'per_star needs {len(todo)} IRSA queries (limit {IRSA_MAX_QUERIES}, cell {IRSA_ROUND_DEG} deg). Use E(B-V) mode center or fixed.')
        vals, failed = {}, 0
        for k, c in enumerate(uniq):
            try:
                vals[c] = _irsa_cached(c, cache_only)
            except RuntimeError:
                vals[c] = np.nan
                failed += 1
            if progress and (k % 5 == 0 or k == len(uniq) - 1):
                progress((k + 1) / len(uniq))
        out = np.array([vals.get(c, np.nan) if c is not None else np.nan for c in cells], float)
        return out, dict(n_queries=len(todo), n_failed=failed, n_cells=len(uniq))
    raise ValueError(f'Unknown EBV mode: {mode}')


# ------------------------------ step 3: extinction columns ------------------------------
def dust_factor(d_pc: float, b_deg: float) -> float:
    """Fraction of the total dust column in front of a source at distance d_pc and Galactic latitude b_deg: 1 - exp(-d |sin b| / h)."""
    return float(-np.expm1(-abs(d_pc * np.sin(np.radians(b_deg))) / DUST_SCALE_HEIGHT_PC))


def photometry_ok(df: pd.DataFrame, photsys: str | None = None) -> np.ndarray:
    """False where the BP-RP colour itself is unreliable: BP fainter than BP_FAINT_LIMIT, or (EDR3 / DR3 files that carry the excess factor) contaminated BP/RP.
    TERMINOLOGY: C = (I_BP + I_RP)/I_G flux excess factor; C* = C - f(BP-RP) (0 for a clean star); sigma_C*(G) = its scatter for clean stars.
    WORKFLOW: 1) BP limit; 2) C* with the published polynomials; 3) |C*| < CSTAR_NSIG sigma. Used for the isochrone fit only: membership is astrometric."""
    bp = df[COL['bp']].to_numpy(float)
    ok = ~(bp > BP_FAINT_LIMIT)
    col = next((c for c in CSTAR_COLUMNS if c in df), None)
    if col is not None and _photsys(photsys)['key'] == 'gaiaEDR3':
        x, g = bp - df[COL['rp']].to_numpy(float), df[COL['g']].to_numpy(float)
        f = np.where(x < 0.5, 1.154360 + 0.033772 * x + 0.032277 * x ** 2,
                     np.where(x < 4.0, 1.162004 + 0.011464 * x + 0.049255 * x ** 2 - 0.005879 * x ** 3, 1.057572 + 0.140537 * x))
        cs = pd.to_numeric(df[col], errors='coerce').to_numpy(float) - f
        ok &= ~(np.abs(cs) > CSTAR_NSIG * (0.0059898 + 8.817481e-12 * g ** 7.618399))
    return ok


def apply_extinction(members: pd.DataFrame, mode: str = EBV_MODE, ebv_fixed: float | None = EBV_FIXED,
                     plx_zp: float = PLX_ZP, use_cluster_dm: bool = USE_CLUSTER_DM, progress=None, cache_only: bool = False,
                     photsys: str | None = None, law: str | None = None, distance_corr: bool | None = None, ebv_override: float | None = None):
    """Returns (df_ext, meta). df_ext adds E_BV, A_G, A_BP, A_RP, distance_modulus, M_G_corr, M_BP_corr, M_RP_corr,
    bp_rp_corr, bprp_corr_ok, phot_ok, M_G_obs, bp_rp_obs. meta carries the MEAN E(B-V)/A_V that is forwarded to CMD.
    WORKFLOW: 1) distance from the member parallaxes; 2) E(B-V) from the map or the typed value; 3) map value x dust_factor(d, b) (distance_corr, default
    DUST_DISTANCE_CORR; a typed or edited value is never scaled; ebv_override = the user's own number in place of the map value, the map value stays in meta); 4) A_V = AV_PER_EBV E(B-V); 5) intrinsic colour and k_band per star (ext_law); 6) corrected columns."""
    need = [COL[k] for k in ('ra', 'dec', 'g', 'bp', 'rp', 'plx')]
    miss = [c for c in need if c not in members.columns]
    if miss:
        raise ValueError(f'Members file missing columns: {miss}')
    law = _law(law)
    d = members.copy()
    ebv, info = get_ebv_info(d, mode, ebv_fixed, progress, cache_only)
    d['E_BV'] = ebv
    star = info.get('stars', ebv)                                  # individual map values behind the average
    star = star[np.isfinite(star)]
    if info.get('table') is not None:
        for c in IRSA_TABLE_KEYS:
            d[c] = info['table'][c].to_numpy(float)
    edited = ebv_override is not None and mode != 'fixed'
    d = d.dropna(subset=['E_BV', COL['g'], COL['bp'], COL['rp']]).copy()
    if d.empty:
        raise ValueError('No stars left after E(B-V)/photometry NaN removal.')
    plx = d[COL['plx']] - plx_zp
    plx_med = float(np.nanmedian(plx))
    if not plx_med > 0:
        raise ValueError(f'Median member parallax minus zero-point is {plx_med:.4f} mas: no distance can be computed.')
    d_pc = 1000.0 / plx_med
    if use_cluster_dm:
        d['distance_modulus'] = 5 * np.log10(d_pc) - 5
    else:
        d['distance_modulus'] = 5 * np.log10(1000.0 / plx.where(plx > 0)) - 5
        d_pc = float(10 ** ((d['distance_modulus'].median() + 5) / 5))
    ebv_map = float(d['E_BV'].mean())
    if edited:
        d['E_BV'] = float(ebv_override)
    b_deg = float(galactic_b_deg(_ra_median(d[COL['ra']]), np.nanmedian(d[COL['dec']])))
    corr = mode != 'fixed' and not edited and (DUST_DISTANCE_CORR if distance_corr is None else bool(distance_corr)) and np.isfinite(b_deg)
    fac_model = dust_factor(d_pc, b_deg) if np.isfinite(b_deg) else 1.0
    fac = fac_model if corr else 1.0
    d['E_BV'] = d['E_BV'] * fac
    av = (AV_PER_EBV * d['E_BV']).to_numpy(float)
    d['bp_rp_obs'] = d[COL['bp']] - d[COL['rp']]
    kg, kb, kr = ratios(intrinsic_colour(d['bp_rp_obs'].to_numpy(float), av, photsys, law), av, photsys, law)
    d['A_G'], d['A_BP'], d['A_RP'] = kg * av, kb * av, kr * av
    d['M_G_corr'] = d[COL['g']] - d['distance_modulus'] - d['A_G']
    d['M_BP_corr'] = d[COL['bp']] - d['distance_modulus'] - d['A_BP']
    d['M_RP_corr'] = d[COL['rp']] - d['distance_modulus'] - d['A_RP']
    d['bp_rp_corr'] = (d[COL['bp']] - d['A_BP']) - (d[COL['rp']] - d['A_RP'])
    d['bprp_corr_ok'] = d['bp_rp_corr'].between(*BPRP0_RANGE)
    d['phot_ok'] = photometry_ok(d, photsys)
    d['M_G_obs'] = d[COL['g']] - d['distance_modulus']              # same plane as a REDDENED isochrone (no extinction removed)
    e_mean = float(d['E_BV'].mean())
    meta = dict(mode=mode, n_in=len(members), n_out=len(d), E_BV_median=float(d['E_BV'].median()),
                E_BV_mean=e_mean, E_BV_std=float(d['E_BV'].std(ddof=0)), A_V=float(AV_PER_EBV * d['E_BV'].median()),
                A_V_mean=float(AV_PER_EBV * e_mean), d_pc=float(d_pc),
                DM=float(d['distance_modulus'].median()), frac_colour_ok=float(d['bprp_corr_ok'].mean()),
                A_G=float(np.nanmedian(d['A_G'])), A_BP=float(np.nanmedian(d['A_BP'])), A_RP=float(np.nanmedian(d['A_RP'])), ext_law=law,
                E_BV_map=ebv_map, E_BV_map_min=float(star.min()), E_BV_map_max=float(star.max()), E_BV_map_n=int(len(star)), E_BV_edited=bool(edited),
                E_BV_scaled=ebv_map * fac_model, irsa_source=info.get('source'), irsa_fallback=info.get('fallback'), dust_factor=float(fac), dust_corrected=bool(corr), gal_b_deg=b_deg, n_phot_flagged=int((~d['phot_ok']).sum()),
                irsa_queries=int(info.get('n_queries', 0)), irsa_failed=int(info.get('n_failed', 0)),
                irsa_dropped_stars=int(len(members) - len(d)))
    return d, meta


# ------------------------------ step 4: CMD 3.9 -> PARSEC file ------------------------------
_cmd_last = [0.0]


_CMD_LOCK = threading.Lock()


_TMP_RE = re.compile(r'output\d+')


def _photsys(key: str | None) -> dict:
    key = key or PHOTSYS
    if key not in PHOTSYSTEMS:
        raise ValueError(f'photsys must be one of {tuple(PHOTSYSTEMS)} (got {key!r})')
    return dict(PHOTSYSTEMS[key], key=key)


def resolve_photsys(requested: str | None, release: str | None, columns=()) -> tuple:
    """Which isochrone passbands belong to a star table. Returns (photsys key, reason, warning or None).
    TERMINOLOGY: requested = 'auto' / None or an explicit key; release = 'DR3' / 'DR4' as recorded at upload; columns = columns of the star table.
    WORKFLOW: 1) DR4 if the upload says so or a DR4-only column is present (a StarNest member CSV uses the DR3 names but keeps those columns);
    2) DR4 magnitudes that were shifted to the DR3 scale (phot_offset: a Gmag_raw column) are on the EDR3 scale -> EDR3 passbands;
    3) an explicit choice wins, with a warning when it does not match the photometry."""
    cols = set(columns)
    is_dr4 = release == 'DR4' or any(c in cols for c in DR4_ONLY)
    shifted = is_dr4 and 'Gmag_raw' in cols
    auto = PHOTSYS_BY_RELEASE['DR4' if is_dr4 and not shifted else 'DR3']
    why = ('DR4 photometry shifted to the DR3 scale' if shifted else 'Gaia DR4 photometry' if is_dr4 else 'Gaia DR3 photometry' if release == 'DR3' else 'release unknown, DR3 assumed')
    if requested in (None, '', 'auto'):
        return auto, f'auto: {why}', None
    _photsys(requested)
    warn = None if requested == auto else (f"The isochrone uses {PHOTSYSTEMS[requested]['short']} passbands but the stars have {why} "
                                           f"(matching system: {PHOTSYSTEMS[auto]['short']}).")
    return requested, 'chosen by the user', warn


def build_cmd_params(logage: float, mh: float, av: float = 0.0, photsys: str | None = None) -> dict:
    """Form payload for ONE isochrone (single log-age, single [M/H]) in the Vega system `photsys` (None = PHOTSYS) with interstellar extinction A_V=av."""
    if not (LOGAGE_RANGE[0] <= logage <= LOGAGE_RANGE[1]):
        raise ValueError(f'logAge {logage} outside the PARSEC range {LOGAGE_RANGE}')
    if not (MH_RANGE[0] <= mh <= MH_RANGE[1]):
        raise ValueError(f'[M/H] {mh} outside the accepted range {MH_RANGE}')
    if not (0.0 <= av <= 20.0):
        raise ValueError(f'A_V {av} outside 0..20 mag')
    kw = dict(CMD_BASE_PARAMS)
    kw.update(photsys_file=_photsys(photsys)['file'], photsys_version=PHOTSYS_VERSION,
              isoc_isagelog='1', isoc_lagelow=f'{logage:.4f}', isoc_lageupp=f'{logage:.4f}', isoc_dlage='0',
              isoc_ismetlog='1', isoc_metlow=f'{mh:.4f}', isoc_metupp=f'{mh:.4f}', isoc_dmet='0',
              extinction_av=f'{av:.4f}')
    # defaults of the unused linear-age / Z fields (the form always sends them)
    kw.update(isoc_agelow='1.0e9', isoc_ageupp='1.0e10', isoc_dage='0.0', isoc_zlow='0.0152', isoc_zupp='0.03', isoc_dz='0.0')
    return kw


def _http(method: str, url: str, **kw):
    """requests call (NET_* settings applied): TLS verified first; if the certificate is rejected, repeat once unverified and report it (public data, no credentials)."""
    import requests
    _net_setup()
    s = requests.Session()
    s.trust_env = NET_USE_SYSTEM_PROXY
    if NET_PROXY_URL:
        s.proxies.update(_proxies())
    t = kw.pop('timeout', None)
    kw['timeout'] = (NET_CONNECT_TIMEOUT_S, t) if t is not None else NET_CONNECT_TIMEOUT_S      # (connect, read)
    try:
        return s.request(method, url, verify=True, **kw), True
    except requests.exceptions.SSLError:
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        return s.request(method, url, verify=False, **kw), False


def _reply_summary(html: str, n: int = 300) -> str:
    """Short text of a CMD reply that has no output link: sentences that look like an error first, else the tail of the page (the header is boilerplate)."""
    t = _page_text(html)
    hits = re.findall(r'[^.!?]*\b(?:error|invalid|wrong|must|cannot|can not|not allowed|out of range|please|failed|warning)\b[^.!?]*[.!?]?', t, flags=re.I)
    hits = [h.strip() for h in hits if len(h.strip()) > 8 and 'sorrow' not in h]
    return ('; '.join(hits)[:n]) if hits else ('...' + t[-n:])


def _page_text(html: str) -> str:
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', html)).strip()


def fetch_parsec_raw(logage: float, mh: float, av: float = 0.0, cmd_url: str | None = None, photsys: str | None = None):
    """POST one request to CMD 3.9 and download the resulting file. Returns (raw_bytes, params, info)."""
    url = cmd_url or CMD_URL
    params = build_cmd_params(float(logage), float(mh), float(av), photsys)

    urls = [url] + CMD_URL_FALLBACKS.get(url, [])

    def go():
        with _CMD_LOCK:                                   # one request at a time + minimum spacing: be gentle with the shared server
            seen = []
            try:
                for u, variant in [(u, v) for u in urls for v in CMD_SEND_VARIANTS]:
                    wait = CMD_MIN_INTERVAL_S - (time.time() - _cmd_last[0])
                    if wait > 0:
                        time.sleep(wait)
                    kw = dict(data=params) if variant == 'body' else dict(params=params)
                    r, ssl_ok = _http('POST', u, timeout=CMD_TIMEOUT_S, allow_redirects=True, **kw)
                    _cmd_last[0] = time.time()
                    if r.status_code != 200:
                        raise RuntimeError(f'CMD server answered HTTP {r.status_code}')
                    m = _TMP_RE.findall(r.text)
                    if m:
                        break
                    seen.append(f'[{variant}] {u}: ' + _reply_summary(r.text))     # a form page came back instead of a file link
                    try:                                                          # keep the raw reply for debugging
                        os.makedirs(OUT_DIR, exist_ok=True)
                        with open(os.path.join(OUT_DIR, f'cmd_last_response_{variant}.html'), 'w', encoding='utf-8') as fh:
                            fh.write(r.text)
                    except OSError:
                        pass
                else:
                    raise CMDRequestError('CMD did not return an output file. Server said: ' + ' | '.join(seen)
                                          + f'  (raw replies saved in {OUT_DIR}/cmd_last_response_*.html)')
                dom = '/'.join(u.split('/')[:3])
                src = f'{dom}/tmp/{m[0]}.dat'
                r2, ssl2 = _http('GET', src, timeout=CMD_TIMEOUT_S)
                if r2.status_code != 200:
                    raise RuntimeError(f'CMD output file {src} answered HTTP {r2.status_code}')
                data = r2.content
            finally:
                _cmd_last[0] = time.time()
        if data[:2] == b'\x1f\x8b':
            data = gzip.decompress(data)
        elif data[:1] == b'\x78':
            try:
                data = zlib.decompress(data)
            except zlib.error:
                pass
        if not data.strip():
            raise RuntimeError('CMD output file is empty')
        return data, dict(source_url=src, ssl_verified=bool(ssl_ok and ssl2), send_variant=variant)

    data, info = _retry(go, ISO_RETRIES, ISO_WAIT_S, 'PARSEC download')
    return data, params, info


def parse_parsec(raw: bytes | str) -> pd.DataFrame:
    """Parse a CMD isochrone table: header = the last '#' line before the first data row; data rows are whitespace separated."""
    text = raw.decode('utf-8', errors='replace') if isinstance(raw, (bytes, bytearray)) else raw
    header, rows = None, []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith('#'):
            if not rows and 'logAge' in s and ('Gmag' in s or 'mbolmag' in s):
                header = s.lstrip('#').split()
            continue
        rows.append(s.split())
    if header is None or not rows:
        raise CMDRequestError('Could not find the column header / data rows in the PARSEC file (is it an isochrone table in a Gaia system?).')
    width = len(header)
    rows = [r[:width] for r in rows if len(r) >= width]
    df = pd.DataFrame(rows, columns=header).apply(pd.to_numeric, errors='coerce')
    return df.dropna(how='all').reset_index(drop=True)


def select_iso_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """Pick ISO_COLS by NAME (never by position); raise with the available names if one is missing."""
    cols, rename = [], {}
    for std in ISO_COLS:
        found = next((a for a in ISO_NAME_ALIASES[std] if a in raw.columns), None)
        if found is None:
            raise KeyError(f"PARSEC output lacks '{std}'. Available: {list(raw.columns)}")
        cols.append(found); rename[found] = std
    extra = [c for c in ISO_EXTRA if c in raw.columns]
    return raw[cols + extra].rename(columns=rename).round(6).copy()


def read_isochrone(path: str, logage: float | None = None) -> pd.DataFrame:
    """Isochrone from a file: a CMD download (.dat) or a CSV with the columns Gmag, G_BPmag, G_RPmag, Mass (+ label, logAge, MH).
    A table with several ages needs logage: the nearest age in the table is taken (at most 0.03 dex away)."""
    if path.lower().endswith('.csv'):
        iso = pd.read_csv(path)
        miss = [c for c in ('Gmag', 'G_BPmag', 'G_RPmag', 'Mass') if c not in iso]
        if miss:
            raise ValueError(f'{path}: isochrone columns missing: {miss}')
    else:
        with open(path, 'rb') as fh:
            iso = select_iso_columns(parse_parsec(fh.read()))
    ages = np.unique(iso['logAge'].to_numpy(float)) if 'logAge' in iso else np.array([])
    if len(ages) > 1:
        if logage is None:
            raise ValueError(f'{path} holds {len(ages)} ages ({ages.min()} to {ages.max()}): say which one (logAge).')
        near = ages[np.argmin(np.abs(ages - logage))]
        if abs(near - logage) > 0.03:
            raise ValueError(f'{path} has no isochrone near logAge {logage} (nearest: {near}).')
        iso = iso[np.isclose(iso['logAge'], near)].reset_index(drop=True)
    return iso


def validate_parsec(iso: pd.DataFrame, logage: float, mh: float):
    """Fail loudly instead of plotting the wrong isochrone."""
    if len(iso) < 20:
        raise CMDRequestError(f'PARSEC file has only {len(iso)} rows')
    if not np.isfinite(iso[['Gmag', 'G_BPmag', 'G_RPmag']].to_numpy(float)).all(axis=1).mean() > 0.9:
        raise CMDRequestError('PARSEC file has too many non-finite magnitudes')
    if 'logAge' in iso and abs(float(iso['logAge'].median()) - logage) > 0.01:
        raise CMDRequestError(f"PARSEC returned logAge {float(iso['logAge'].median()):.3f}, requested {logage:.3f}")
    if 'MH' in iso and abs(float(iso['MH'].median()) - mh) > 0.05:
        raise CMDRequestError(f"PARSEC returned [M/H] {float(iso['MH'].median()):.3f}, requested {mh:.3f}")


def check_photsys_echo(raw: bytes | str, photsys: str | None = None):
    """The CMD file names its own system ('# Photometric system: Gaia DR4 (...)'). Refuse a table in another system than the requested one."""
    text = raw.decode('utf-8', errors='replace') if isinstance(raw, (bytes, bytearray)) else raw
    m = re.search(r'^#\s*Photometric system:\s*(.+)$', text, flags=re.M)
    want = _photsys(photsys)['echo']
    if m and want not in m[1]:
        raise CMDRequestError(f"CMD returned the photometric system '{m[1].strip()[:80]}', requested {want}")


def with_provenance(raw: bytes, params: dict, info: dict, note: str = '') -> bytes:
    """Prefix the untouched CMD file with '#' comment lines recording exactly what was requested (still parseable by parse_parsec)."""
    head = ['# ---- StarNest web app: PARSEC file provenance ----',
            f'# retrieved_utc   : {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}',
            f'# service         : CMD {CMD_VERSION}  (https://stev.oapd.inaf.it/cgi-bin/cmd_{CMD_VERSION})',
            f'# photometric sys : {next((v["label"] for v in PHOTSYSTEMS.values() if v["file"] == params.get("photsys_file")), "?")}  ({params.get("photsys_file")}, {params.get("photsys_version")})',
            f'# logAge / [M/H]  : {params.get("isoc_lagelow")} / {params.get("isoc_metlow")}',
            f'# interstellar A_V: {params.get("extinction_av")} mag ({params.get("extinction_curve")}, coefficients: {params.get("extinction_coeff")})',
            f'# tracks          : {params.get("track_parsec")} + {params.get("track_colibri")}',
            f'# tls verified    : {info.get("ssl_verified")}',
            f'# file url        : {info.get("source_url")}',
            f'# request sent as : {info.get("send_variant")}']
    if note:
        head.append(f'# note            : {note}')
    head.append('# request params  : ' + json.dumps(params, sort_keys=True))
    head.append('# ---- original CMD output follows unchanged ----')
    return ('\n'.join(head) + '\n').encode('utf-8') + raw


_PARSEC_CACHE: dict = {}


def get_parsec(logage: float, mh: float, av: float = 0.0, cache_only: bool = False, cmd_url: str | None = None,
               photsys: str | None = None) -> dict:
    """Cached: dict(iso (named columns), raw (bytes incl. provenance), params, info, key).
    TERMINOLOGY: local grid = A_V=0 isochrones pre-downloaded by starnest.build_grid, blended bilinearly in (logAge, [M/H]) and reddened analytically.
    WORKFLOW: 1) cache; 2) PARSEC_SOURCE in (auto, grid): serve from the local grid (no network, so cache_only requests work too);
    3) grid missing / request outside it -> 'auto' falls back to CMD (reason kept in info['grid_note']), 'grid' raises; 4) CMD: one request per distinct (logAge, [M/H], A_V, photsys)."""
    key = (round(float(logage), 4), round(float(mh), 4), round(float(av), 3), cmd_url or CMD_URL, _photsys(photsys)['key'])
    if key in _PARSEC_CACHE:
        return _PARSEC_CACHE[key]
    grid_note = None
    if PARSEC_SOURCE in ('auto', 'grid') and cmd_url is None:
        try:
            out = get_parsec_from_grid(key[0], key[1], key[2], dict(AG_AV=AG_AV, ABP_AV=ABP_AV, ARP_AV=ARP_AV), photsys=key[4])
            out['key'] = key
            _PARSEC_CACHE[key] = out
            return out
        except GridUnavailable as e:
            if PARSEC_SOURCE == 'grid':
                raise CMDRequestError(f'PARSEC_SOURCE=grid but the local grid cannot serve this request: {e}')
            grid_note = str(e) if grid_available(grid_path_for(key[4])) else None          # no grid file at all is the normal state: say nothing
    if cache_only:
        raise NetworkNotAllowed('PARSEC file not cached')
    raw, params, info = fetch_parsec_raw(key[0], key[1], key[2], cmd_url, photsys=key[4])
    check_photsys_echo(raw, key[4])
    iso = select_iso_columns(parse_parsec(raw))
    validate_parsec(iso, key[0], key[1])
    info = dict(info, source='cmd', grid_note=grid_note, photsys=key[4])
    out = dict(iso=iso, raw=with_provenance(raw, params, info), params=params, info=info, key=key)
    _PARSEC_CACHE[key] = out
    if len(_PARSEC_CACHE) > 24:
        _PARSEC_CACHE.pop(next(iter(_PARSEC_CACHE)))
    return out


# ------------------------------ step 5: fit ------------------------------
def iso_for_plot(iso: pd.DataFrame, max_label: int = ISO_MAX_LABEL) -> pd.DataFrame:
    """Rows to draw (label <= max_label). A row of NaN is inserted where the star jumps instead of evolving along the curve (helium flash), so that no
    line is drawn - and no star is counted as fitting - between the tip of the red-giant branch and the red clump."""
    t = iso[iso['label'] <= max_label] if 'label' in iso else iso
    if 'label' not in t or len(t) < 2:
        return t
    step = np.hypot(np.diff(t['Gmag']), np.diff(t['G_BPmag'] - t['G_RPmag']))
    cut = np.flatnonzero((step > ISO_GAP_MAG) & (np.diff(t['label']) > 0) & (t['label'].to_numpy()[1:] == 4))
    if not len(cut):
        return t
    parts, a = [], 0
    for k in cut:
        parts += [t.iloc[a:k + 1], pd.DataFrame([[np.nan] * t.shape[1]], columns=t.columns)]
        a = k + 1
    return pd.concat(parts + [t.iloc[a:]], ignore_index=True)


def isochrone_masses(mg, colour, iso: pd.DataFrame, max_label: int = ISO_MAX_LABEL) -> tuple:
    """Mass of each star from the isochrone branch it actually sits on. Returns (mass, label, colour offset star - isochrone); NaN / -1 where M_G is off the curve.
    TERMINOLOGY: branch = stretch of the isochrone (pre-main sequence, main sequence, turn-off hook, giants); one M_G can be reached on several branches with
    very different masses.
    WHY: sorting the isochrone by M_G and interpolating mixes those branches, so the mass zig-zags between them and giants get no mass at all.
    WORKFLOW: 1) isochrone in order of initial mass; 2) every segment whose two ends bracket the star's M_G gives one candidate (mass, colour) by linear
    interpolation; 3) keep the candidate closest in colour (without a colour: the least massive one)."""
    t = iso[iso['label'] <= max_label] if 'label' in iso else iso
    key = 'Mini' if 'Mini' in t else 'Mass'
    has_c = 'G_BPmag' in t and 'G_RPmag' in t
    t = t.dropna(subset=['Gmag', 'Mass'] + (['G_BPmag', 'G_RPmag'] if has_c else [])).sort_values(key, kind='stable')
    g, m = t['Gmag'].to_numpy(float), t['Mass'].to_numpy(float)
    c = (t['G_BPmag'] - t['G_RPmag']).to_numpy(float) if has_c else np.zeros(len(t))
    lab = t['label'].to_numpy(int) if 'label' in t else np.ones(len(t), int)
    mg = np.asarray(mg, float); colour = np.asarray(colour, float) if has_c else np.full(len(mg), np.nan)
    mass, label, off = np.full(len(mg), np.nan), np.full(len(mg), -1), np.full(len(mg), np.nan)
    if len(t) < 2:
        return mass, label, off
    lo, hi, dg = np.minimum(g[:-1], g[1:]), np.maximum(g[:-1], g[1:]), np.diff(g)
    for i in np.flatnonzero(np.isfinite(mg)):
        k = np.flatnonzero((lo <= mg[i]) & (mg[i] <= hi) & (dg != 0))
        if not len(k):
            continue
        f = (mg[i] - g[k]) / dg[k]
        ck, mk = c[k] + f * (c[k + 1] - c[k]), m[k] + f * (m[k + 1] - m[k])
        j = int(np.argmin(np.abs(ck - colour[i]))) if np.isfinite(colour[i]) else int(np.argmin(mk))
        mass[i], label[i], off[i] = mk[j], lab[k[j]], colour[i] - ck[j]
    return mass, label, off


def check_reddening_shift(iso0: pd.DataFrame, iso_av: pd.DataFrame, av: float) -> dict:
    """Compare the A_V>0 isochrone with the A_V=0 one at equal initial mass: the shift must look like Gaia extinction.
    Guards against assuming CMD applied the extinction when it did not (or applied it twice)."""
    out = dict(av=float(av), dG=None, dBPRP=None, ok=None, message='')
    if av <= 0.0005:
        out.update(ok=True, message='A_V = 0: nothing to check')
        return out
    key = 'Mini' if ('Mini' in iso0 and 'Mini' in iso_av) else 'Mass'
    a, b = iso0.sort_values(key), iso_av.sort_values(key)
    a, b = a[a['label'] == 1] if 'label' in a else a, b[b['label'] == 1] if 'label' in b else b     # main sequence only
    if len(a) < 5 or len(b) < 5:
        out.update(ok=None, message='too few main-sequence points to verify the reddening shift')
        return out
    x = b[key].to_numpy(float)
    g0 = np.interp(x, a[key].to_numpy(float), a['Gmag'].to_numpy(float))
    c0 = np.interp(x, a[key].to_numpy(float), (a['G_BPmag'] - a['G_RPmag']).to_numpy(float))
    dG = float(np.median(b['Gmag'].to_numpy(float) - g0))
    dC = float(np.median((b['G_BPmag'] - b['G_RPmag']).to_numpy(float) - c0))
    ok = (CHECK_DG_RANGE[0] * av <= dG <= CHECK_DG_RANGE[1] * av) and (CHECK_DC_RANGE[0] * av <= dC <= CHECK_DC_RANGE[1] * av)
    out.update(dG=dG, dBPRP=dC, A_G_over_A_V=dG / av, E_BPRP_over_A_V=dC / av, ok=bool(ok),
               message=('reddening applied by CMD as expected' if ok else
                        f'UNEXPECTED reddening shift (dG={dG:.3f}, d(BP-RP)={dC:.3f} for A_V={av:.3f}): do not trust this fit'))
    return out


def _densify(x: np.ndarray, y: np.ndarray, n: int = 3000):
    seg = np.hypot(np.diff(x), np.diff(y))
    s = np.r_[0, np.cumsum(seg)]
    if s[-1] <= 0:
        return x, y
    t = np.linspace(0, s[-1], n)
    return np.interp(t, s, x), np.interp(t, s, y)


def fit_quality(color, mag, iso_color, iso_mag, near: float = FIT_NEAR_MAG) -> dict:
    """Distance (mag, in the CMD plane) from each star to the nearest point of the polyline isochrone."""
    c, m = np.asarray(color, float), np.asarray(mag, float)
    ok = np.isfinite(c) & np.isfinite(m)
    ic, im = np.asarray(iso_color, float), np.asarray(iso_mag, float)
    g = np.isfinite(ic) & np.isfinite(im)
    if ok.sum() == 0 or g.sum() < 3:
        return dict(n=int(ok.sum()), median=None, rms=None, frac_near=None, near=near)
    runs = [r for r in np.split(np.arange(len(g)), np.flatnonzero(np.diff(g.astype(int))) + 1) if g[r[0]]]      # NaN rows separate disconnected pieces
    pieces = [_densify(ic[r], im[r]) for r in runs]
    dc, dm = np.concatenate([p[0] for p in pieces]), np.concatenate([p[1] for p in pieces])
    d = np.sqrt((c[ok, None] - dc[None, :]) ** 2 + (m[ok, None] - dm[None, :]) ** 2).min(axis=1)
    return dict(n=int(ok.sum()), median=float(np.median(d)), rms=float(np.sqrt(np.mean(d ** 2))), frac_near=float((d <= near).mean()), near=near)


def galactic_b_deg(ra_deg, dec_deg) -> np.ndarray:
    """Galactic latitude b (deg) from ICRS RA/Dec (deg): sin b = sin(dec) sin(dec_NGP) + cos(dec) cos(dec_NGP) cos(ra - ra_NGP). TERMINOLOGY: NGP = north Galactic pole."""
    ra, de = np.radians(np.asarray(ra_deg, float)), np.radians(np.asarray(dec_deg, float))
    a0, d0 = np.radians(NGP_RA_DEG), np.radians(NGP_DEC_DEG)
    return np.degrees(np.arcsin(np.clip(np.sin(de) * np.sin(d0) + np.cos(de) * np.cos(d0) * np.cos(ra - a0), -1, 1)))


def dust_warning(df: pd.DataFrame, source: str | None, corrected: bool = False) -> str | None:
    """Warning text when an SFD-based E(B-V) is used at |b| < DUST_WARN_B_DEG, else None. Additive (never changes a number).
    WORKFLOW: 1) only for SFD-derived E(B-V) (mode/source not 'fixed'/'free'/'bayestar'); 2) b from the median member position; 3) |b| < DUST_WARN_B_DEG -> text.
    corrected = the value was already scaled to the cluster distance (dust_factor)."""
    src = (source or '').lower()
    if src.startswith(('fixed', 'free', 'bayestar')) or COL['ra'] not in df or COL['dec'] not in df:
        return None
    b = float(galactic_b_deg(_ra_median(df[COL['ra']]), np.nanmedian(df[COL['dec']])))
    if not np.isfinite(b) or abs(b) >= DUST_WARN_B_DEG:
        return None
    what = ('The SFD value was scaled to the cluster distance with an average dust layer; this close to the plane real clouds differ from it by a factor of ~2.'
            if corrected else 'The SFD value is the total Galactic column and can be several times larger than the cluster reddening '
            '(NGC 2910, b = -1.2: SFD A_V 5.0 vs CMD-fitted 0.75).')
    return (f'DUST WARNING: |b| = {abs(b):.1f} deg (< {DUST_WARN_B_DEG:g}). {what} Check A_V with the likelihood fit '
            "(dust_source='free') or type a literature E(B-V); until then read masses, A_G and IMF slopes as relative, not absolute.")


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


def ml_mass(lum: np.ndarray) -> np.ndarray:
    """Piecewise MS mass-luminosity: L=0.23M^2.3 (<0.43), M^4 (0.43-2), 1.4M^3.5 (>2). Fallback only."""
    lum = np.asarray(lum, float)
    out = np.full(lum.shape, np.nan)
    ok = lum > 0
    lo, mid, hi = ok & (lum < 0.033), ok & (lum >= 0.033) & (lum < 16), ok & (lum >= 16)
    out[lo] = (lum[lo] / 0.23) ** (1 / 2.3)
    out[mid] = lum[mid] ** 0.25
    out[hi] = (lum[hi] / 1.4) ** (1 / 3.5)
    return out


def approx_mass(mg, color):
    mbol = mg + (-0.012 - 0.25 * color - 0.15 * color ** 2)
    return ml_mass(10 ** (0.4 * (4.74 - mbol)))


def derive_columns(df: pd.DataFrame, mg_col='M_G_corr', col_col='bp_rp_corr', iso: pd.DataFrame | None = None) -> pd.DataFrame:
    """Star_Type (+ MC_Mass: isochrone-MS interpolation, else L(M) fallback). User-supplied values are kept."""
    d = df.copy()
    mg, c = d[mg_col].to_numpy(float), d[col_col].to_numpy(float)
    if 'Star_Type' in d and d.get('Star_Type_src', pd.Series(['user'] * len(d))).ne('auto').all() and d['Star_Type'].isin(
            ['Main Sequence', 'Pre-Main Sequence', 'White Dwarf', 'Red Giant / Supergiant']).all():
        d['Star_Type_src'] = 'user'
    else:
        d['Star_Type'] = [classify_star(a, b) for a, b in zip(mg, c)]
        d['Star_Type_src'] = 'auto'
    d['type of stars'] = d['Star_Type']
    given = next((k for k in ('MC_Mass', 'Mass', 'mass') if k in d.columns), None)
    if given is not None and not (d.get('MC_Mass_src', pd.Series(['user'] * len(d))) == 'approx_ML').any() \
            and not (d.get('MC_Mass_src', pd.Series([''] * len(d))) == 'isochrone').any():
        d['MC_Mass'] = pd.to_numeric(d[given], errors='coerce')
        d['MC_Mass_src'] = 'user'
        d['Mass_quality'] = np.where(np.isfinite(d['MC_Mass']), 'ok', 'approx')
        return d
    mass = np.full(len(d), np.nan)
    src = np.array(['approx_ML'] * len(d), dtype=object)
    lab = np.full(len(d), -1)
    if iso is not None and len(iso) and 'label' in iso:
        mass, lab, _ = isochrone_masses(mg, c, iso)
        wd = (d['Star_Type'] == 'White Dwarf').to_numpy()                 # a white dwarf is not on the isochrone: its M_G crossing is a red dwarf's
        mass[wd] = np.nan
        src[np.isfinite(mass)] = 'isochrone'
    miss = ~np.isfinite(mass)
    mass[miss] = approx_mass(mg[miss], c[miss])
    d['MC_Mass'] = np.round(mass, 4)
    d['MC_Mass_src'] = src
    # quality flag: 'ok' = mass read off the PARSEC main sequence; 'approx' = L(M) fallback (outside the isochrone / no isochrone),
    # which ignores age, metallicity and PMS contraction and is NOT fit for an IMF slope
    evolved = d['Star_Type'].isin(EVOLVED_TYPES).to_numpy() & (lab < EVOLVED_MIN_LABEL)   # giants are fine once they are read off the giant branch
    d['Mass_quality'] = np.where(np.isin(src, MASS_QUALITY_OK) & ~evolved, 'ok', 'approx')
    if iso is not None and len(iso) and 'logAge' in iso and float(iso['logAge'].iloc[0]) > PMS_MAX_LOGAGE and (d['Star_Type_src'] == 'auto').all():
        d.loc[d['Star_Type'] == 'Pre-Main Sequence', ['Star_Type', 'type of stars']] = 'Main Sequence'   # too old: the colour rule caught ordinary red dwarfs
    return d


# ====================================================================================================
# from starnest/paper_figures.py
# ====================================================================================================


_LOCK_paper_figures = threading.Lock()                                    # matplotlib settings are global: one figure at a time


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
    with _LOCK_paper_figures, matplotlib.rc_context(PAPER_STYLE):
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
    with _LOCK_paper_figures, matplotlib.rc_context(PAPER_STYLE):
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


def cmd_traces(stars, iso_plot=None, iso_label: str = 'PARSEC', reddened: bool = True) -> tuple:
    """Colour-magnitude diagram with isochrone. stars: table of the isochrone step; iso_plot: isochrone rows to draw (Gmag, G_BPmag, G_RPmag)."""
    cx, my = ('bp_rp_obs', 'M_G_obs') if reddened else ('bp_rp_corr', 'M_G_corr')
    ok = stars['bprp_corr_ok'].to_numpy(bool) if 'bprp_corr_ok' in stars else np.ones(len(stars), bool)
    kind = stars['Star_Type'].to_numpy() if 'Star_Type' in stars else np.full(len(stars), 'Members')
    tr = [dict(x=stars.loc[m, cx].to_numpy(float), y=stars.loc[m, my].to_numpy(float), mode='markers', name=f'{n} ({int(m.sum())})')
          for n, m in [('colour out of range', ~ok)] + [(k, ok & (kind == k)) for k in dict.fromkeys(kind)] if m.any()]
    if iso_plot is not None and len(iso_plot):
        tr.append(dict(x=(iso_plot['G_BPmag'] - iso_plot['G_RPmag']).to_numpy(float), y=iso_plot['Gmag'].to_numpy(float), mode='lines', name=iso_label))
    lay = dict(xaxis=dict(title='(G_BP - G_RP) observed (mag)' if reddened else '(G_BP - G_RP)₀ (mag)'),
               yaxis=dict(title='M_G = G - DM (mag, not de-reddened)' if reddened else 'M_G (mag)', autorange='reversed'))
    return tr, lay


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
# from starnest/steps/extinction.py
# ====================================================================================================


def run_extinction(members, ebv=E_BV, plx_zp: float = PARALLAX_ZERO_POINT, scale_dust: bool = SCALE_DUST, photsys: str | None = None, law: str | None = None) -> tuple:
    """members: DataFrame. Returns (table with the corrected columns, meta)."""
    ps, why, warn = resolve_photsys(photsys, None, members.columns)
    mode = {'irsa': 'irsa_table'}.get(str(ebv), str(ebv))
    typed = None if mode in ('irsa_table', 'center', 'per_star') else float(ebv)
    d, meta = apply_extinction(members, mode=mode if typed is None else 'fixed', ebv_fixed=typed, plx_zp=plx_zp, photsys=ps, law=law, distance_corr=scale_dust)
    meta.update(photsys=ps, photsys_reason=why, photsys_warning=warn, plx_zp=plx_zp, A_V_map=AV_PER_EBV * meta['E_BV_map'])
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


# ====================================================================================================
# this step
# ====================================================================================================


def run(members, log_age: float, mh: float = METALLICITY, ebv=E_BV, isochrone: str = ISOCHRONE_FILE, handling: str = HANDLING, **extinction_options) -> dict:
    """members: DataFrame. Returns dict(stars, isochrone (as plotted), isochrone0 (without dust), meta, fit, raw)."""
    if not LOGAGE_FLOOR <= log_age <= LOGAGE_CEIL:
        raise ValueError(f'logAge must lie between {LOGAGE_FLOOR} and {LOGAGE_CEIL} (got {log_age}).')
    d, m = run_extinction(members, ebv, **extinction_options)
    av, raw, notes = round(m['A_V_mean'], 3) if handling == 'reddened' else 0.0, None, []
    if isochrone:
        iso0 = read_isochrone(isochrone, log_age)
        iso = redden(iso0, av, m['photsys'], m['ext_law'])
        source = os.path.basename(isochrone)
    else:
        r0 = get_parsec(round(log_age, 4), round(mh, 4), 0.0, photsys=m['photsys'])
        r = get_parsec(round(log_age, 4), round(mh, 4), av, photsys=m['photsys']) if av > 0.0005 else r0
        iso0, iso, raw, source = r0['iso'], r['iso'], r0['raw'], f'CMD {CMD_VERSION}'
        if av > 0.0005:
            c = check_reddening_shift(iso0, iso, av)
            notes += [c['message']] if c['ok'] is False else []
    stars = derive_columns(d, iso=iso0)
    stars['E_BV_used'] = m['E_BV_mean']
    cx, my = ('bp_rp_obs', 'M_G_obs') if handling == 'reddened' else ('bp_rp_corr', 'M_G_corr')
    line = iso_for_plot(iso)
    ok = stars['bprp_corr_ok'].to_numpy(bool) & stars['phot_ok'].to_numpy(bool) & (stars['Star_Type'] != 'White Dwarf').to_numpy(bool)
    fit = fit_quality(stars.loc[ok, cx], stars.loc[ok, my], (line['G_BPmag'] - line['G_RPmag']).to_numpy(float), line['Gmag'].to_numpy(float))
    m.update(logAge=log_age, MH=mh, handling=handling, isochrone_source=source)
    return dict(stars=stars, isochrone=iso, isochrone0=iso0, line=line, meta=m, fit=fit, raw=raw, notes=notes)


def main(argv=None):
    ap = options(__doc__, 'members CSV', INPUT_FILE)
    ap.add_argument('--age', type=float, default=LOG_AGE, help='log10(age / yr)')
    ap.add_argument('--mh', type=float, default=METALLICITY, help='[M/H]')
    ap.add_argument('--isochrone', default=ISOCHRONE_FILE, help='isochrone file (A_V = 0); empty = download')
    ap.add_argument('--handling', default=HANDLING, choices=('reddened', 'intrinsic'), help='dust on the isochrone or off the stars')
    add_options(ap)
    a = ap.parse_args(argv)
    if not a.input or a.age is None:
        ap.error('needs an input file and --age')
    name = a.name or cluster_name(a.input)
    r = run(pd.read_csv(a.input), a.age, a.mh, a.ebv, a.isochrone, a.handling, plx_zp=zero_point(a.plx_zp, a.input, name), scale_dust=a.scale_dust, photsys=a.photsys, law=a.ext_law)
    s, m, f = r['stars'], r['meta'], r['fit']
    t = show(f'Isochrone: {name}', summary_rows(m) + [('logAge', a.age), ('MH', a.mh), ('handling', a.handling), ('isochrone', m['isochrone_source'])]
             + [(k, int(v)) for k, v in s['Star_Type'].value_counts().items()]
             + [('stars with a mass from the isochrone', int((s['Mass_quality'] == 'ok').sum())), ('lowest mass', float(s['MC_Mass'].min()), 'Msun'), ('highest mass', float(s['MC_Mass'].max()), 'Msun'),
                ('median distance to the line', f['median'], 'mag'), (f"stars within {f['near']} mag of the line", 100 * f['frac_near'], '%')])
    say(m.get('irsa_fallback'), m['photsys_warning'], *r['notes'], dust_warning(s, m['mode'], m['dust_corrected']))
    write(s, a.out, f'{name}_stars.csv')
    write(r['isochrone0'], a.out, f'{name}_isochrone_intrinsic.csv')
    write(r['isochrone'], a.out, f'{name}_isochrone_plotted.csv')
    write(t, a.out, f'{name}_isochrone_summary.csv')
    if r['raw']:
        with open(os.path.join(a.out, f'{name}_PARSEC_{m["photsys"]}.dat'), 'wb') as fh:
            fh.write(r['raw'])
    write_figures({'plot-cmd-iso': cmd_traces(s, r['line'], f'PARSEC (logAge = {a.age}, [M/H] = {a.mh})', a.handling == 'reddened')}, a.out, name, a.journal, a.fig_width, a.formats)


if __name__ == '__main__':
    finish(main)
