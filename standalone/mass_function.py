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

ONE FILE, NOTHING ELSE OF STARNEST NEEDED: copy it, install the packages, run it.
  pip install matplotlib numpy pandas pillow scipy
  python mass_function.py --help            all options;  in Python or a notebook:  from mass_function import run
Settings: RUN SETTINGS (your data) and METHOD SETTINGS (thresholds) below. Made from the package StarNest by tools/build_standalone.py (source: starnest/steps/mass_function.py).
"""
from __future__ import annotations

from dataclasses import dataclass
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
from scipy.integrate import trapezoid
import matplotlib
import numpy as np
import pandas as pd

# ===================== GLOBAL CONFIGURATION: RUN SETTINGS (change these) =====================
INPUT_FILE = ''                     # CSV with one mass per star (Msun)
MASS_COLUMN = ''                    # '' = MC_Mass, Mass or mass
MIN_MASS = None                     # completeness limit (Msun); None = measured
METHOD = 'mle'                      # mle | binned
BINS = None                         # None = chosen from the number of stars
OUT_FOLDER = 'starnest_output'
FIGURE_FORMATS = ('pdf',)               # pdf, eps, tiff, png

# ===================== GLOBAL CONFIGURATION: METHOD SETTINGS (same values as the web app) =====================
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
# --- imf ---
FIT_MIN_LOGM = -0.7            # completeness limit, log10(M/Msun) (~0.2 Msun)
N_BINS = None                  # None -> min(15, max(8, ceil(log2(N)+1)))
M_MIN_FLOOR, M_MAX_CAP = 0.08, 50.0
MIN_MASSES = 20
N_CURVE_POINTS = 800
METHOD_imf = 'mle'                 # 'mle' (truncated power law, default) | 'binned' (weighted line fit in log-log)
ALPHA_BOUNDS = (-10.0, 15.0)   # search interval for the MLE slope alpha (dN/dM ~ M^-alpha); Gamma = 1 - alpha. Wide on purpose: the truncated-power-law NLL is convex with an interior minimum for any sample that is not all one mass, so the bound should never bind (v1.0.0 used (0.5, 4.5) and pegged flat samples, e.g. Haffner 14)
ERR_DEGENERATE = 1e-6          # a bootstrap sigma(Gamma) below this means the resamples all landed on the same value (a boundary artefact), not a measurement
LOWER_EDGE_P_WARN = 0.01       # flag the fit when P(no star between m_min and the lowest fitted mass | fitted slope) is below this (diagnostic only, never changes the fit)
N_BOOT = 1000                  # bootstrap resamples for sigma(Gamma)
BOOT_SEED = 42
MIN_MASSES_MLE = 10            # smallest sample above the completeness limit for which the MLE is attempted
CASH_MIN_COUNT = 5             # any complete bin with n < this -> Cash statistic instead of Pearson chi2
N_SUBGRID = 40                 # trapezoid points per bin when integrating a model over a bin
INCLUDE_APPROX_ML = False      # True -> keep masses with MC_Mass_src == 'approx_ML' (L(M) fallback, not isochrone-based)
# --- extinction_isochrone ---
ISO_COLS = ['Gmag', 'G_BPmag', 'G_RPmag', 'Mass', 'logL', 'logTe', 'logg']
ISO_EXTRA = ['logAge', 'MH', 'Mini', 'label']          # kept if present in the download
ISO_NAME_ALIASES = {'Gmag': ['Gmag'], 'G_BPmag': ['G_BPmag', 'G_BPmag_bright', 'BPmag'],
                    'G_RPmag': ['G_RPmag', 'RPmag'], 'Mass': ['Mass'], 'logL': ['logL'],
                    'logTe': ['logTe'], 'logg': ['logg']}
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


def redden(iso: pd.DataFrame, av: float, photsys: str | None = None, law: str | None = None) -> pd.DataFrame:
    """Intrinsic isochrone -> the same isochrone behind av magnitudes of dust (columns Gmag, G_BPmag, G_RPmag; every point gets its own k)."""
    out = iso.copy()
    if av:
        kg, kb, kr = ratios((iso['G_BPmag'] - iso['G_RPmag']).to_numpy(float), float(av), photsys, law)
        out['Gmag'], out['G_BPmag'], out['G_RPmag'] = iso['Gmag'] + kg * av, iso['G_BPmag'] + kb * av, iso['G_RPmag'] + kr * av
    return out


# ====================================================================================================
# from starnest/imf.py
# ====================================================================================================


def phi_salpeter(m, alpha=2.35):
    """Salpeter (1955): dN/dlogM ~ M^(1-alpha)."""
    return np.asarray(m, float) ** (1.0 - alpha)


def phi_kroupa(m):
    """Kroupa (2001) broken power law in dN/dlogM form (exponents +1 vs dN/dM); continuous at 0.08 and 0.5."""
    m = np.atleast_1d(np.asarray(m, float))
    a1, a2, a3 = 0.3, 1.3, 2.3
    k2 = 0.08 ** (a2 - a1)
    k3 = k2 * 0.50 ** (a3 - a2)
    return np.where(m < 0.08, m ** (1 - a1), np.where(m < 0.5, k2 * m ** (1 - a2), k3 * m ** (1 - a3)))


def phi_chabrier(m, alpha=2.3):
    """Chabrier (2003): log-normal (mc=0.08, sigma=0.69 dex) below 1 Msun, power law above, continuous at 1."""
    m = np.atleast_1d(np.asarray(m, float))
    mc, sigma = 0.08, 0.69
    low = 0.158 * np.exp(-0.5 * (np.log10(np.minimum(m, 1.0)) - np.log10(mc)) ** 2 / sigma ** 2)
    a_high = 0.158 * np.exp(-0.5 * (0.0 - np.log10(mc)) ** 2 / sigma ** 2)
    return np.where(m <= 1.0, low, a_high * m ** (1 - alpha))


MODELS = {'Salpeter': phi_salpeter, 'Kroupa': phi_kroupa, 'Chabrier': phi_chabrier}


@dataclass
class IMFResult:
    bins: pd.DataFrame            # per-bin table (all bins; 'complete' flags fit bins)
    chi2: pd.DataFrame            # Model, red_chi2, dof
    curves: dict                  # {'logM': array, 'Salpeter': array, ...} scaled dN/dlogM
    meta: dict


def build_mass_sample(primary_masses, companion_masses=None) -> np.ndarray:
    """Concatenate primaries + companions (>0), drop non-finite / non-positive."""
    p = np.asarray(primary_masses, float)
    if companion_masses is not None:
        c = np.asarray(companion_masses, float)
        p = np.concatenate([p, c[np.isfinite(c) & (c > 0)]])
    return p[np.isfinite(p) & (p > 0)]


def g_limit_to_mass(g_lim: float, dm: float, a_g: float, ms_iso: pd.DataFrame) -> dict:
    """Convert an observed completeness limit G_lim into a mass limit on the isochrone.
    TERMINOLOGY: g_lim = faintest complete apparent G (mag); dm = distance modulus; a_g = one extinction in G for all masses, or 0 when ms_iso is already
    reddened point by point (ext_law.redden, what the app does); ms_iso = PARSEC table with Gmag (absolute), Mass and optional label (0 PMS, 1 MS).
    M_G = g_lim - dm - a_g is the absolute magnitude of the faintest complete star.
    WORKFLOW: 1) keep label 0/1 rows, order by mass; 2) m_min = the mass above which EVERY star is brighter than M_G (start at the massive end, stop at the
    first point fainter than the limit, interpolate there); 3) flag if M_G lies outside the tabulated range (then the limit is only a bound)."""
    ms = ms_iso[ms_iso['label'].isin([0, 1])] if 'label' in ms_iso else ms_iso
    ms = ms.sort_values('Mass')
    if len(ms) < 4:
        raise ValueError('Isochrone has too few main-sequence rows to convert G_lim to a mass.')
    g, m = ms['Gmag'].to_numpy(float), ms['Mass'].to_numpy(float)
    m_g = float(g_lim - dm - a_g)
    faint = np.flatnonzero(g > m_g)
    if not len(faint):
        val = float(m[0])
    elif faint[-1] == len(m) - 1:
        val = float(m[-1])
    else:
        k = faint[-1]
        val = float(m[k] + (m_g - g[k]) / (g[k + 1] - g[k]) * (m[k + 1] - m[k]))
    return dict(m_min=val, logm=float(np.log10(val)), M_G_lim=m_g, clipped=bool(m_g < g.min() or m_g > g.max()))


def wls_slope(x, y, sig):
    """Poisson-weighted line fit y = icpt + slope*x. Returns (slope, icpt, r2, se); se is inflated by sqrt(chi2_nu) when chi2_nu > 1."""
    x, y, sig = map(np.asarray, (x, y, sig))
    w = np.where(sig > 0, 1 / np.where(sig > 0, sig, 1) ** 2, 0.0)
    n = len(x)
    mx, my = np.sum(w * x) / w.sum(), np.sum(w * y) / w.sum()
    sxx, sxy, syy = np.sum(w * (x - mx) ** 2), np.sum(w * (x - mx) * (y - my)), np.sum(w * (y - my) ** 2)
    slope = sxy / sxx if sxx > 0 else 0.0
    icpt = my - slope * mx
    chi2r = np.sum(w * (y - icpt - slope * x) ** 2) / (n - 2) if n > 2 else 1.0
    se = float(np.sqrt(max(1.0, chi2r) / sxx)) if sxx > 0 else 0.0
    r2 = sxy ** 2 / (sxx * syy) if sxx > 0 and syy > 0 else 0.0
    return float(slope), float(icpt), float(r2), se


def _log_norm(alpha, lo, hi):
    """ln of I(alpha) = integral_lo^hi m^-alpha dm = (hi^b - lo^b)/b, b = 1-alpha (b -> 0 limit: ln(hi/lo))."""
    b = 1.0 - np.asarray(alpha, float)
    big_l = np.log(hi / lo)
    small = np.abs(b) < 1e-8
    bs = np.where(small, 1.0, b)
    return np.where(small, np.log(big_l), b * np.log(lo) + np.log(np.expm1(bs * big_l) / bs))


def _mle_alpha(n: int, sum_ln_m: float, lo: float, hi: float, bounds=ALPHA_BOUNDS) -> float:
    """Truncated power law dN/dM = A m^-alpha on [lo, hi]. NLL(alpha) = n*ln I(alpha) + alpha*sum(ln m); depends on the data only through
    (n, sum ln m), which makes the bootstrap cheap."""
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(lambda a: n * float(_log_norm(a, lo, hi)) + a * sum_ln_m, bounds=bounds, method='bounded',
                        options=dict(xatol=1e-8))
    return float(r.x)


def _alpha_sigma_fisher(n: int, lo: float, hi: float, alpha: float) -> float:
    """Asymptotic sigma(alpha) = 1 / sqrt(n I1), I1 = d2 ln I(alpha) / d alpha2 = Var_model[ln m] (Fisher information of one star). Deterministic cross-check
    of the bootstrap; also valid when the bootstrap collapses. Central second difference of _log_norm."""
    h = 1e-3
    f = lambda a: float(_log_norm(a, lo, hi))
    i1 = (f(alpha + h) - 2.0 * f(alpha) + f(alpha - h)) / h ** 2
    return float(1.0 / np.sqrt(n * i1)) if i1 > 0 else float('nan')


def _lower_edge_p(n: int, lo: float, m_obs: float, hi: float, alpha: float) -> float:
    """P(no star falls in [lo, m_obs)) if n stars follow the fitted truncated power law on [lo, hi] = (1 - F)^n, F = model fraction in that gap.
    TERMINOLOGY: a lower truncation `lo` far below the data leaves an empty stretch of mass range; the MLE then bends alpha to make that stretch
    improbable, so Gamma stops describing the stars. A tiny value here = the limit is not where the data start (diagnostic, not a fit parameter)."""
    if m_obs <= lo * (1 + 1e-9):
        return 1.0
    f = float(np.exp(_log_norm(alpha, lo, m_obs) - _log_norm(alpha, lo, hi)))
    return float(np.exp(n * np.log1p(-min(f, 1 - 1e-12))))


def lower_edge_warning(mle: dict | None, source: str | None) -> str | None:
    """Human-readable warning when the MLE lower limit sits far below the lowest fitted mass, or when it is not a measured limit; else None."""
    if not mle:
        return None
    if mle.get('lower_edge_loose'):
        return (f"IMF lower limit {mle['m_min']:.2f} Msun ({source or 'unknown'}) lies far below the lowest mass in the fit sample ({mle['m_obs_min']:.2f} Msun): "
                f"P(no star in that gap | fitted slope) = {mle['lower_edge_p']:.1e}. Gamma then reflects the empty gap, not a mass-function slope.")
    if source and source != 'measured':
        return f"IMF lower limit {mle['m_min']:.2f} Msun is the '{source}' value, not a measured completeness limit."
    return None


def mle_slope(masses, m_min: float, m_max: float | None = None, bounds=ALPHA_BOUNDS, n_boot: int = N_BOOT,
              seed: int = BOOT_SEED) -> dict:
    """Maximum-likelihood slope of the mass function above the completeness limit.
    TERMINOLOGY: alpha = index of dN/dM ~ M^-alpha (Salpeter 2.35); Gamma = 1 - alpha = slope of log dN/dlogM (Salpeter -1.35);
    [m_min, m_max] = truncation interval (m_min = completeness limit, m_max = most massive star unless given); sigma = bootstrap std.
    WORKFLOW: 1) keep masses in [m_min, m_max]; 2) minimise the truncated-power-law NLL over alpha in `bounds`; 3) Gamma = 1 - alpha;
    4) resample the masses with replacement n_boot times (seeded), refit, sigma = std(Gamma); also gamma_err_fisher (asymptotic, deterministic) and
    err_degenerate (bootstrap sigma < ERR_DEGENERATE = collapsed onto a bound, so do not quote it); 5) intercept so that the fitted
    dN/dlogM = ln10 * A * M^Gamma integrates to the observed count (used to draw the line)."""
    m = np.asarray(masses, float)
    m = m[np.isfinite(m) & (m > 0)]
    hi = float(m.max() if m_max is None else m_max)
    m = m[(m >= m_min) & (m <= hi)]
    n = len(m)
    if n < MIN_MASSES_MLE or hi <= m_min:
        raise ValueError(f'MLE needs >= {MIN_MASSES_MLE} masses in [{m_min:.3f}, {hi:.3f}] Msun; found {n}.')
    ln_m = np.log(m)
    alpha = _mle_alpha(n, float(ln_m.sum()), m_min, hi, bounds)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = np.array([_mle_alpha(n, float(ln_m[i].sum()), m_min, hi, bounds) for i in idx])
    gam_b = 1.0 - boot
    a_norm = n / np.exp(_log_norm(alpha, m_min, hi))                      # A: integral of A m^-alpha over [lo, hi] = n
    g_err = float(np.std(gam_b, ddof=1))
    m_obs = float(m.min())
    lo_p = _lower_edge_p(n, m_min, m_obs, hi, alpha)
    return dict(method='mle', alpha=alpha, gamma=1.0 - alpha, gamma_err=g_err, gamma_err_fisher=_alpha_sigma_fisher(n, m_min, hi, alpha),
                err_degenerate=bool(g_err < ERR_DEGENERATE),
                intercept=float(np.log10(np.log(10.0) * a_norm)), m_min=float(m_min), m_max=hi, n=int(n), n_boot=int(n_boot),
                m_obs_min=m_obs, lower_edge_p=lo_p, lower_edge_loose=bool(lo_p < LOWER_EDGE_P_WARN),
                at_bound=bool(min(abs(alpha - bounds[0]), abs(alpha - bounds[1])) < 1e-4))


def _bin_integral(f, edges, n_sub: int = N_SUBGRID):
    """Integral of a model dN/dlogM shape over each log-mass bin (trapezoid on n_sub points per bin)."""
    x = np.linspace(edges[:-1], edges[1:], n_sub, axis=1)
    return trapezoid(f(10 ** x.ravel()).reshape(x.shape), x, axis=1)


def compute_imf(primary_masses, companion_masses=None, fit_min_logm: float = FIT_MIN_LOGM,
                n_bins: int | None = N_BINS, method: str = METHOD_imf, m_max: float | None = None,
                n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> IMFResult:
    """Mass function above the completeness limit and its comparison with Salpeter / Kroupa / Chabrier.
    TERMINOLOGY: method 'mle' = truncated power-law maximum likelihood (Gamma +- bootstrap sigma); 'binned' = Poisson-weighted line fit to
    log dN/dlogM; expected bin counts mu_b = scale * integral of the model over bin b; Cash C = 2 sum(mu - n + n ln(n/mu)).
    WORKFLOW: 1) bin log M; 2) mark bins complete above fit_min_logm; 3) model counts per bin by integration, scaled to the complete-range
    count; 4) Pearson chi2 (sigma = sqrt(n)) if every complete bin has n >= CASH_MIN_COUNT, else Cash; 5) slope by `method`
    (the binned slope is always reported in meta['binned'])."""
    if method not in ('mle', 'binned'):
        raise ValueError(f"method must be 'mle' or 'binned', got {method!r}")
    masses = build_mass_sample(primary_masses, companion_masses)
    if len(masses) < MIN_MASSES:
        raise ValueError(f'Only {len(masses)} valid masses; need >= {MIN_MASSES}.')
    nb = n_bins or min(15, max(8, int(np.ceil(np.log2(len(masses)) + 1))))
    m_lo, m_hi = max(M_MIN_FLOOR, masses.min() * 0.9), min(M_MAX_CAP, masses.max() * 1.1)
    if m_lo >= m_hi:
        raise ValueError('Degenerate mass range.')
    edges = np.linspace(np.log10(m_lo), np.log10(m_hi), nb + 1)
    w = float(np.diff(edges)[0])
    ctr = edges[:-1] + w / 2
    cnt, _ = np.histogram(np.log10(masses), bins=edges)
    valid = cnt > 0
    complete = edges[:-1] >= fit_min_logm - 1e-9      # the WHOLE bin must be above the completeness limit
    fit = valid & complete
    if fit.sum() < 3:
        raise ValueError(f'Only {fit.sum()} complete bins above logM={fit_min_logm}; lower the limit or add data.')

    dn = np.where(valid, cnt / w, np.nan)
    err = np.where(valid, np.sqrt(cnt) / w, np.nan)
    bins = pd.DataFrame({'logM_center': ctr, 'count': cnt, 'dN_dlogM': dn, 'dN_dlogM_err': err,
                         'log_dN': np.log10(dn), 'log_err': err / dn / np.log(10), 'complete': complete})

    n_fit = int(cnt[fit].sum())
    lm_all = np.linspace(edges[0], edges[-1], N_CURVE_POINTS)
    use_cash = bool((cnt[complete] < CASH_MIN_COUNT).any())
    n_c = cnt[complete].astype(float)
    curves, rows = {'logM': lm_all}, []
    for name, f in MODELS.items():
        integ = _bin_integral(f, edges)                          # model counts are INTEGRATED over each bin, not sampled at its centre
        scale = n_fit / integ[complete].sum()                    # fix the total on the complete range; shape is what is tested
        curves[name] = f(10 ** lm_all) * scale
        mu = integ[complete] * scale
        if use_cash:                                             # Poisson likelihood statistic, valid for small / empty bins
            nz = n_c > 0
            stat = 2.0 * float(np.sum(mu - n_c) + np.sum(n_c[nz] * np.log(n_c[nz] / mu[nz])))
        else:
            stat = float(np.sum((n_c - mu) ** 2 / n_c))
        dof = int(complete.sum() - 1)
        rows.append(dict(Model=name, red_chi2=stat / dof, dof=dof, stat='Cash' if use_cash else 'chi2'))

    cb = bins[valid & complete]
    b_slope, b_icpt, b_r2, b_se = wls_slope(cb['logM_center'], cb['log_dN'], cb['log_err'])
    binned = dict(gamma=b_slope, gamma_err=b_se, intercept=b_icpt, r2=b_r2)
    if method == 'mle':
        mle = mle_slope(masses, 10 ** fit_min_logm, m_max, n_boot=n_boot, seed=seed)
        main_fit = dict(gamma=mle['gamma'], gamma_err=mle['gamma_err'], intercept=mle['intercept'])
    else:
        mle, main_fit = None, dict(gamma=b_slope, gamma_err=b_se, intercept=b_icpt)
    meta = dict(n_masses=len(masses), n_bins=nb, bin_width_dex=w, n_fit_bins=int(fit.sum()),
                n_in_fit=n_fit, fit_min_logm=fit_min_logm, m_range=(float(m_lo), float(m_hi)),
                method=method, stat='Cash' if use_cash else 'chi2', binned=binned, mle=mle, **{f'fit_{k}': v for k, v in main_fit.items()})
    return IMFResult(bins, pd.DataFrame(rows), curves, meta)


def mass_sample(df: pd.DataFrame, include_approx_ml: bool = INCLUDE_APPROX_ML, mass_col: str = 'MC_Mass'):
    """Masses usable for the mass function. TERMINOLOGY: MC_Mass_src 'isochrone' = interpolated on the PARSEC main sequence,
    'user' = supplied by the user, 'approx_ML' = crude L(M) fallback (no isochrone) -> excluded unless include_approx_ml.
    WORKFLOW: 1) read MC_Mass; 2) drop approx_ML rows unless allowed; 3) return (masses, n_dropped_approx)."""
    if mass_col not in df:
        return np.array([]), 0
    m = df[mass_col].to_numpy(float)
    approx = (df['MC_Mass_src'] == 'approx_ML').to_numpy() if 'MC_Mass_src' in df else np.zeros(len(df), bool)
    if include_approx_ml:
        return m, 0
    return m[~approx], int((approx & np.isfinite(m)).sum())


# ====================================================================================================
# from starnest/extinction_isochrone.py
# ====================================================================================================


class CMDRequestError(RuntimeError):
    """Deterministic CMD / IRSA failure (bad parameters / unexpected page): NOT retried, so the shared server is not hammered."""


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


# ====================================================================================================
# from starnest/stars.py
# ====================================================================================================


def measured_mass_limit(g_lim: float, dm: float, a_v: float, iso0: pd.DataFrame, photsys: str | None = None, law: str | None = None) -> dict:
    """Faintest magnitude at which the sample is complete -> lowest complete mass. Every mass is dimmed by its own A_G before the comparison."""
    return g_limit_to_mass(g_lim, dm, 0.0, redden(iso0, a_v, photsys, law))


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


def imf_traces(res) -> tuple:
    """Mass function. res: IMFResult of compute_imf (bins, chi2, curves, meta)."""
    b, m = res.bins[res.bins['count'] > 0], res.meta
    tr = [dict(x=q['logM_center'].to_numpy(float), y=q['log_dN'].to_numpy(float), error_y=dict(array=q['log_err'].to_numpy(float)), mode='markers', name=n)
          for n, q in ((f"Complete (N={m['n_masses']}, {m['n_bins']} bins)", b[b['complete']]), ('incomplete (not fitted)', b[~b['complete']])) if len(q)]
    chi = res.chi2.set_index('Model')['red_chi2']
    with np.errstate(divide='ignore'):
        tr += [dict(x=res.curves['logM'], y=np.log10(np.maximum(res.curves[n], 1e-12)), mode='lines', name=f'{n} (χ²_ν={chi[n]:.1f})') for n in ('Salpeter', 'Kroupa', 'Chabrier')]
    half, c = m['bin_width_dex'] / 2, b[b['complete']]['logM_center']
    xf = np.array([c.min() - half, c.max() + half])
    tr.append(dict(x=xf, y=m['fit_gamma'] * xf + m['fit_intercept'], mode='lines', name=f"Empirical fit: Γ = {m['fit_gamma']:.2f} ± {m['fit_gamma_err']:.2f}"))
    y = b['log_dN'].to_numpy(float)
    lo, hi = float(y.min()) - 0.8, float(y.max()) + 0.8
    tr.append(dict(x=[m['fit_min_logm']] * 2, y=[lo, hi], mode='lines', name=f"Completeness limit (logM = {m['fit_min_logm']:.2f})"))
    return tr, dict(xaxis=dict(title='log₁₀(M / M☉)'), yaxis=dict(title='log₁₀(dN / dlog M)', range=[lo, hi]))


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


def star_masses(d, column: str = MASS_COLUMN) -> tuple:
    """(masses usable for a mass function, number of evolved stars left out, number of rough masses left out)"""
    col = column or next((c for c in ('MC_Mass', 'Mass', 'mass') if c in d), None)
    if col is None or col not in d:
        raise ValueError(f'no mass column found (columns: {list(d.columns)[:12]} ...): name it with --mass-column')
    k = d[~d['Star_Type'].isin(EVOLVED_TYPES)] if 'Star_Type' in d else d
    m, rough = mass_sample(k, mass_col=col)
    return m[np.isfinite(m) & (m >= M_MIN_FLOOR) & (m <= M_MAX_CAP)], len(d) - len(k), rough


def find_limit(path: str, name: str, min_mass: float | None = MIN_MASS, g_lim: float | None = None) -> tuple:
    """(limit in Msun, where it comes from). Order: typed mass; measured G_lim with the isochrone, DM and A_V of the earlier steps; default."""
    if min_mass is not None:
        return float(min_mass), 'typed'
    e = earlier(path, name, 'membership', 'isochrone')
    f = beside(path, name, 'isochrone_intrinsic.csv')
    g = g_lim if g_lim is not None else e.get('G_lim')
    if f and isinstance(g, float) and np.isfinite(g) and 'DM' in e:
        r = measured_mass_limit(g, e['DM'], e['A_V'], read_isochrone(f), e.get('photsys'), e.get('ext_law'))
        return r['m_min'], f"measured: G_lim = {g:g}" + (' (outside the isochrone: a bound, not a measurement)' if r['clipped'] else '')
    return 10 ** FIT_MIN_LOGM, 'default, NOT measured'


def run(masses, min_mass: float, method: str = METHOD, bins: int | None = BINS):
    """masses: array (Msun). Returns IMFResult (bins, chi2, curves, meta)."""
    return compute_imf(masses, None, fit_min_logm=math.log10(min_mass), n_bins=bins, method=method)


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
    say(lower_edge_warning(q['mle'], 'default' if src.startswith('default') else 'user' if src == 'typed' else 'measured'))
    write(r.bins, a.out, f'{name}_mass_function_bins.csv')
    write(t, a.out, f'{name}_mass_function_summary.csv')
    write_figures({'plot-imf': imf_traces(r)}, a.out, name, a.journal, a.fig_width, a.formats)


if __name__ == '__main__':
    finish(main)
