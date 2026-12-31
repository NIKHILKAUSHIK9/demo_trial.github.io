"""Unresolved binaries and total mass of a cluster, by comparison with a synthetic cluster (Monte Carlo).

TERMINOLOGY
  synthetic cluster : 10 000 single and binary stars drawn from the isochrone; every real star gets the masses of its nearest synthetic star.
  q                 : mass ratio of a binary, companion / primary.
  binary_prob       : share of Monte-Carlo runs in which the star was matched with a binary. It rests on the assumed binary share, it is not a detection.
  M_T               : total mass = observed stars and companions + unseen faint stars + white dwarfs + giants. The unseen part extrapolates the mass function.
WORKFLOW
  1) dust-free isochrone (pre-main sequence and main sequence) + dust; 2) synthetic cluster at the distance of the cluster; 3) nearest match in (G, BP-RP), repeated;
  4) masses, binary share; 5) slope above the completeness limit; 6) total mass; 7) tables.
EXAMPLE
  python binaries_total_mass.py UPK_185_stars.csv                 (uses the files of the earlier steps beside it)
  python binaries_total_mass.py stars.csv --isochrone iso.dat --dm 8.70 --av 0.38 --min-mass 0.35

ONE FILE, NOTHING ELSE OF STARNEST NEEDED: copy it, install the packages, run it.
  pip install numpy pandas scipy
  python binaries_total_mass.py --help            all options;  in Python or a notebook:  from binaries_total_mass import run
Settings: RUN SETTINGS (your data) and METHOD SETTINGS (thresholds) below. Made from the package StarNest by tools/build_standalone.py (source: starnest/steps/binaries_total_mass.py).
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
import warnings

from scipy.integrate import trapezoid
from scipy.spatial import cKDTree
import numpy as np
import pandas as pd

# ===================== GLOBAL CONFIGURATION: RUN SETTINGS (change these) =====================
INPUT_FILE = ''                     # <name>_stars.csv of isochrone_cmd.py (needs Gmag, BPmag, RPmag; Star_Type and MC_Mass are used for the giants)
ISOCHRONE_FILE = ''                 # '' = <name>_isochrone_intrinsic.csv beside the input
BINARY_FRACTION = 0.5         # assumed share of binaries
N_SYNTHETIC, N_RUNS = 10000, 50
SEED = 42
OUT_FOLDER = 'starnest_output'
FIGURE_FORMATS = ('pdf',)               # pdf, eps, tiff, png
MIN_MASS = None                     # completeness limit (Msun); None = measured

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
# --- imf ---
FIT_MIN_LOGM = -0.7            # completeness limit, log10(M/Msun) (~0.2 Msun)
ALPHA_BOUNDS = (-10.0, 15.0)   # search interval for the MLE slope alpha (dN/dM ~ M^-alpha); Gamma = 1 - alpha. Wide on purpose: the truncated-power-law NLL is convex with an interior minimum for any sample that is not all one mass, so the bound should never bind (v1.0.0 used (0.5, 4.5) and pegged flat samples, e.g. Haffner 14)
ERR_DEGENERATE = 1e-6          # a bootstrap sigma(Gamma) below this means the resamples all landed on the same value (a boundary artefact), not a measurement
LOWER_EDGE_P_WARN = 0.01       # flag the fit when P(no star between m_min and the lowest fitted mass | fitted slope) is below this (diagnostic only, never changes the fit)
N_BOOT = 1000                  # bootstrap resamples for sigma(Gamma)
BOOT_SEED = 42
MIN_MASSES_MLE = 10            # smallest sample above the completeness limit for which the MLE is attempted
# --- extinction_isochrone ---
PHOTSYSTEMS = {                # key -> form value (copied from the CMD 3.9 form: the DR4 table has NO 'YBC_' prefix), text the server must echo, labels
    'gaiaEDR3': dict(file='YBC_tab_mag_odfnew/tab_mag_gaiaEDR3.dat', echo='Gaia EDR3', short='Gaia EDR3 = DR3', label='Gaia EDR3 = Gaia DR3 photometry, Vega'),
    'gaiaDR4': dict(file='tab_mag_odfnew/tab_mag_gaiaDR4.dat', echo='Gaia DR4', short='Gaia DR4', label='Gaia DR4 photometry, Vega (DR4 passbands)')}
PHOTSYS_BY_RELEASE = {'DR3': 'gaiaEDR3', 'DR4': 'gaiaDR4'}   # used by photsys = 'auto'
PHOTSYS = 'gaiaEDR3'                                  # default of the Python functions when no system is given
ISO_COLS = ['Gmag', 'G_BPmag', 'G_RPmag', 'Mass', 'logL', 'logTe', 'logg']
ISO_EXTRA = ['logAge', 'MH', 'Mini', 'label']          # kept if present in the download
ISO_NAME_ALIASES = {'Gmag': ['Gmag'], 'G_BPmag': ['G_BPmag', 'G_BPmag_bright', 'BPmag'],
                    'G_RPmag': ['G_RPmag', 'RPmag'], 'Mass': ['Mass'], 'logL': ['logL'],
                    'logTe': ['logTe'], 'logg': ['logg']}
# --- binaries ---
N_SYNTH = 10000                 # synthetic systems per Monte-Carlo realisation
F_BIN = 0.5                     # assumed binary fraction of the synthetic population
N_MC = 50                       # Monte-Carlo realisations (fresh synthetic cluster each time)
BIN_SEED = 42
M_SYNTH_RANGE = None            # (lo, hi) Msun for primaries; None -> the isochrone's own mass range
BINARY_VOTE_FRAC = 0.5          # is_binary if more than this fraction of matches carried a companion
MATCH_MAX_DIST = 0.5            # mag; a star whose best match is farther than this (median over N_MC) gets NaN masses
BAND_COLUMNS = ('Gmag', 'BPmag', 'RPmag')                 # observed photometry
USE_PHOT_ERRORS = True          # when the star table has e_Gmag / e_BPmag / e_RPmag (DR4 archive files), match with error-weighted distances
PHOT_ERR_COLUMNS = ('e_Gmag', 'e_BPmag', 'e_RPmag')       # per-band magnitude errors, same order as BAND_COLUMNS
PHOT_ERR_FLOOR = 0.01           # mag; added in quadrature to every per-band error (calibration + intrinsic scatter), so tiny S/N errors cannot make the match brittle
MATCH_CHUNK = 100               # stars per block in the error-weighted search (memory: chunk x N_SYNTH x 3 floats)
ISO_COLUMNS = ('Gmag', 'G_BPmag', 'G_RPmag')              # PARSEC absolute magnitudes (CMD, Gaia EDR3 or DR4 Vega: same column names)
M_UNSEEN_FLOOR = 0.09           # Msun: hydrogen-burning limit; the fitted MF is integrated down to here
M_BREAK = 0.5                   # Msun: below this the mass function is flatter (Kroupa 2001)
ALPHA_LOW = 1.3                 # dN/dM slope below M_BREAK
WD_PROGENITOR_MAX = 8.2         # Msun: above this the remnant is not a WD (Cummings et al. 2018 range)
# Cummings et al. (2018, ApJ 866, 21) piecewise-linear IFMR: (M_i_lo, M_i_hi, slope, intercept) -> M_f = slope*M_i + intercept
IFMR_PIECES = ((0.87, 2.8, 0.0873, 0.476), (2.8, 3.65, 0.181, 0.210), (3.65, 8.2, 0.0835, 0.565))   # PARSEC-based set, all three pieces
N_INTEGRATION = 2000            # points for the numerical mass integrals
# --- stars ---
EVOLVED_TYPES = {'White Dwarf', 'Red Giant / Supergiant'}      # masses from L(M)/MS-interp invalid for these
# --- paper_figures ---
JOURNALS = {'mnras': dict(label='MNRAS', single=84.0, double=178.0), 'apj': dict(label='ApJ / AAS', single=85.0, double=180.0)}   # figure widths (mm)
PAPER_JOURNAL, PAPER_WIDTH = 'mnras', 'single'
PAPER_FORMATS = ('pdf', 'eps', 'tiff', 'png')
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


def phi_chabrier(m, alpha=2.3):
    """Chabrier (2003): log-normal (mc=0.08, sigma=0.69 dex) below 1 Msun, power law above, continuous at 1."""
    m = np.atleast_1d(np.asarray(m, float))
    mc, sigma = 0.08, 0.69
    low = 0.158 * np.exp(-0.5 * (np.log10(np.minimum(m, 1.0)) - np.log10(mc)) ** 2 / sigma ** 2)
    a_high = 0.158 * np.exp(-0.5 * (0.0 - np.log10(mc)) ** 2 / sigma ** 2)
    return np.where(m <= 1.0, low, a_high * m ** (1 - alpha))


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


# ====================================================================================================
# from starnest/extinction_isochrone.py
# ====================================================================================================


class CMDRequestError(RuntimeError):
    """Deterministic CMD / IRSA failure (bad parameters / unexpected page): NOT retried, so the shared server is not hammered."""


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
# from starnest/binaries.py
# ====================================================================================================


def _chabrier_inverse_sampler(lo: float, hi: float, n_grid: int = 4000):
    """Inverse-CDF table of the Chabrier (2003) IMF in log mass: returns f(u) -> mass for u~U(0,1).
    Why log-mass: imf.phi_chabrier is dN/dlogM, so the CDF must be taken in log10 M, not in M."""
    lm = np.linspace(np.log10(lo), np.log10(hi), n_grid)
    cdf = np.cumsum(phi_chabrier(10 ** lm))
    cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0])
    return lambda u: 10 ** np.interp(u, cdf, lm)


def _iso_tables(iso: pd.DataFrame):
    """Sorted (mass, G, BP, RP) arrays of the intrinsic isochrone for mass -> absolute magnitude interpolation."""
    need = ['Mass', *ISO_COLUMNS]
    miss = [c for c in need if c not in iso]
    if miss:
        raise ValueError(f'Isochrone is missing columns: {miss}')
    t = iso[need].dropna().sort_values('Mass')
    if len(t) < 4:
        raise ValueError('Isochrone has too few rows to build a synthetic cluster.')
    return t['Mass'].to_numpy(float), [t[c].to_numpy(float) for c in ISO_COLUMNS]


def build_synthetic(iso: pd.DataFrame, dm: float, a_g: float, a_bp: float, a_rp: float, n: int = N_SYNTH, f_bin: float = F_BIN,
                    rng: np.random.Generator | None = None, m_range=M_SYNTH_RANGE) -> pd.DataFrame:
    """One synthetic cluster in the OBSERVED (G, BP, RP) plane.
    TERMINOLOGY: dm = distance modulus; a_g / a_bp / a_rp = extinction per band (mag); m1, m2 = primary / companion mass; q = m2/m1.
    WORKFLOW: 1) draw m1 from the Chabrier IMF over the isochrone mass range; 2) a fraction f_bin gets m2 ~ U(0, m1);
    3) interpolate absolute magnitudes of m1 and m2 (companions below the isochrone's lowest mass give NO light -- they are too faint to
    matter and extrapolating would invent flux); 4) add fluxes, back to magnitudes; 5) add DM and per-band extinction."""
    rng = rng or np.random.default_rng(BIN_SEED)
    mass, mags = _iso_tables(iso)
    lo, hi = m_range if m_range else (float(mass.min()), float(mass.max()))
    m1 = _chabrier_inverse_sampler(lo, hi)(rng.random(n))
    is_bin = rng.random(n) < f_bin
    m2 = np.where(is_bin, rng.random(n) * m1, 0.0)
    shifts = (dm + a_g, dm + a_bp, dm + a_rp)
    out = {'m1': m1, 'm2': m2, 'q': np.where(m1 > 0, m2 / m1, 0.0)}
    for name, col, sh in zip(BAND_COLUMNS, mags, shifts):
        f1 = 10 ** (-0.4 * np.interp(m1, mass, col))
        f2 = np.where(m2 >= mass.min(), 10 ** (-0.4 * np.interp(np.maximum(m2, mass.min()), mass, col)), 0.0)
        out[name] = -2.5 * np.log10(f1 + f2) + sh                # flux addition: two stars unresolved = one brighter point
    return pd.DataFrame(out)


def phot_errors_available(obs: pd.DataFrame) -> int:
    """Number of stars with a finite error in all three bands (0 when the table has no e_* columns, e.g. VizieR DR3)."""
    if any(c not in obs for c in PHOT_ERR_COLUMNS):
        return 0
    return int(np.isfinite(obs[list(PHOT_ERR_COLUMNS)].to_numpy(float)).all(axis=1).sum())


def _weighted_nearest(X: np.ndarray, sig: np.ndarray, Y: np.ndarray):
    """Nearest synthetic system per star under a per-star, per-band weighted distance sum_b ((x_b - y_b)/s_b)^2.
    Returns (index, plain Euclidean distance in mag to that system). Blocks of MATCH_CHUNK stars keep memory bounded."""
    j = np.empty(len(X), int)
    for a in range(0, len(X), MATCH_CHUNK):
        z = (X[a:a + MATCH_CHUNK, None, :] - Y[None, :, :]) / sig[a:a + MATCH_CHUNK, None, :]
        j[a:a + MATCH_CHUNK] = np.argmin((z * z).sum(axis=2), axis=1)
    return j, np.sqrt(((X - Y[j]) ** 2).sum(axis=1))


def assign_masses(obs: pd.DataFrame, iso: pd.DataFrame, dm: float, a_g: float, a_bp: float, a_rp: float, n_synth: int = N_SYNTH,
                  f_bin: float = F_BIN, n_mc: int = N_MC, seed: int = BIN_SEED, use_phot_errors: bool | None = None) -> pd.DataFrame:
    """Per-star primary mass, companion mass, binary flag and mass ratio.
    TERMINOLOGY: see module header. Output columns: MC_Mass, MC_Mass_err, MC_CompMass, MC_CompMass_err, is_binary, q, binary_prob
    (fraction of the n_mc matches that were binaries), match_dist (median matching distance, mag).
    WORKFLOW: 1) for each of n_mc realisations build a synthetic cluster and a KD-tree on (G, BP, RP); 2) query every observed star;
    3) store M1, M2, q, distance; 4) median / std over realisations; 5) is_binary by majority vote; 6) NaN where match_dist > MATCH_MAX_DIST.
    ERRORS: with use_phot_errors (default USE_PHOT_ERRORS) and the columns e_Gmag / e_BPmag / e_RPmag, stars with finite errors are matched by the distance
    sum_b ((obs_b - syn_b) / sqrt(e_b^2 + PHOT_ERR_FLOOR^2))^2 instead of the plain Euclidean one, so a noisy band counts less. This is error-aware MATCHING,
    not noise added to the synthetic cluster. Without those columns (DR3) the original KD-tree path runs unchanged."""
    miss = [c for c in BAND_COLUMNS if c not in obs]
    if miss:
        raise ValueError(f'Members file missing photometry columns: {miss}')
    X = obs[list(BAND_COLUMNS)].to_numpy(float)
    ok = np.isfinite(X).all(axis=1)
    sig = None
    if (USE_PHOT_ERRORS if use_phot_errors is None else use_phot_errors) and phot_errors_available(obs):
        E = obs[list(PHOT_ERR_COLUMNS)].to_numpy(float)
        has_err = np.isfinite(E).all(axis=1)
        sig = np.sqrt(np.where(np.isfinite(E), E, 0.0) ** 2 + PHOT_ERR_FLOOR ** 2)
    rng = np.random.default_rng(seed)
    m1s, m2s, qs, ds = (np.full((n_mc, len(obs)), np.nan) for _ in range(4))
    for k in range(n_mc):
        syn = build_synthetic(iso, dm, a_g, a_bp, a_rp, n_synth, f_bin, rng)
        Y = syn[list(BAND_COLUMNS)].to_numpy(float)
        d, j = cKDTree(Y).query(X[ok])
        if sig is not None:                                          # error-aware stars: replace the plain match by the weighted one
            w = ok & has_err
            if w.any():
                jw, dw = _weighted_nearest(X[w], sig[w], Y)
                pos = np.flatnonzero(w[ok])
                j[pos], d[pos] = jw, dw
        m1s[k, ok], m2s[k, ok], qs[k, ok], ds[k, ok] = syn['m1'].to_numpy()[j], syn['m2'].to_numpy()[j], syn['q'].to_numpy()[j], d
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)          # all-NaN columns (unmatched stars) are expected and handled below
        prob = np.nanmean(m2s > 0, axis=0)
        q_bin = np.where(m2s > 0, qs, np.nan)
        out = pd.DataFrame({
            'MC_Mass': np.nanmedian(m1s, 0), 'MC_Mass_err': np.nanstd(m1s, 0, ddof=1),
            'MC_CompMass': np.nanmedian(m2s, 0), 'MC_CompMass_err': np.nanstd(m2s, 0, ddof=1),
            'is_binary': prob > BINARY_VOTE_FRAC, 'q': np.nanmedian(q_bin, 0), 'binary_prob': prob,
            'match_dist': np.nanmedian(ds, 0)}, index=obs.index)
    out['q'] = out['q'].fillna(0.0)
    far = ~(out['match_dist'] <= MATCH_MAX_DIST)
    out.loc[far, ['q', 'binary_prob']] = np.nan
    out.loc[far, 'is_binary'] = False
    out.loc[far, ['MC_Mass', 'MC_Mass_err', 'MC_CompMass', 'MC_CompMass_err']] = np.nan   # no synthetic system resembles this star
    return out


def ifmr_cummings2018(m_init):
    """White-dwarf final mass from the progenitor mass (Cummings et al. 2018). Zero outside the tabulated range (no WD remnant)."""
    m = np.atleast_1d(np.asarray(m_init, float))
    out = np.zeros_like(m)
    for lo, hi, a, b in IFMR_PIECES:
        sel = (m >= lo) & (m < hi)
        out[sel] = a * m[sel] + b
    return out


def _powerlaw_norm(alpha: float, n: int, lo: float, hi: float) -> float:
    """A in dN/dM = A m^-alpha so that the integral over [lo, hi] equals n (same normalisation as imf.mle_slope)."""
    return float(n / np.exp(_log_norm(alpha, lo, hi)))


def _unseen(alpha: float, n_fit: int, m_min: float, m_max: float, floor: float) -> tuple:
    """(mass, number) of single stars in [floor, m_min]: fitted power law down to M_BREAK, then ALPHA_LOW (continuous at the junction)."""
    if m_min <= floor:
        return 0.0, 0.0
    a = _powerlaw_norm(alpha, n_fit, m_min, m_max)
    brk = max(min(M_BREAK, m_min), floor)
    mass = num = 0.0
    low = min(alpha, ALPHA_LOW)                                     # never steeper below the break than the fit itself
    for lo, hi, al, amp in ((brk, m_min, alpha, a), (floor, brk, low, a * brk ** (low - alpha))):
        if hi > lo:
            m = np.geomspace(lo, hi, N_INTEGRATION)
            mass += float(trapezoid(m * amp * m ** (-al), m))
            num += float(trapezoid(amp * m ** (-al), m))
    return mass, num


def wd_mass(alpha: float, n_fit: int, m_min: float, m_max: float, m_turnoff: float, m_prog_max: float = WD_PROGENITOR_MAX) -> float:
    """Mass locked in white dwarfs: stars born between the turn-off and m_prog_max have died; each leaves IFMR(m_i).
    WORKFLOW: 1) A from the fit; 2) integrate A m^-alpha over [m_turnoff, m_prog_max]; 3) weight by IFMR. Needs m_turnoff < m_prog_max."""
    if m_turnoff >= m_prog_max:
        return 0.0
    a = _powerlaw_norm(alpha, n_fit, m_min, m_max)
    m = np.linspace(max(m_turnoff, 1e-3), m_prog_max, N_INTEGRATION)
    return float(trapezoid(a * m ** (-alpha) * ifmr_cummings2018(m), m))


def cluster_mass(table: pd.DataFrame, mle: dict, m_turnoff: float, f_bin: float = F_BIN, floor: float = M_UNSEEN_FLOOR,
                 m_evolved: float = 0.0) -> dict:
    """Total cluster mass M_T = M_obs + M_unseen (1 + f_bin q_mean) + M_WD (M_obs includes m_evolved, the mass of observed giants).
    TERMINOLOGY: table = assign_masses output (observed members); mle = imf.mle_slope dict (alpha, m_min, m_max, n); m_turnoff = most massive
    star still on the main sequence (Msun); q_mean = mean mass ratio of the observed binaries; M_obs = sum of primary AND companion masses
    of the observed systems (companions are real mass even though unresolved).
    WORKFLOW: 1) M_obs; 2) M_unseen from the fitted MF; 3) companions of unseen stars: x(1 + f_bin q_mean); 4) M_WD; 5) sum.
    The unseen and WD terms are model extrapolations: treat M_T as an estimate with a large systematic error."""
    m1, m2 = table['MC_Mass'].fillna(0.0), table['MC_CompMass'].fillna(0.0)
    m_obs = float((m1 + m2).sum()) + float(m_evolved)
    q_mean = float(table.loc[table['is_binary'], 'q'].mean()) if table['is_binary'].any() else 0.0
    m_un, n_un = _unseen(mle['alpha'], mle['n'], mle['m_min'], mle['m_max'], floor)
    seen = m1[(m1 >= floor) & (m1 < mle['m_min'])]                   # observed below m_min: already in M_obs, do not count twice
    m_un, n_un = max(0.0, m_un - float(seen.sum())), max(0.0, n_un - len(seen))
    m_wd = wd_mass(mle['alpha'], mle['n'], mle['m_min'], mle['m_max'], m_turnoff)
    m_t = m_obs + m_un * (1.0 + f_bin * q_mean) + m_wd
    return dict(M_T=float(m_t), M_obs=m_obs, M_unseen=m_un, N_unseen=float(n_un), M_WD=m_wd, M_evolved=float(m_evolved), q_mean=q_mean, f_bin=f_bin,
                n_binary=int(table['is_binary'].sum()), n_stars=int(len(table)),
                observed_binary_fraction=float(table['is_binary'].mean()) if len(table) else float('nan'))


# ====================================================================================================
# from starnest/stars.py
# ====================================================================================================


def main_sequence_part(iso0: pd.DataFrame) -> pd.DataFrame:
    """Pre-main sequence and main sequence rows of an isochrone."""
    return iso0[iso0['label'].isin([0, 1])] if 'label' in iso0 else iso0


def measured_mass_limit(g_lim: float, dm: float, a_v: float, iso0: pd.DataFrame, photsys: str | None = None, law: str | None = None) -> dict:
    """Faintest magnitude at which the sample is complete -> lowest complete mass. Every mass is dimmed by its own A_G before the comparison."""
    return g_limit_to_mass(g_lim, dm, 0.0, redden(iso0, a_v, photsys, law))


def total_mass(tab: pd.DataFrame, d: pd.DataFrame, iso0: pd.DataFrame, logm_min: float, f_bin: float) -> dict:
    """Total cluster mass from the star-by-star Monte-Carlo table `tab` (binaries.assign_masses) of the stars `d`.
    WORKFLOW: 1) slope of the primaries above 10^logm_min; 2) turn-off mass = heaviest main-sequence star of the isochrone; 3) observed + unseen + white dwarfs + giants."""
    iso_ms = main_sequence_part(iso0)
    prim = tab['MC_Mass'].to_numpy(float)
    if 'Star_Type' in d:
        prim = prim[~d['Star_Type'].isin(EVOLVED_TYPES).to_numpy()]
    mle = mle_slope(prim[np.isfinite(prim)], 10 ** logm_min, seed=BOOT_SEED)
    m_to = float(iso_ms.loc[iso_ms['label'] == 1, 'Mass'].max()) if 'label' in iso_ms else float(iso_ms['Mass'].max())
    if not np.isfinite(m_to):                                        # isochrone without label 1 rows
        m_to = float(iso_ms['Mass'].max())
    giants = (d['Star_Type'] == 'Red Giant / Supergiant').to_numpy() & tab['MC_Mass'].isna().to_numpy() if 'Star_Type' in d else np.zeros(len(d), bool)
    m_giant = float(np.nansum(d['MC_Mass'].to_numpy(float)[giants])) if 'MC_Mass' in d else 0.0      # giants have no main-sequence match: isochrone mass
    mass = cluster_mass(tab, mle, m_to, f_bin=f_bin, m_evolved=m_giant)
    mass.update(alpha=mle['alpha'], gamma=mle['gamma'], m_min=mle['m_min'], m_turnoff=m_to)
    return mass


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
# from starnest/steps/mass_function.py
# ====================================================================================================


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


# ====================================================================================================
# this step
# ====================================================================================================


def run(stars, isochrone0, dm: float, av: float, min_mass: float, f_bin: float = BINARY_FRACTION, n_synth: int = N_SYNTHETIC, n_mc: int = N_RUNS, seed: int = SEED,
        photsys: str | None = None, law: str | None = None) -> tuple:
    """Returns (table per star, mass dict or None, message)."""
    iso = redden(main_sequence_part(isochrone0), av, photsys, law)              # every component is dimmed by its own extinction before the fluxes are added
    tab = assign_masses(stars, iso, dm, 0.0, 0.0, 0.0, n_synth=n_synth, f_bin=f_bin, n_mc=n_mc, seed=seed)
    try:
        return tab, total_mass(tab, stars, isochrone0, math.log10(min_mass), f_bin), None
    except ValueError as e:
        return tab, None, f'total mass not computed: {e}'


def main(argv=None):
    ap = options(__doc__, 'stars CSV', INPUT_FILE, has_figures=False)
    ap.add_argument('--isochrone', default=ISOCHRONE_FILE, help='isochrone without dust (.csv or .dat)')
    ap.add_argument('--age', type=float, default=None, help='logAge to take from a file with several ages')
    ap.add_argument('--dm', type=float, default=None, help='distance modulus (default: from the isochrone step)')
    ap.add_argument('--av', type=float, default=None, help='A_V (default: from the isochrone step)')
    ap.add_argument('--min-mass', type=float, default=None, help='completeness limit (Msun; default: measured)')
    ap.add_argument('--f-bin', type=float, default=BINARY_FRACTION, help='assumed share of binaries')
    ap.add_argument('--photsys', default='auto', choices=('auto', 'gaiaEDR3', 'gaiaDR4'), help='Gaia passbands')
    a = ap.parse_args(argv)
    if not a.input:
        ap.error('no input file')
    name = a.name or cluster_name(a.input)
    d, e = pd.read_csv(a.input), earlier(a.input, name, 'isochrone')
    dm, av, f = a.dm if a.dm is not None else e.get('DM'), a.av if a.av is not None else e.get('A_V'), a.isochrone or beside(a.input, name, 'isochrone_intrinsic.csv')
    if dm is None or av is None or not f:
        ap.error('needs the files of isochrone_cmd.py beside the input, or --isochrone, --dm and --av')
    lim, src = find_limit(a.input, name, a.min_mass)
    ps = resolve_photsys(a.photsys, None, d.columns)[0]
    tab, m, msg = run(d, read_isochrone(f, a.age), dm, av, lim, a.f_bin, photsys=ps, law=e.get('ext_law'))
    n_un = int(tab['MC_Mass'].isna().sum())
    rows = [('stars', len(tab)), ('stars without a match', n_un, '', f'farther than {MATCH_MAX_DIST} mag from every synthetic star'), ('binaries', int(tab['is_binary'].sum()), '', f'with an assumed share of {a.f_bin:g}'),
            ('completeness limit', lim, 'Msun', src)]
    if m:
        rows += [('M_T', m['M_T'], 'Msun', 'total mass'), ('M_obs', m['M_obs'], 'Msun', 'observed stars and companions'), ('M_unseen', m['M_unseen'], 'Msun', 'extrapolated'), ('N_unseen', m['N_unseen'], '', 'extrapolated'),
                 ('M_WD', m['M_WD'], 'Msun', 'white dwarfs, extrapolated'), ('Gamma', m['gamma'], '', 'of the primaries'), ('turn-off mass', m['m_turnoff'], 'Msun')]
    t = show(f'Binaries and total mass: {name}', rows)
    say(msg, f'{n_un} of {len(tab)} stars have no match: isochrone, A_V or DM do not describe them, masses are unreliable.' if n_un > 0.2 * len(tab) else None)
    out = tab.copy()
    for c in ('Source', 'Gmag', 'BPmag', 'RPmag'):
        if c in d:
            out.insert(0, c, d[c].to_numpy())
    write(out, a.out, f'{name}_binaries.csv')
    write(t, a.out, f'{name}_binaries_summary.csv')


if __name__ == '__main__':
    finish(main)
