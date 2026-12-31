"""Isochrone fit by maximum likelihood: extinction and distance modulus of the best isochrone, for one age or a list of ages.

TERMINOLOGY
  likelihood  : probability of the observed stars for a given isochrone; every star counts with its own photometric error.
  f_bin       : share of stars on the sequence of equal-mass binaries (0.75 mag above the isochrone);  f_out : share of stars that do not follow the isochrone.
  prior       : what is known before the fit (distance from the parallaxes, A_V from the dust map or typed).
  BIC         : lower = better; an age with delta_BIC > 10 is strongly disfavoured.
WORKFLOW
  1) stars with good colours, without white dwarfs and faint red dwarfs; 2) dust-free isochrone(s); 3) A_V, DM, f_bin, f_out with the highest probability; 4) several ages: table sorted by BIC.
EXAMPLE
  python isochrone_fit.py UPK_185_stars.csv                              (uses the files that isochrone_cmd.py wrote beside it)
  python isochrone_fit.py stars.csv --isochrone iso.dat --dm 8.70 --av 0.38
  python isochrone_fit.py UPK_185_stars.csv --ages 8.0 8.9 0.05          (one download from CMD 3.9)

ONE FILE, NOTHING ELSE OF STARNEST NEEDED: copy it, install the packages, run it.
  pip install numpy pandas scipy        # optional: requests (isochrones from CMD)
  python isochrone_fit.py --help            all options;  in Python or a notebook:  from isochrone_fit import run
Settings: RUN SETTINGS (your data) and METHOD SETTINGS (thresholds) below. Made from the package StarNest by tools/build_standalone.py (source: starnest/steps/isochrone_fit.py).
"""
from __future__ import annotations

import argparse
import gzip
import os
import re
import sys
import threading
import time

import numpy as np
import pandas as pd

# ===================== GLOBAL CONFIGURATION: RUN SETTINGS (change these) =====================
INPUT_FILE = ''                     # <name>_stars.csv of isochrone_cmd.py (needs Gmag, BPmag, RPmag; M_G_corr, Star_Type, phot_ok are used when present)
ISOCHRONE_FILE = ''                 # '' = <name>_isochrone_intrinsic.csv beside the input
DM = None                           # distance modulus of the prior; None = from the summary of isochrone_cmd.py
A_V = None                          # None = from the summary; a number = prior around it; 'free' = no prior
AGES = None                         # None = the age of the isochrone file; (first, last, step) = download these ages
OUT_FOLDER = 'starnest_output'
FIGURE_FORMATS = ('pdf',)               # pdf, eps, tiff, png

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
# --- extinction_isochrone ---
COL = dict(ra='RA_ICRS', dec='DE_ICRS', g='Gmag', bp='BPmag', rp='RPmag', plx='Plx')
# --- network (change here, or set the environment variable shown) ---
NET_USE_SYSTEM_PROXY = os.environ.get('STARNEST_NO_PROXY', '0') != '1'   # False: ignore HTTP(S)_PROXY / Windows proxy settings (set STARNEST_NO_PROXY=1)
NET_PROXY_URL = os.environ.get('STARNEST_PROXY') or None                 # e.g. 'http://proxy.du.ac.in:3128' : force this proxy for IRSA and CMD
NET_IPV4_ONLY = os.environ.get('STARNEST_IPV4_ONLY', '0') == '1'         # True: never use IPv6 (fixes hanging connections on broken IPv6 routes)
NET_CONNECT_TIMEOUT_S = 30                                             # TCP connect timeout (a blocked host is reported after ~this x retries)
MAG_LIMIT = 'auto'             # likelihood fit: faint G limit of the sample ('auto' = faintest observed G when the sample is truncated, a number, or None)
MAG_LIMIT_MARGIN = 1.0         # mag; 'auto' truncates only if the isochrone (at the prior DM, A_V) reaches this much fainter than the faintest star
MAG_LIMIT_WIDTH = 0.1          # mag; softness of that limit
AV_PER_EBV = 2.742             # SFD E(B-V) -> A_V (S&F 2011). Original code used 3.1 (=13% too high for SFD)
# --- CMD 3.9 / PARSEC ---
CMD_VERSION = '3.9'                                      # 3.9 (17 Dec 2026) added the Gaia DR4 passbands; its EDR3 isochrones equal those of 3.8
CMD_URL = f'https://stev.oapd.inaf.it/cgi-bin/cmd_{CMD_VERSION}'   # where the form at /cgi-bin/cmd posts to; versioned, so a later CMD release cannot change results silently
CMD_SEND_VARIANTS = ('body', 'query')                      # 'body': form-encoded POST body (the one CMD 3.9 reads); 'query': fields in the URL (ignored by CMD 3.9, kept as a fallback). Tried in this order, only while no output link comes back
PHOTSYSTEMS = {                # key -> form value (copied from the CMD 3.9 form: the DR4 table has NO 'YBC_' prefix), text the server must echo, labels
    'gaiaEDR3': dict(file='YBC_tab_mag_odfnew/tab_mag_gaiaEDR3.dat', echo='Gaia EDR3', short='Gaia EDR3 = DR3', label='Gaia EDR3 = Gaia DR3 photometry, Vega'),
    'gaiaDR4': dict(file='tab_mag_odfnew/tab_mag_gaiaDR4.dat', echo='Gaia DR4', short='Gaia DR4', label='Gaia DR4 photometry, Vega (DR4 passbands)')}
PHOTSYS_BY_RELEASE = {'DR3': 'gaiaEDR3', 'DR4': 'gaiaDR4'}   # used by photsys = 'auto'
PHOTSYS = 'gaiaEDR3'                                  # default of the Python functions when no system is given
PHOTSYS_VERSION = 'YBCnewVega'                        # YBC bolometric corrections + Vega SED of Bohlin et al. 2020
CMD_TIMEOUT_S = 180
ISO_RETRIES, ISO_WAIT_S = 4, 5.0
LOGAGE_RANGE = (6.6, 10.13)    # PARSEC range accepted by the form
MH_RANGE = (-2.5, 0.8)         # loose sanity range for [M/H]; the server rejects anything it cannot interpolate
LOGAGE_FLOOR = LOGAGE_RANGE[0]
LOGAGE_HALF_WIDTH, DLOGAGE = 0.5, 0.02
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
# --- pluggable dust source + likelihood isochrone fit (fit_isochrone_likelihood) ---
DUST_SOURCE = 'sfd'            # 'sfd' (IRSA, above) | 'bayestar' (3-D map; needs the `dustmaps` package + downloaded map) | 'free' (A_V fitted)
AV_PRIOR_SIGMA = 0.10          # mag: Gaussian prior width on A_V around a typed / 3-D-map value (ignored for 'free')
AV_PRIOR_FRAC_SFD = 0.5        # distance-scaled SFD value: prior width = max(AV_PRIOR_SIGMA, this x A_V), because the layer model is an average one
DM_PRIOR_PLX_SYS_MAS = 0.01    # mas: parallax systematic; widens the DM prior of far clusters by 2.17 x this / parallax (0.08 mag at 0.27 mas)
DM_PRIOR_SIGMA = 0.05          # mag: prior width on DM around the parallax distance (zero-point + depth systematics, ~2 % in d)
AV_BOUNDS = (0.0, 5.0)
AV_PEG_TOL = 0.01              # mag: a fitted A_V within this distance of AV_BOUNDS is 'pegged' (Nelder-Mead stops inside the penalty wall, e.g. 4.997)
BIN_SEQ_SHIFT = 0.75           # mag: an equal-mass binary is 2.5 log10(2) = 0.753 mag brighter than a single of the same colour
SIG_INT = 0.03                 # mag: intrinsic CMD scatter (isochrone systematics + differential reddening) added in quadrature
PHOT_ERR_FLOOR = 0.005         # mag: minimum per-band photometric error (Gaia BP/RP are not better than this)
ISO_DENSE_STEP_MAG = 0.01      # the isochrone polyline is resampled to at most this spacing before the likelihood is evaluated
ISO_DENSE_MAX = 6000
LIK_F_BIN_START, LIK_F_OUT_START = 0.3, 0.03
F_BIN_PEG_HI, F_BIN_PEG_LO = 0.99, 0.01   # f_bin beyond these is 'pegged at its bound': the fit has no information on it (HI = unphysical: ~all stars equal-mass binaries)
ISO_FIT_MG_MAX = 8.0           # stars with M_G (de-reddened) fainter than this (< ~0.6 Msun) are left out of the likelihood fit: real red dwarfs are 0.04-0.14 mag redder
                               # than PARSEC v1.2S in BP-RP, which drags A_V up (Stock 2: 1.14 with them, 0.86 without; literature 0.84). None = keep all
LIK_OUTLIER_PAD = 0.5          # mag padding of the CMD box that defines the uniform outlier density
# --- stars ---
MIN_STARS_ISOFIT = 15                                          # keep the red dwarfs in the isochrone fit when fewer brighter stars than this remain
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


def check_photsys_echo(raw: bytes | str, photsys: str | None = None):
    """The CMD file names its own system ('# Photometric system: Gaia DR4 (...)'). Refuse a table in another system than the requested one."""
    text = raw.decode('utf-8', errors='replace') if isinstance(raw, (bytes, bytearray)) else raw
    m = re.search(r'^#\s*Photometric system:\s*(.+)$', text, flags=re.M)
    want = _photsys(photsys)['echo']
    if m and want not in m[1]:
        raise CMDRequestError(f"CMD returned the photometric system '{m[1].strip()[:80]}', requested {want}")


def fetch_age_grid_raw(lo: float, hi: float, dlogage: float, mh: float, av: float = 0.0, photsys: str | None = None) -> bytes:
    """ONE CMD request: every isochrone logAge lo..hi (step dlogage) at a single [M/H]. Raw table bytes (used by starnest.build_grid)."""
    p = build_cmd_params(lo, mh, av, photsys)
    p.update(isoc_lageupp=f'{hi + 0.1 * dlogage:.4f}', isoc_dlage=f'{dlogage:.4f}')   # +0.1 step: the server steps in floating point and can drop the last age (10.1) if asked for exactly 10.1
    n = int(round((hi - lo) / dlogage)) + 1
    if n > 400:
        raise ValueError(f'Age grid of {n} isochrones is too large for the shared CMD server')

    def go():
        with _CMD_LOCK:
            for variant in CMD_SEND_VARIANTS:             # same send order as fetch_parsec_raw: the CGI reads the form from the POST body ('body') first
                kw = dict(data=p) if variant == 'body' else dict(params=p)
                r, _ = _http('POST', CMD_URL, timeout=CMD_TIMEOUT_S, allow_redirects=True, **kw)
                m = _TMP_RE.findall(r.text)
                if r.status_code == 200 and m:
                    break
            else:
                raise CMDRequestError('CMD grid request failed (a form page came back, no output link; sent as ' + ' and '.join(CMD_SEND_VARIANTS)
                                      + f'): HTTP {r.status_code}: ' + _reply_summary(r.text))
            r2, _ = _http('GET', '/'.join(CMD_URL.split('/')[:3]) + f'/tmp/{m[0]}.dat', timeout=CMD_TIMEOUT_S)
            return gzip.decompress(r2.content) if r2.content[:2] == b'\x1f\x8b' else r2.content
    return _retry(go, ISO_RETRIES, ISO_WAIT_S, 'PARSEC grid download')


def fetch_isochrone_grid(logage: float, mh: float, half_width: float = LOGAGE_HALF_WIDTH,
                         dlogage: float = DLOGAGE, photsys: str | None = None) -> pd.DataFrame:
    """Grid logAge +/- half_width (lower edge clamped to LOGAGE_FLOOR): ONE request with a step."""
    lo = max(logage - half_width, LOGAGE_FLOOR)
    hi = logage + half_width
    if lo >= hi:
        raise ValueError(f'Empty age grid: {lo}..{hi}')
    raw = fetch_age_grid_raw(lo, hi, dlogage, mh, 0.0, photsys)       # sends the POST body: CMD ignores fields that arrive only in the URL
    check_photsys_echo(raw, photsys)
    return select_iso_columns(parse_parsec(raw))


def _iso_curve(iso0: pd.DataFrame, max_label: int = ISO_MAX_LABEL):
    """Intrinsic isochrone as a dense polyline with a number-density weight per point.
    TERMINOLOGY: c0 = (BP-RP)_0, M = M_G; weight_k = Chabrier dN/dlogM at the point x |d log M| to the next point = how many stars of a
    coeval population sit on that stretch of the curve (fast evolutionary phases are thin).
    WORKFLOW: 1) keep label <= max_label, order by mass; 2) resample each segment to <= ISO_DENSE_STEP_MAG in the CMD plane;
    3) interpolate log(mass) along the same parameter; 4) weight = phi(M) |d logM|, normalised to sum 1."""
    need = {'Gmag', 'G_BPmag', 'G_RPmag', 'Mass'}
    if need - set(iso0.columns):
        raise ValueError(f'Isochrone is missing columns: {sorted(need - set(iso0.columns))}')
    t = iso0[iso0['label'] <= max_label] if 'label' in iso0 else iso0
    mass_col = 'Mini' if 'Mini' in t else 'Mass'
    t = t.dropna(subset=['Gmag', 'G_BPmag', 'G_RPmag', mass_col]).sort_values(mass_col)
    c0, mg, lm = (t['G_BPmag'] - t['G_RPmag']).to_numpy(float), t['Gmag'].to_numpy(float), np.log10(t[mass_col].to_numpy(float))
    if len(t) < 4:
        raise ValueError('Isochrone has too few usable rows for a likelihood fit.')
    seg = np.hypot(np.diff(c0), np.diff(mg))
    npts = np.maximum(2, np.ceil(seg / ISO_DENSE_STEP_MAG).astype(int))
    if npts.sum() > ISO_DENSE_MAX:                                    # keep the n x K likelihood matrix small
        npts = np.maximum(2, (npts * ISO_DENSE_MAX / npts.sum()).astype(int))
    cs, ms, ls = [], [], []
    for i in range(len(seg)):
        f = np.linspace(0, 1, npts[i], endpoint=False)
        cs.append(c0[i] + f * (c0[i + 1] - c0[i])); ms.append(mg[i] + f * (mg[i + 1] - mg[i])); ls.append(lm[i] + f * (lm[i + 1] - lm[i]))
    c, m, l = np.concatenate(cs), np.concatenate(ms), np.concatenate(ls)
    dl = np.abs(np.gradient(l))
    w = np.maximum(phi_chabrier(10 ** l) * dl, 1e-30)
    return c, m, w / w.sum()


def isochrone_loglike(stars: pd.DataFrame, curve, av: float, dm: float, f_bin: float, f_out: float, sig_int: float = SIG_INT,
                      mag_limit=None, photsys: str | None = None, law: str | None = None) -> dict:
    """Log-likelihood of the observed CMD given an isochrone, A_V, DM and a binary / outlier mixture.
    TERMINOLOGY: x_i = (BP-RP, G)_i observed; mu_k = curve point k reddened with ITS OWN k_band(c0, A_V) (ext_law) and shifted: (c0 + A_BP - A_RP, M + DM + A_G);
    Sigma_i = diag(e_BP^2 + e_RP^2 + s_int^2, e_G^2 + s_int^2); f_bin = fraction of stars on the equal-mass-binary sequence (same colour,
    BIN_SEQ_SHIFT mag brighter); f_out = fraction of stars from a broad uniform outlier population (non-members, bad photometry).
    p_i = (1 - f_out) [ (1 - f_bin) sum_k w_k N(x_i; mu_k, Sigma_i) + f_bin sum_k w_k N(x_i; mu_k + shift, Sigma_i) ] + f_out / Area.
    WORKFLOW: 1) per-star errors; 2) n x K Gaussian matrices for the single and the binary sequence; 3) mixture; 4) sum log p_i; the
    posterior probabilities of the binary sequence / outlier are returned per star."""
    c0, m0, w = curve
    kg, kb, kr = ratios(c0, av, photsys, law)
    ebv_c, ag = (kb - kr) * av, kg * av
    x = stars['BP-RP'].to_numpy(float) if 'BP-RP' in stars else (stars[COL['bp']] - stars[COL['rp']]).to_numpy(float)
    g = stars[COL['g']].to_numpy(float)
    def err(col):
        return np.maximum(stars[col].fillna(PHOT_ERR_FLOOR).to_numpy(float), PHOT_ERR_FLOOR) if col in stars else np.full(len(stars), PHOT_ERR_FLOOR)
    sc2 = err('e_BPmag') ** 2 + err('e_RPmag') ** 2 + sig_int ** 2
    sg2 = err('e_Gmag') ** 2 + sig_int ** 2
    mu_c, mu_g = c0 + ebv_c, m0 + dm + ag

    def seq(shift):
        dc, dg = x[:, None] - mu_c[None, :], g[:, None] - (mu_g[None, :] - shift)
        lp = -0.5 * (dc ** 2 / sc2[:, None] + dg ** 2 / sg2[:, None]) - 0.5 * np.log(sc2 * sg2)[:, None] - np.log(2 * np.pi)
        ws = w
        if lim is not None:                                         # selection: points fainter than the limit cannot be observed
            ws = w / (1.0 + np.exp(np.clip((mu_g - shift - lim) / MAG_LIMIT_WIDTH, -50, 50)))
        return np.exp(lp) @ ws / max(float(ws.sum()), 1e-300)
    lim = mag_limit
    p_single, p_binary = seq(0.0), seq(BIN_SEQ_SHIFT)
    c_rng, g_rng = np.ptp(x) + 2 * LIK_OUTLIER_PAD, np.ptp(g) + 2 * LIK_OUTLIER_PAD
    p_out = 1.0 / (c_rng * g_rng)                                   # uniform over the (padded) observed CMD box
    num_in = (1 - f_out) * ((1 - f_bin) * p_single + f_bin * p_binary)
    p = num_in + f_out * p_out
    p = np.maximum(p, 1e-300)
    return dict(loglike=float(np.sum(np.log(p))), p_outlier=f_out * p_out / p,
                p_binary_seq=(1 - f_out) * f_bin * p_binary / p, n=len(p))


def _hessian_sigma(fun, x0, steps):
    """Central finite-difference Hessian of a scalar function -> 1-sigma errors (sqrt of the inverse-Hessian diagonal); NaN if not positive definite."""
    n = len(x0)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            ei, ej = np.zeros(n), np.zeros(n)
            ei[i], ej[j] = steps[i], steps[j]
            H[i, j] = H[j, i] = ((fun(x0 + ei + ej) - fun(x0 + ei - ej) - fun(x0 - ei + ej) + fun(x0 - ei - ej)) / (4 * steps[i] * steps[j]))
    try:
        cov = np.linalg.inv(H)
        d = np.diag(cov)
        return np.where(d > 0, np.sqrt(np.abs(d)), np.nan)
    except np.linalg.LinAlgError:
        return np.full(n, np.nan)


def fit_isochrone_likelihood(stars: pd.DataFrame, iso0: pd.DataFrame, dm_prior: float, av_prior: float | None = None,
                             dust_source: str = DUST_SOURCE, fit_binaries: bool = True, dm_prior_sigma: float = DM_PRIOR_SIGMA,
                             av_prior_sigma: float | None = None, av_max: float | None = None, photsys: str | None = None, law: str | None = None) -> dict:
    """Fit (A_V, DM, f_bin, f_out) of ONE isochrone to the observed CMD by maximum likelihood (MAP when a dust prior is given).
    TERMINOLOGY: iso0 = intrinsic (A_V = 0) isochrone; dm_prior = DM from the parallax distance (Gaussian prior, width dm_prior_sigma, default DM_PRIOR_SIGMA; make it wide, e.g. 1.0 mag, to let the CMD decide the distance independently of parallax);
    av_prior = A_V from a dust map (Gaussian prior, width AV_PRIOR_SIGMA) or None; dust_source 'free' ignores av_prior (flat prior).
    av_prior_sigma = width of that prior (None = AV_PRIOR_SIGMA); av_max = total dust column along the line of sight, an UPPER limit: only A_V above it is
    penalised (a cluster can lie in front of part of the dust, never behind more than all of it).
    Using the A_V=0 isochrone and reddening it analytically here applies the extinction ONCE and lets A_V vary without refetching PARSEC.
    WORKFLOW: 1) dense weighted polyline from iso0; 2) negative log posterior = -logL + prior terms; 3) Nelder-Mead from
    (av_prior or 0.2, dm_prior, start f_bin, start f_out) with bounds enforced by a penalty; 4) Hessian errors; 5) BIC; 6) per-star
    binary-sequence / outlier probabilities. The legacy fit_quality() is untouched and still reported by the app.
    Compare ages by BIC across isochrones with the same stars (see fit_isochrone_ages)."""
    from scipy.optimize import minimize
    curve = _iso_curve(iso0)
    free_av = dust_source == 'free' or av_prior is None
    sig_av = AV_PRIOR_SIGMA if av_prior_sigma is None else float(av_prior_sigma)
    lim = MAG_LIMIT
    if lim == 'auto':                                               # decided once from the priors, so the objective stays continuous
        faint = float(stars[COL['g']].max())
        reach = float(curve[1].max()) + dm_prior + float(ratios(curve[0][np.argmax(curve[1])], av_prior or 0.0, photsys, law)[0]) * (av_prior or 0.0)
        lim = faint if reach - faint > MAG_LIMIT_MARGIN else None
    def unpack(th):
        av, dm = th[0], th[1]
        fb = 1 / (1 + np.exp(-th[2])) if fit_binaries else 0.0
        fo = 1 / (1 + np.exp(-th[3]))
        return av, dm, fb, fo
    def nlp(th):
        av, dm, fb, fo = unpack(th)
        if not (AV_BOUNDS[0] <= av <= AV_BOUNDS[1]) or fo > 0.5:
            return 1e12
        ll = isochrone_loglike(stars, curve, av, dm, fb, fo, mag_limit=lim, photsys=photsys, law=law)['loglike']
        pri = 0.5 * ((dm - dm_prior) / dm_prior_sigma) ** 2
        if not free_av:
            pri += 0.5 * ((av - av_prior) / sig_av) ** 2
        if av_max is not None and av > av_max:
            pri += 0.5 * ((av - av_max) / AV_PRIOR_SIGMA) ** 2
        return -ll + pri
    lg = lambda p: np.log(p / (1 - p))
    x0 = np.array([av_prior if av_prior is not None else 0.2, dm_prior, lg(LIK_F_BIN_START), lg(LIK_F_OUT_START)])
    best = None
    for dav in ((0.0, 0.3) if free_av else (0.0,)):                  # two starts in A_V when it is free: the CMD is nearly degenerate in (A_V, DM, age)
        st = x0.copy(); st[0] = np.clip(st[0] + (dav if free_av else 0.0), *AV_BOUNDS)
        r = minimize(nlp, st, method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-4, maxiter=3000))
        if best is None or r.fun < best.fun:
            best = r
    av, dm, fb, fo = unpack(best.x)
    full = isochrone_loglike(stars, curve, av, dm, fb, fo, mag_limit=lim, photsys=photsys, law=law)
    k = 2 + (1 if fit_binaries else 0) + 1
    # errors on (A_V, DM) CONDITIONAL on the best-fit f_bin / f_out: the mixture fractions are often pinned at a boundary (flat direction),
    # which would make the full Hessian singular
    err = np.r_[_hessian_sigma(lambda t2: nlp(np.r_[t2, best.x[2:]]), best.x[:2], np.array([0.02, 0.01])), np.nan, np.nan]
    n = full['n']
    peg = None if not fit_binaries else ('upper' if fb >= F_BIN_PEG_HI else 'lower' if fb <= F_BIN_PEG_LO else None)
    av_peg = 'lower' if av <= AV_BOUNDS[0] + AV_PEG_TOL else 'upper' if av >= AV_BOUNDS[1] - AV_PEG_TOL else None
    return dict(A_V=float(av), A_V_err=float(err[0]), E_BV=float(av / AV_PER_EBV), DM=float(dm), DM_err=float(err[1]),
                d_pc=float(10 ** ((dm + 5) / 5)), f_bin=float(fb), f_out=float(fo), loglike=full['loglike'], n_par=k,
                bic=float(-2 * full['loglike'] + k * np.log(n)), n=n, converged=bool(best.success), dust_source=dust_source,
                av_prior=av_prior, av_prior_sigma=None if free_av else sig_av, av_max=av_max, ext_law=_law(law), dm_prior=dm_prior, dm_prior_sigma=float(dm_prior_sigma), p_binary_seq=full['p_binary_seq'], p_outlier=full['p_outlier'],
                f_bin_pegged=peg, fit_valid=peg != 'upper', av_pegged=av_peg, mag_limit=lim)   # additive (av_pegged: A_V sits on its bound, so the BOUND not the CMD set A_V and d_iso; never alters the fit): 'upper' = f_bin at ~1 -> A_V / age / distance of this fit are not constrained


# ====================================================================================================
# from starnest/stars.py
# ====================================================================================================


def isofit_stars(d: pd.DataFrame) -> np.ndarray:
    """Stars used by the likelihood isochrone fit: good BP/RP photometry, no white dwarfs, no red dwarfs fainter than ISO_FIT_MG_MAX (if enough stars remain)."""
    use = d['phot_ok'].to_numpy(bool) if 'phot_ok' in d else np.ones(len(d), bool)      # biased / contaminated BP-RP colours and white dwarfs cannot follow the isochrone
    if 'Star_Type' in d:
        use = use & (d['Star_Type'] != 'White Dwarf').to_numpy()
    if ISO_FIT_MG_MAX is not None and 'M_G_corr' in d and (use & (d['M_G_corr'] <= ISO_FIT_MG_MAX).to_numpy()).sum() >= MIN_STARS_ISOFIT:
        use = use & (d['M_G_corr'] <= ISO_FIT_MG_MAX).to_numpy()
    return use


def dust_prior(ebv_mode: str, a_v: float, a_v_map: float | None = None, dust_corrected: bool = False) -> tuple:
    """What the fit may assume about A_V. Returns (centre of the Gaussian prior or None, options for fit_isochrone_likelihood).
    Typed value: prior around it. Map value scaled to the cluster distance: wide prior, total column as ceiling. Total map column: only an upper limit, never a best value."""
    if ebv_mode.startswith('fixed'):
        return float(a_v), {}
    if dust_corrected:
        return float(a_v), dict(av_prior_sigma=max(AV_PRIOR_SIGMA, AV_PRIOR_FRAC_SFD * float(a_v)), av_max=float(a_v_map))
    return None, dict(av_max=float(a_v_map))


def dm_prior_width(d_pc: float) -> float:
    """Width (mag) of the distance-modulus prior: DM_PRIOR_SIGMA and the parallax systematic in quadrature."""
    return float(np.hypot(DM_PRIOR_SIGMA, 5 / np.log(10) * DM_PRIOR_PLX_SYS_MAS * d_pc / 1000.0))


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
# this step
# ====================================================================================================


def run(stars, isochrones: dict, dm: float, av_prior: float | None = None, photsys: str | None = None, law: str | None = None, fit_binaries: bool = True, dm_sigma: float | None = None, **options_) -> dict:
    """stars: DataFrame; isochrones: {logAge: table without dust}. Returns dict(best, table (one row per age), n_excluded)."""
    use = isofit_stars(stars)
    rows, best = [], None
    for age, iso in isochrones.items():
        iso = iso[iso['label'] <= ISO_MAX_LABEL] if 'label' in iso else iso
        r = fit_isochrone_likelihood(stars[use], iso, dm, av_prior, 'sfd' if av_prior is not None or options_.get('av_max') else 'free', fit_binaries=fit_binaries,
                                         dm_prior_sigma=dm_sigma or dm_prior_width(10 ** ((dm + 5) / 5)), photsys=photsys, law=law, **options_)
        rows.append(dict(logAge=age, **{k: r[k] for k in ('A_V', 'A_V_err', 'E_BV', 'DM', 'DM_err', 'd_pc', 'f_bin', 'f_out', 'loglike', 'bic', 'n', 'converged')}))
        if best is None or r['bic'] < best['bic']:
            best = dict(r, logAge=age)
    t = pd.DataFrame(rows).sort_values('bic').reset_index(drop=True)
    t['delta_bic'] = t['bic'] - t['bic'].min()
    return dict(best=best, table=t, n_excluded=int((~use).sum()))


def main(argv=None):
    ap = options(__doc__, 'stars CSV', INPUT_FILE, has_figures=False)
    ap.add_argument('--isochrone', default=ISOCHRONE_FILE, help='isochrone without dust (.csv or .dat)')
    ap.add_argument('--age', type=float, default=None, help='logAge to take from a file with several ages')
    ap.add_argument('--ages', type=float, nargs=3, default=AGES, metavar=('FIRST', 'LAST', 'STEP'), help='fit a range of ages (download, or from --isochrone when it holds them)')
    ap.add_argument('--mh', type=float, default=None, help='[M/H] for the download')
    ap.add_argument('--dm', type=float, default=DM, help='distance modulus (prior)')
    ap.add_argument('--av', default=A_V, help="A_V (prior) or 'free'")
    ap.add_argument('--photsys', default='auto', choices=('auto', 'gaiaEDR3', 'gaiaDR4'), help='Gaia passbands')
    ap.add_argument('--no-binaries', action='store_true', help='fit without the binary sequence')
    a = ap.parse_args(argv)
    if not a.input:
        ap.error('no input file')
    name = a.name or cluster_name(a.input)
    d, e = pd.read_csv(a.input), earlier(a.input, name, 'isochrone')
    ps, dm = resolve_photsys(a.photsys, None, d.columns)[0], a.dm if a.dm is not None else e.get('DM')
    if dm is None:
        ap.error('no distance modulus: give --dm')
    if a.av == 'free' or (a.av is None and 'A_V' not in e):
        prior, more = None, {}
    elif a.av is not None:
        prior, more = float(a.av), {}
    else:
        prior, more = dust_prior(str(e.get('ebv_mode', '')), e['A_V'], e.get('A_V_map'), str(e.get('dust_corrected')) == 'True')
    f = a.isochrone or beside(a.input, name, 'isochrone_intrinsic.csv')
    if a.ages:
        lo, hi, st = a.ages
        if a.isochrone:
            isos = {round(q, 4): read_isochrone(a.isochrone, q) for q in np.arange(lo, hi + 0.5 * st, st)}
        else:
            g = fetch_isochrone_grid(0.5 * (lo + hi), a.mh if a.mh is not None else e.get('MH', 0.0), 0.5 * (hi - lo), st, ps)
            isos = {float(q): t for q, t in g.groupby('logAge')}
    elif f:
        iso = read_isochrone(f, a.age)
        isos = {float(iso['logAge'].iloc[0]) if 'logAge' in iso else float('nan'): iso}
    else:
        ap.error('no isochrone: run isochrone_cmd.py first, give --isochrone or --ages')
    r = run(d, isos, float(dm), prior, ps, e.get('ext_law') if isinstance(e.get('ext_law'), str) else None, not a.no_binaries, **more)
    b = r['best']
    t = show(f'Isochrone fit: {name}', [
        ('stars used', b['n'], '', f"{r['n_excluded']} left out"), ('logAge', b['logAge'], '', f"best of {len(r['table'])}" if len(r['table']) > 1 else ''), ('A_V', b['A_V'], 'mag', f"+- {b['A_V_err']:.3f}"), ('E(B-V)', b['E_BV'], 'mag'),
        ('DM', b['DM'], 'mag', f"+- {b['DM_err']:.3f}"), ('distance', b['d_pc'], 'pc'), ('f_bin', b['f_bin'], '', 'share on the binary sequence'), ('f_out', b['f_out'], '', 'share of outliers'), ('BIC', b['bic']), ('converged', b['converged'])])
    say('The binary share sits at its upper bound: age, A_V or distance of this isochrone do not fit the stars.' if not b['fit_valid'] else None,
        'A_V sits on its bound, so the bound and not the stars set it.' if b['av_pegged'] else None)
    if len(r['table']) > 1:
        print(r['table'].head(8).round(3).to_string(index=False))
    write(r['table'], a.out, f'{name}_isochrone_fit.csv')
    write(t, a.out, f'{name}_isochrone_fit_summary.csv')


if __name__ == '__main__':
    finish(main)
