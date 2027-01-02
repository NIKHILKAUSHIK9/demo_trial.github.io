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

ONE FILE, NOTHING ELSE OF STARNEST NEEDED: copy it, install the packages, run it.
  pip install numpy pandas        # optional: astropy (E(B-V) from IRSA, orbit), astroquery (E(B-V) from IRSA, literature lookup), requests (isochrones from CMD)
  python extinction.py --help            all options;  in Python or a notebook:  from extinction import run
Settings: RUN SETTINGS (your data) and METHOD SETTINGS (thresholds) below. Made from the package StarNest by tools/build_standalone.py (source: starnest/steps/extinction.py).
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import threading
import time
import urllib.parse

import numpy as np
import pandas as pd

# ===================== GLOBAL CONFIGURATION: RUN SETTINGS (change these) =====================
INPUT_FILE = ''                     # members CSV with RA_ICRS, DE_ICRS, Plx, Gmag, BPmag, RPmag
E_BV = 'irsa'                       # a number | 'irsa' (one value per star, averaged) | 'center' (value at the cluster centre) | 'per_star'
PARALLAX_ZERO_POINT = 0.0           # mas
SCALE_DUST = False                  # True: map value x share of the dust in front of the cluster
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
N_ITER, TOL = 40, 1e-6                            # fixed-point iteration for C0 (contraction factor < 0.35 at A_V = 5)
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
AV_PER_EBV = 2.742             # SFD E(B-V) -> A_V (S&F 2011). Original code used 3.1 (=13% too high for SFD)
DUST_DISTANCE_CORR = False     # False = use the IRSA value as it is (total Galactic dust); True = scale it to the part in front of the cluster. An average dust layer:
                               # right for NGC 2910 (A_V 0.90 against 0.75 from the CMD), wrong for Ruprecht 147 (0.15 against 0.34; the unscaled value is 0.35)
DUST_SCALE_HEIGHT_PC = 125.0   # scale height h of the dust layer (Bonifacio, Monai & Beers 2000)
USE_CLUSTER_DM = True          # True: one DM from median member parallax; False: per-star DM
PLX_ZP = 0.0                   # parallax zero-point (mas)
BPRP0_RANGE = (-0.8, 5.0)      # plausible intrinsic BP-RP; outside -> bprp_corr_ok = False (over-correction flag)
PHOTSYSTEMS = {                # key -> form value (copied from the CMD 3.9 form: the DR4 table has NO 'YBC_' prefix), text the server must echo, labels
    'gaiaEDR3': dict(file='YBC_tab_mag_odfnew/tab_mag_gaiaEDR3.dat', echo='Gaia EDR3', short='Gaia EDR3 = DR3', label='Gaia EDR3 = Gaia DR3 photometry, Vega'),
    'gaiaDR4': dict(file='tab_mag_odfnew/tab_mag_gaiaDR4.dat', echo='Gaia DR4', short='Gaia DR4', label='Gaia DR4 photometry, Vega (DR4 passbands)')}
PHOTSYS_BY_RELEASE = {'DR3': 'gaiaEDR3', 'DR4': 'gaiaDR4'}   # used by photsys = 'auto'
PHOTSYS = 'gaiaEDR3'                                  # default of the Python functions when no system is given
DUST_WARN_B_DEG = 5.0          # |b| below this: the 2-D SFD column is the TOTAL Galactic column and can exceed the cluster's reddening several-fold
NGP_RA_DEG, NGP_DEC_DEG = 192.85948, 27.12825   # J2000 north Galactic pole (ICRS), for b without astropy
BP_FAINT_LIMIT = 20.3          # mag: fainter BP magnitudes are biased bright (flux threshold; Riello et al. 2021), which bends the red end of the CMD to the blue
CSTAR_NSIG = 5.0               # BP/RP flux excess: |C*| beyond this many sigma_C* = contaminated colour (Riello et al. 2021, Eqs. 6 and 18; EDR3 / DR3 only)
CSTAR_COLUMNS = ('phot_bp_rp_excess_factor', 'E(BP/RP)', 'E_BP_RP_')      # Gaia Archive / VizieR names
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


def _page_text(html: str) -> str:
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', html)).strip()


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


def run(members, ebv=E_BV, plx_zp: float = PARALLAX_ZERO_POINT, scale_dust: bool = SCALE_DUST, photsys: str | None = None, law: str | None = None) -> tuple:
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
    say(m.get('irsa_fallback'), m['photsys_warning'], dust_warning(d, m['mode'], m['dust_corrected']))
    write(d, a.out, f'{name}_extinction.csv')
    write(t, a.out, f'{name}_extinction_summary.csv')


if __name__ == '__main__':
    finish(main)
