"""
extinction_isochrone.py -- Stage 2: IRSA dust extinction -> PARSEC (CMD 3.9, Gaia DR3 or DR4 photometry) -> isochrone fit (no UI code).

TERMINOLOGY
  E(B-V)        : colour excess from the SFD dust map (IRSA, 'ext SFD mean'). A_V = AV_PER_EBV * E(B-V)  (Schlafly & Finkbeiner 2011: 2.742).
  A_G/A_BP/A_RP : Gaia-band extinction = k_band(C0, A_V) * A_V, colour-dependent like the isochrone itself (ext_law.py; ext_law='fixed' = old constants).
  dust factor   : 1 - exp(-d |sin b| / h): share of the TOTAL SFD dust column that lies in front of a cluster at distance d (exponential dust layer).
  DM            : distance modulus = 5*log10(d_pc) - 5.
  M_G_corr      : absolute, de-reddened G = G - DM - A_G.      bp_rp_corr : intrinsic colour (BP-RP)_0.
  M_G_obs       : absolute but NOT de-reddened G = G - DM.     bp_rp_obs  : observed BP-RP.
  CMD 3.9       : the PARSEC web service (https://stev.oapd.inaf.it/cgi-bin/cmd, which posts to cmd_3.9). It can apply an interstellar extinction A_V to the
                  isochrone itself, so the returned magnitudes are "reddened absolute magnitudes" (M_band + A_band).
  photsys       : photometric system of the isochrone; it must match the PASSBANDS of the stars. 'gaiaEDR3' for DR3 files (DR3 photometry IS EDR3
                  photometry), 'gaiaDR4' for DR4 files (CMD 3.9, passbands published with DR4). NOT 'gaiaDR2*'. 'auto' picks it from the file.
  A_band / A_V  : CMD computes the extinction star by star (it depends on the temperature: A_G/A_V about 0.57 for M dwarfs, 0.98 for B stars),
                  the stars get the same treatment through ext_law.py.

WORKFLOW (what the web app runs, in this order)
  1 filtered members CSV (GMM) ->
  2 IRSA Dust: E(B-V) per star (deduplicated by sky cell) or at the cluster centre -> mean E(B-V), mean A_V ->
  3 per-star extinction columns (A_G, A_BP, A_RP, M_G_corr, bp_rp_corr) ->
  4 CMD 3.9 request: logAge, [M/H], photsys (Gaia EDR3 or DR4, Vega), A_V = mean A_V ('reddened' handling) or 0 ('intrinsic' handling) -> raw PARSEC file ->
  5 overlay the isochrone on the stars in the SAME space (reddened isochrone <-> observed stars, or Av=0 isochrone <-> de-reddened stars)
    + fit-quality numbers.  Extinction is applied ONCE: never a reddened isochrone on de-reddened stars.

NETWORK POLITENESS (IRSA and CMD are shared public services)
  results are cached, requests are rate limited, deterministic errors (bad parameters) are never retried, nothing is fetched on a slider move.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import threading
import time
import urllib.parse
import zlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from . import ext_law as LAW

# ===================== GLOBAL CONFIGURATION =====================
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
MAG_LIMIT = 'auto'             # likelihood fit: faint G limit of the sample ('auto' = faintest observed G when the sample is truncated, a number, or None)
MAG_LIMIT_MARGIN = 1.0         # mag; 'auto' truncates only if the isochrone (at the prior DM, A_V) reaches this much fainter than the faintest star
MAG_LIMIT_WIDTH = 0.1          # mag; softness of that limit
AV_PER_EBV = 2.742             # SFD E(B-V) -> A_V (S&F 2011). Original code used 3.1 (=13% too high for SFD)
AG_AV, ABP_AV, ARP_AV = (LAW.FIXED[_b] for _b in ('G', 'BP', 'RP'))   # reference-code constants, used only with ext_law='fixed'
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
PHOTSYS_FILE = PHOTSYSTEMS[PHOTSYS]['file']
PHOTSYS_VERSION = 'YBCnewVega'                        # YBC bolometric corrections + Vega SED of Bohlin et al. 2020
CMD_TIMEOUT_S = 180
CMD_MIN_INTERVAL_S = 2.0       # pause between consecutive CMD requests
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

# --- reddening self-check (reddened isochrone must be shifted by roughly the Gaia extinction coefficients) ---
CHECK_DG_RANGE = (0.55, 1.10)  # expected  dG   / A_V
CHECK_DC_RANGE = (0.25, 0.65)  # expected  d(BP-RP) / A_V
FIT_NEAR_MAG = 0.2             # a star "fits" when it lies within this many mag of the isochrone in the CMD plane

# --- pluggable dust source + likelihood isochrone fit (fit_isochrone_likelihood) ---
DUST_SOURCE = 'sfd'            # 'sfd' (IRSA, above) | 'bayestar' (3-D map; needs the `dustmaps` package + downloaded map) | 'free' (A_V fitted)
BAYESTAR_VERSION = 'bayestar2019'
BAYESTAR_TO_EBV = 0.996        # Bayestar19 units -> SFD-scale E(B-V), the scale AV_PER_EBV = 2.742 expects (0.884 gives the TRUE E(B-V), which pairs with 3.1)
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
DUST_WARN_B_DEG = 5.0          # |b| below this: the 2-D SFD column is the TOTAL Galactic column and can exceed the cluster's reddening several-fold
NGP_RA_DEG, NGP_DEC_DEG = 192.85948, 27.12825   # J2000 north Galactic pole (ICRS), for b without astropy
BP_FAINT_LIMIT = 20.3          # mag: fainter BP magnitudes are biased bright (flux threshold; Riello et al. 2021), which bends the red end of the CMD to the blue
ISO_FIT_MG_MAX = 8.0           # stars with M_G (de-reddened) fainter than this (< ~0.6 Msun) are left out of the likelihood fit: real red dwarfs are 0.04-0.14 mag redder
                               # than PARSEC v1.2S in BP-RP, which drags A_V up (Stock 2: 1.14 with them, 0.86 without; literature 0.84). None = keep all
ISO_GAP_MAG = 0.5              # consecutive isochrone points in different evolutionary phases farther apart than this are not connected (helium flash: RGB tip -> red clump)
CSTAR_NSIG = 5.0               # BP/RP flux excess: |C*| beyond this many sigma_C* = contaminated colour (Riello et al. 2021, Eqs. 6 and 18; EDR3 / DR3 only)
CSTAR_COLUMNS = ('phot_bp_rp_excess_factor', 'E(BP/RP)', 'E_BP_RP_')      # Gaia Archive / VizieR names
LIK_OUTLIER_PAD = 0.5          # mag padding of the CMD box that defines the uniform outlier density
OUT_DIR = './starnest_output'
# =================================================================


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


def get_ebv(df: pd.DataFrame, mode: str = EBV_MODE, ebv_fixed: float | None = EBV_FIXED, progress=None) -> np.ndarray:
    return get_ebv_info(df, mode, ebv_fixed, progress)[0]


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
    law = LAW._law(law)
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
    kg, kb, kr = LAW.ratios(LAW.intrinsic_colour(d['bp_rp_obs'].to_numpy(float), av, photsys, law), av, photsys, law)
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
    from .gaia_release import DR4_ONLY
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
        from . import parsec_grid as PG
        try:
            out = PG.get_parsec_from_grid(key[0], key[1], key[2], dict(AG_AV=AG_AV, ABP_AV=ABP_AV, ARP_AV=ARP_AV), photsys=key[4])
            out['key'] = key
            _PARSEC_CACHE[key] = out
            return out
        except PG.GridUnavailable as e:
            if PARSEC_SOURCE == 'grid':
                raise CMDRequestError(f'PARSEC_SOURCE=grid but the local grid cannot serve this request: {e}')
            grid_note = str(e) if PG.grid_available(PG.grid_path_for(key[4])) else None          # no grid file at all is the normal state: say nothing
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


def fetch_isochrone(logage: float, mh: float, photsys: str | None = None) -> pd.DataFrame:
    """Intrinsic (A_V=0) single-age isochrone, named columns."""
    if logage < LOGAGE_FLOOR:
        raise ValueError(f'logAge {logage} below PARSEC floor {LOGAGE_FLOOR}')
    return get_parsec(logage, mh, 0.0, photsys=photsys)['iso']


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


def plot_cmd(df_ext: pd.DataFrame, iso: pd.DataFrame | None = None, title: str = '', reddened: bool = False) -> Figure:
    """CMD with optional isochrone overlay. reddened=False: de-reddened absolute CMD; True: observed colour, G-DM (use the A_V>0 isochrone)."""
    f = Figure(figsize=(7, 7)); ax = f.subplots()
    cx, my = ('bp_rp_obs', 'M_G_obs') if reddened else ('bp_rp_corr', 'M_G_corr')
    ok = df_ext['bprp_corr_ok'] if 'bprp_corr_ok' in df_ext else np.ones(len(df_ext), bool)
    ax.scatter(df_ext.loc[~ok, cx], df_ext.loc[~ok, my], s=8, c='lightgrey', label='colour out of range')
    ax.scatter(df_ext.loc[ok, cx], df_ext.loc[ok, my], s=8, c='tab:red', label='members')
    if iso is not None and len(iso):
        i = iso_for_plot(iso)
        ax.plot(i['G_BPmag'] - i['G_RPmag'], i['Gmag'], c='k', lw=1.3, label='PARSEC')
    ax.invert_yaxis()
    ax.set(xlabel=r'$(G_{BP}-G_{RP})$' + ('' if reddened else r'$_0$'), ylabel=r'$M_G$', title=title or ('CMD (reddened isochrone)' if reddened else 'De-reddened CMD'))
    ax.legend()
    return f


def save_outputs(tag: str, df_ext: pd.DataFrame, iso_single: pd.DataFrame | None = None,
                 iso_grid: pd.DataFrame | None = None, out_dir: str = OUT_DIR, parsec_raw: bytes | None = None, photsys: str | None = None) -> dict:
    """CSV exports, index=False (+ the raw PARSEC .dat when given)."""
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    p = os.path.join(out_dir, f'{tag}_extinction_corrected.csv'); df_ext.to_csv(p, index=False); paths['extinction'] = p
    if iso_single is not None:
        p = os.path.join(out_dir, f'{tag}_iso_single.csv'); iso_single.to_csv(p, index=False); paths['iso_single'] = p
    if iso_grid is not None:
        p = os.path.join(out_dir, f'{tag}_grid_iso_aligned.csv'); iso_grid.to_csv(p, index=False); paths['iso_grid'] = p
    if parsec_raw is not None:
        p = os.path.join(out_dir, f'{tag}_PARSEC_{_photsys(photsys)["key"]}.dat'); open(p, 'wb').write(parsec_raw); paths['parsec_raw'] = p
    return paths


# ------------------------------ pluggable dust + likelihood isochrone fit ------------------------------
def get_dust_ebv(source: str, df: pd.DataFrame, d_pc: float | None = None, **kw):
    """E(B-V) from a selectable dust source. Returns (ebv_array_or_None, info).
    TERMINOLOGY: 'sfd' = 2-D IRSA SFD map (total Galactic column along the line of sight: an UPPER bound for a nearby cluster);
    'bayestar' = 3-D map evaluated AT the cluster distance d_pc (Dec > -30 deg only; needs dustmaps + its data file);
    'free' = no map: returns None and the A_V is fitted from the CMD itself.
    WORKFLOW: 1) sfd -> get_ebv_info(**kw); 2) bayestar -> query at (ra, dec, d_pc) of the cluster centre, rescale to E(B-V);
    3) free -> (None, info). An unavailable source raises RuntimeError (never silently falls back to another map)."""
    n = len(df)
    if source == 'sfd':
        return get_ebv_info(df, **kw)
    if source == 'free':
        return None, dict(n_queries=0, n_failed=0, note='A_V is a free parameter of the isochrone fit')
    if source == 'bayestar':
        if d_pc is None:
            raise ValueError('bayestar needs the cluster distance d_pc.')
        try:
            import astropy.units as u
            from astropy.coordinates import SkyCoord
            from dustmaps.bayestar import BayestarQuery
        except ImportError as e:
            raise RuntimeError(f'bayestar needs the `dustmaps` package and its downloaded map ({e}).')
        try:
            q = BayestarQuery(version=BAYESTAR_VERSION)
            c = SkyCoord(ra=_ra_median(df[COL['ra']]) * u.deg, dec=float(np.nanmedian(df[COL['dec']])) * u.deg,
                         distance=d_pc * u.pc, frame='icrs')
            v = float(q(c, mode='median')) * BAYESTAR_TO_EBV
        except Exception as e:
            raise RuntimeError(f'Bayestar query failed (map not downloaded?): {e}')
        if not np.isfinite(v):
            raise RuntimeError('Bayestar has no coverage at this position / distance (needs Dec > -30 deg).')
        return np.full(n, v), dict(n_queries=1, n_failed=0, source='bayestar')
    raise ValueError(f"Unknown dust source {source!r}; use 'sfd', 'bayestar' or 'free'.")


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


def _iso_curve(iso0: pd.DataFrame, max_label: int = ISO_MAX_LABEL):
    """Intrinsic isochrone as a dense polyline with a number-density weight per point.
    TERMINOLOGY: c0 = (BP-RP)_0, M = M_G; weight_k = Chabrier dN/dlogM at the point x |d log M| to the next point = how many stars of a
    coeval population sit on that stretch of the curve (fast evolutionary phases are thin).
    WORKFLOW: 1) keep label <= max_label, order by mass; 2) resample each segment to <= ISO_DENSE_STEP_MAG in the CMD plane;
    3) interpolate log(mass) along the same parameter; 4) weight = phi(M) |d logM|, normalised to sum 1."""
    from . import imf as IMF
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
    w = np.maximum(IMF.phi_chabrier(10 ** l) * dl, 1e-30)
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
    kg, kb, kr = LAW.ratios(c0, av, photsys, law)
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
        reach = float(curve[1].max()) + dm_prior + float(LAW.ratios(curve[0][np.argmax(curve[1])], av_prior or 0.0, photsys, law)[0]) * (av_prior or 0.0)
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
                av_prior=av_prior, av_prior_sigma=None if free_av else sig_av, av_max=av_max, ext_law=LAW._law(law), dm_prior=dm_prior, dm_prior_sigma=float(dm_prior_sigma), p_binary_seq=full['p_binary_seq'], p_outlier=full['p_outlier'],
                f_bin_pegged=peg, fit_valid=peg != 'upper', av_pegged=av_peg, mag_limit=lim)   # additive (av_pegged: A_V sits on its bound, so the BOUND not the CMD set A_V and d_iso; never alters the fit): 'upper' = f_bin at ~1 -> A_V / age / distance of this fit are not constrained


def fit_isochrone_ages(stars: pd.DataFrame, isos: dict, dm_prior: float, av_prior: float | None = None,
                       dust_source: str = DUST_SOURCE, **kw) -> pd.DataFrame:
    """Run fit_isochrone_likelihood for several isochrones {logAge: iso0}; rows sorted by BIC.
    TERMINOLOGY: delta_BIC = BIC - min(BIC); > 10 = strong evidence against that age (Kass & Raftery 1995).
    NOTE: PARSEC isochrones of different ages come from separate CMD requests, so this needs the grid (network) or the local PARSEC grid."""
    rows = []
    for la, iso0 in isos.items():
        r = fit_isochrone_likelihood(stars, iso0, dm_prior, av_prior, dust_source, **kw)
        rows.append(dict(logAge=la, **{k: v for k, v in r.items() if k not in ('p_binary_seq', 'p_outlier')}))
    df = pd.DataFrame(rows).sort_values('bic').reset_index(drop=True)
    df['delta_bic'] = df['bic'] - df['bic'].min()
    return df
