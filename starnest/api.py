"""
api.py -- FastAPI server that runs the REAL StarNest modules for the StarNest front end.
Run:   pip install -e ".[api]"
       uvicorn starnest.api:app --host 127.0.0.1 --port 8000
The front end probes GET /api/health; if it answers, every analysis call goes here (real GMM-BIC, IRSA
extinction, PARSEC isochrone, isochrone-based masses). Otherwise the page falls back to its in-browser engine.
State is kept in memory PER VISITOR: the page served from '/' sets a cookie (sn_sid); every request is mapped to its own STATE.
Requests without the cookie (page opened from a file, local use) share one 'default' session. Idle sessions expire; at most SESSION_MAX are kept.

TERMINOLOGY
  members_latest.csv : GMM output (PMemb >= cutoff)   |  analysis : members + extinction/DM/colour/mass/type
  MC_Mass            : mass per star; here interpolated on the PARSEC main-sequence (M_G -> Mass), else L(M) fallback

WORKFLOW
  upload-raw -> run-gmm (cuts, BIC-GMM, classify) -> compute-cmd (E(B-V), A_V, DM, PARSEC, masses)
  -> compute-kinematics / compute-imf (both read the analysis table) -> download-* (CSV)
"""
from __future__ import annotations

import contextvars
import io
import json
import math
import sklearn
import os
import re
import threading
import time
import uuid
import zlib

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import binaries as BIN
from . import dynamics as DYN
from . import ext_law as LAW
from . import extinction_isochrone as EXT
from . import gmm as GMM
from . import imf as IMF
from . import kinematics as KIN
from .gaia_release import ReleaseMismatch, gspphot_crosscheck, load_gaia_csv
from .schemas import (BinariesReq, ComputeCmdReq, DynamicsReq, GmmDiagReq, ImfReq, IsoFitReq, KinematicsReq, RunGmmReq,
                     VelocitiesReq)

# ===================== GLOBAL CONFIGURATION =====================
API_PREFIX = '/api'
ROOT = os.environ.get('STARNEST_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root: index.html, assets/, images/
FRONTEND_HTML = os.path.join(ROOT, 'index.html')                                          # served at '/'
MEMBERS_NAME = 'members_latest.csv'
AV_PER_EBV = EXT.AV_PER_EBV
EVOLVED_TYPES = {'White Dwarf', 'Red Giant / Supergiant'}      # masses from L(M)/MS-interp invalid for these
COMPLETENESS_G50, COMPLETENESS_W = 17.2, 0.65                  # ASSUMED logistic curve: fallback only, used when no measured curve exists (assumed=True)
MASS_QUALITY_OK = ('isochrone', 'user')                          # MC_Mass_src values whose masses are trusted (approx_ML = crude L(M) fallback)
EVOLVED_MIN_LABEL = 2                                          # PARSEC label >= 2 = past the main sequence
PMS_MAX_LOGAGE = 8.7                                           # 0.2 Msun stars reach the main sequence by ~0.5 Gyr: no 'Pre-Main Sequence' label for older clusters
MIN_STARS_ISOFIT = 15                                          # keep the red dwarfs in the isochrone fit when fewer brighter stars than this remain
KEEP_ROWS_MAX = 250000
SESSION_COOKIE = 'sn_sid'
SESSION_MAX = 20                                               # sessions kept in memory (oldest idle one is dropped)
SESSION_TTL_S = 6 * 3600                                       # idle time after which a session is dropped
MAX_UPLOAD_MB = int(os.environ.get('STARNEST_MAX_UPLOAD_MB', 50))     # the public app keeps 50; the Phase 6 batch run sets a larger value (full-depth cone files are 100-250 MB)
# =================================================================

def _new_state() -> dict:
    return dict(files={}, members=None, analysis=None, iso=None, parsec=None, imf_bins=None, imf_chi2=None, name='Cluster',
                completeness=None, file_info={}, iso0=None, ext=None, gmm_diag=None, gmm_res=None, binaries=None, velocities=None, dynamics=None, isofit=None, imf_res=None, iso_stale=None, release=None, fit_min_override=None,
                uploads={}, last_run=None)                     # uploads: name -> /upload-raw reply; last_run: the newest /run-gmm (GET /session gives both back after a page refresh)


_SESSIONS: dict = {}                                           # sid -> {'s': state dict, 't': last use}
_SESSIONS_LOCK = threading.RLock()                             # sync routes run in a thread pool: prune / evict / create must be atomic
_sid_var: contextvars.ContextVar = contextvars.ContextVar('sn_sid', default='default')


class _SessionState:
    """dict-like view of the CURRENT visitor's state (the visitor is set per request by the middleware below)."""
    def _d(self) -> dict:
        sid, now = _sid_var.get(), time.time()
        with _SESSIONS_LOCK:                                   # one thread at a time may prune, evict or create (no KeyError / lost session)
            for k in [k for k, v in _SESSIONS.items() if k != 'default' and now - v['t'] > SESSION_TTL_S]:
                _SESSIONS.pop(k, None)
            if sid not in _SESSIONS:
                while len(_SESSIONS) >= SESSION_MAX:
                    _SESSIONS.pop(min(_SESSIONS, key=lambda k: _SESSIONS[k]['t']), None)
                _SESSIONS[sid] = dict(s=_new_state(), t=now)
            _SESSIONS[sid]['t'] = now
            return _SESSIONS[sid]['s']

    def __getitem__(self, k): return self._d()[k]
    def __setitem__(self, k, v): self._d()[k] = v
    def get(self, k, default=None): return self._d().get(k, default)
    def __contains__(self, k): return k in self._d()


STATE = _SessionState()


def _stale_isochrone_message() -> str | None:
    """TERMINOLOGY  stale isochrone: the analysis table's masses came from an isochrone fetched for one (logAge, [M/H]), but the inputs on the
    Isochrone tab have since changed and the new isochrone has NOT been fetched (a no-network refresh cannot fetch it).
    WORKFLOW  1) read STATE['iso_stale'] (set by compute_cmd); 2) None -> fine; 3) else return the sentence every dependent route shows."""
    st = STATE['iso_stale']
    if not st:
        return None
    ps = lambda k: f" ({st[k]})" if st.get('photsys') != st.get('requested_photsys') else ''       # named only when the passbands are what changed
    return (f"The isochrone masses are stale: they were assigned with logAge {st['logAge']}, [M/H] {st['mh']}{ps('photsys')} but the inputs are now logAge "
            f"{st['requested_logAge']}, [M/H] {st['requested_mh']}{ps('requested_photsys')} and that isochrone has not been fetched. Press 'Apply Extinction & Fetch PARSEC' "
            f"on the Isochrone tab, then run this step again.")

app = FastAPI(title='StarNest backend')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'], expose_headers=['Content-Disposition'])


@app.exception_handler(RequestValidationError)
async def _validation_400(request: Request, exc: RequestValidationError):
    """Bad request body -> HTTP 400 whose `detail` names each offending field (front end shows string details verbatim)."""
    parts = []
    for e in exc.errors():
        loc = [str(x) for x in e.get('loc', ()) if x not in ('body', 'query', 'path')]
        parts.append(f"{'.'.join(loc) or 'body'}: {e.get('msg', 'invalid')}")
    return JSONResponse(status_code=400, content=dict(detail='Invalid request: ' + '; '.join(parts), fields=[p.split(':')[0] for p in parts]))


@app.middleware('http')
async def _session_middleware(request: Request, call_next):
    # visitor id: cookie (page served by this app) -> X-Session-Id header / ?sid= (page hosted elsewhere, e.g. Streamlit wrapper)
    sid = request.cookies.get(SESSION_COOKIE) or request.headers.get('x-session-id') or request.query_params.get('sid') or ''
    tok = _sid_var.set(sid if re.fullmatch(r'[0-9a-zA-Z_-]{8,64}', sid) else 'default')
    try:
        return await call_next(request)
    finally:
        _sid_var.reset(tok)


# ------------------------------- helpers -------------------------------
def _pv(p: dict, key: str, default):
    """Request value with a default that also covers an explicit JSON null (the browser sends null for a blank number box: JSON.stringify(NaN))."""
    v = p.get(key)
    return default if v is None else v


def _none(o):
    """NaN/inf -> None recursively, numpy -> python (strict JSON)."""
    if isinstance(o, dict):
        return {k: _none(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_none(v) for v in o]
    if isinstance(o, np.ndarray):
        return _none(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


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
        mass, lab, _ = EXT.isochrone_masses(mg, c, iso)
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


def get_rows(name: str) -> pd.DataFrame:
    if name == MEMBERS_NAME:
        if STATE['members'] is None:
            raise HTTPException(400, 'No member stars loaded. Run GMM Analysis or upload a custom CSV first.')
        return STATE['members']
    if name not in STATE['files']:
        raise HTTPException(400, f"File '{name}' not found on the server. Upload it again.")
    return STATE['files'][name]


def analysis_rows(name: str) -> pd.DataFrame:
    a = STATE['analysis']
    if a is not None and a['src'] == name:
        return a['df']
    df = get_rows(name)
    if 'M_G_corr' not in df or 'bp_rp_corr' not in df:
        d, _ = EXT.apply_extinction(df, mode='fixed', ebv_fixed=0.0)
        df = d
    return derive_columns(df)


def _csv(df, name):
    if df is None or not len(df):
        raise HTTPException(404, 'Nothing to download yet: run the analysis first.')
    return Response(df.to_csv(index=False), media_type='text/csv', headers={'Content-Disposition': f'attachment; filename={name}'})


# ------------------------------- endpoints -------------------------------
@app.get('/_stcore/health')
@app.get('/healthz')
def platform_health():
    """Health probe for hosts that check the Streamlit path (Streamlit Community Cloud runs streamlit_app/streamlit_app.py, which serves this ASGI app in-process)."""
    return Response('ok', media_type='text/plain')


@app.get(API_PREFIX + '/health')
def health():
    return dict(status='ok', engine='python', modules=['gmm', 'extinction_isochrone', 'kinematics', 'imf'],
                releases=['DR3', 'DR4'], features=['release_adapter', 'dr4_cut_controls'])   # additive: the page enables its release controls from these


@app.post(API_PREFIX + '/upload-raw')
async def upload_raw(file: UploadFile = File(...), release: str = Form('auto'), plx_correction: str = Form('auto'), phot_offset: str = Form('none')):
    """Read a Gaia CSV. `release` = auto | DR3 | DR4; a value that contradicts the columns is refused (400). Reply keys are additive:
    filename, n_rows (unchanged) + release, release_detected, schema, epoch, parallax_correction, missing_columns, warnings, completeness.
    `plx_correction` = auto | bias_column | none (DR4 per-star parallax bias; DR3 is never corrected).
    `phot_offset` = none | dr3_equivalent (optional DR4 -> DR3-scale photometric shift, G < 18 only; off by default)."""
    name = re.sub(r'[^A-Za-z0-9._-]', '_', os.path.basename(file.filename or 'upload.csv'))
    raw = await file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)          # never buffer more than one byte past the limit
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f'File larger than {MAX_UPLOAD_MB} MB.')
    try:
        df, info = load_gaia_csv(io.BytesIO(raw), release, plx_correction, phot_offset)
    except ReleaseMismatch as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(400, f'Could not read CSV: {e}')
    if len(df) > KEEP_ROWS_MAX:
        raise HTTPException(413, f'File too large ({len(df)} rows > {KEEP_ROWS_MAX}).')
    STATE['files'][name] = df
    STATE['file_info'][name] = info
    reply = dict(filename=name, n_rows=len(df), release=info['release'], release_detected=info['release_detected'], schema=info['schema'],
                epoch=info['epoch'], parallax_correction=info['parallax_correction'], missing_columns=GMM.validate_columns(df),
                target=info['target'], warnings=info['warnings'], completeness=info['completeness'],
                parallax_bias_median=info.get('parallax_bias_median'), n_parallax_corrected=info.get('n_parallax_corrected'),
                photometric_offset=info.get('photometric_offset', 'none'), photometric_offset_values=info.get('photometric_offset_values'),
                photometric_offset_g_max=info.get('photometric_offset_g_max'), n_photometry_shifted=info.get('n_photometry_shifted'))
    STATE['uploads'][name] = reply
    return reply


@app.post(API_PREFIX + '/run-gmm')
def run_gmm(req: RunGmmReq):
    p = req.model_dump(exclude_unset=True)
    raw = get_rows(p['filename'])
    miss = GMM.validate_columns(raw)
    if miss:
        raise HTTPException(400, f'Missing required columns: {miss}')
    finfo = STATE['file_info'].get(p['filename']) or {}
    release = finfo.get('release') or 'DR3'
    preset_name = 'DR3' if p.get('quality_preset') == 'dr3' else release            # 'dr3' forces the DR3-equivalent cuts on a DR4 file (sensitivity run)
    pre = GMM.quality_for(preset_name)
    q = dict(RUWE_MAX=_pv(p, 'ruwe_max', pre['RUWE_MAX']), E_PM_MAX=_pv(p, 'epmra_max', pre['E_PM_MAX']), E_PMRA_MAX=_pv(p, 'epmra_max', pre['E_PM_MAX']),
             E_PMDE_MAX=_pv(p, 'epmde_max', pre['E_PM_MAX']), PLX_SNR_MIN=_pv(p, 'plx_err_min', pre['PLX_SNR_MIN']),
             GOFAL_MAX=_pv(p, 'gofal_max', pre['GOFAL_MAX']), NPER_MIN=_pv(p, 'nper_min', pre['NPER_MIN']), DROP_UNRELIABLE=_pv(p, 'drop_unreliable', pre['DROP_UNRELIABLE']),
             KEEP_UNVETTED=_pv(p, 'keep_unvetted', pre['KEEP_UNVETTED']))
    clean = GMM.apply_quality_cuts(raw, q)
    d_lit, half_width, auto = _pv(p, 'distance_lit', 341.0), _pv(p, 'half_width', 195.5), None
    if p.get('half_width_mode') == 'auto' and p.get('distance_lit') is None:
        raise HTTPException(400, 'The half width can only be calculated when the distance of the cluster is given.')
    gmm_kw = dict(cutoff=_pv(p, 'cutoff', 0.5), k=p.get('k'), plx_zp=p.get('plx_zp', 0.0) or 0.0, optimizer=_pv(p, 'gmm_opt', GMM.OPTIMIZER),
                  cluster_rule=p.get('cluster_rule') or GMM.CLUSTER_RULE, lit_pm=p.get('lit_pm') or GMM.LIT_PM, lit_plx=p.get('lit_plx') or GMM.LIT_PLX)
    try:
        if p.get('half_width_mode') == 'auto':
            auto = GMM.auto_half_width(clean, d_lit, **gmm_kw)
            half_width = auto['half_width']
        res = GMM.run_gmm(clean, distance_lit_pc=d_lit, half_width_pc=half_width, **gmm_kw)
    except ValueError as e:
        raise HTTPException(400, str(e))
    zp = p.get('plx_zp', 0.0) or 0.0
    optimizer_used = _pv(p, 'gmm_opt', GMM.OPTIMIZER)
    dist = res.summary['distance_from_members_pc']
    dm = 5 * math.log10(dist) - 5 if math.isfinite(dist) else 7.66
    ebv_raw = p.get('ebv_ui')
    ebv_stamp = float(ebv_raw) if ebv_raw not in (None, '') and float(ebv_raw) > 0 else None   # only an EXPLICIT value is used and recorded

    def enrich(df):
        """Stage 1 must not invent an extinction. With no explicit E(B-V): observed plane (M_G_obs, bp_rp_obs) is used only for the
        PROVISIONAL Star_Type colours, and no M_G_corr/bp_rp_corr/MC_Mass columns are written. With an explicit E(B-V) the old behaviour
        is kept AND the value is stamped in column E_BV_used so a downstream reader can tell what was assumed."""
        d = df.copy()
        if ebv_stamp is None:
            d['M_G_obs'] = d[GMM.COL['gmag']] - dm
            d['bp_rp_obs'] = d[GMM.COL['color']]
            d['Star_Type'] = [classify_star(a, b) for a, b in zip(d['M_G_obs'], d['bp_rp_obs'])]   # reddened plane: provisional only
            d['Star_Type_src'], d['Star_Type_plane'] = 'auto', 'observed (provisional)'
            d['type of stars'] = d['Star_Type']
            return d
        av = AV_PER_EBV * ebv_stamp
        d['E_BV_used'] = ebv_stamp
        ps = EXT.resolve_photsys(None, finfo.get('release'), d.columns)[0]
        kg, kb, kr = LAW.ratios(LAW.intrinsic_colour(d[GMM.COL['color']].to_numpy(float), av, ps), av, ps)
        d['A_G'], d['A_BP'], d['A_RP'] = kg * av, kb * av, kr * av
        d['M_G_corr'] = d[GMM.COL['gmag']] - dm - d['A_G']
        if GMM.COL['bp'] in d and GMM.COL['rp'] in d:
            d['bp_rp_corr'] = (d[GMM.COL['bp']] - d['A_BP']) - (d[GMM.COL['rp']] - d['A_RP'])
        else:
            d['bp_rp_corr'] = d[GMM.COL['color']] - (d['A_BP'] - d['A_RP'])
        d['bprp_corr_ok'] = d['bp_rp_corr'].between(*EXT.BPRP0_RANGE)
        return derive_columns(d)

    members, field = enrich(res.members), res.non_members
    STATE['members'], STATE['analysis'], STATE['iso'], STATE['parsec'] = members, None, None, None
    STATE['release'] = finfo.get('release')                                   # decides the isochrone passbands (photsys = 'auto')
    STATE['epoch'] = finfo.get('epoch')                                       # astrometric epoch of the raw file (J2016.0 / J2017.5), shown on kinematics outputs
    STATE['iso0'], STATE['ext'], STATE['iso_stale'] = None, None, None
    STATE['gmm_res'], STATE['binaries'], STATE['velocities'], STATE['dynamics'], STATE['isofit'], STATE['imf_res'] = res, None, None, None, None, None
    STATE['imf_bins'], STATE['imf_chi2'], STATE['gmm_diag'], STATE['fit_min_override'] = None, None, None, None
    # measured completeness: quality-cut survivors / raw stars, both inside the same distance window (see gmm.completeness_curve)
    raw_win = GMM.distance_window(raw, d_lit, half_width, zp)
    clean_win = res.working
    if GMM.COMPLETE_PREFILTER and p.get('complete_prefilter', True) is not False and len(res.members) >= 5:
        # same cluster-compatible subset on both sides of the ratio: raw (before quality cuts) vs cleaned (after)
        raw_win = GMM.cluster_compatible(raw_win, res.members)
        clean_win = GMM.cluster_compatible(clean_win, res.members)
    STATE['completeness'] = GMM.completeness_curve(raw_win, clean_win, bins=GMM.G_BINS_BY_RELEASE.get(release, GMM.G_BINS), frac=p.get('complete_frac'))
    STATE['completeness']['prefiltered'] = bool(GMM.COMPLETE_PREFILTER and p.get('complete_prefilter', True) is not False)
    STATE['name'] = os.path.splitext(p['filename'])[0]
    ra, de, col, g = GMM.COL['ra'], GMM.COL['dec'], GMM.COL['color'], GMM.COL['gmag']
    colors = {'Main Sequence': '#00FFFF', 'Pre-Main Sequence': '#BA8E23', 'White Dwarf': '#000000', 'Red Giant / Supergiant': '#FF0000'}
    s = res.summary
    out = dict(
        ra_dec=dict(members=dict(ra=members.get(ra, pd.Series(dtype=float)).tolist(), dec=members.get(de, pd.Series(dtype=float)).tolist(),
                                 color=[colors[t] for t in members['Star_Type']], star_type=members['Star_Type'].tolist(),
                                 pmemb=members['PMemb'].round(6).tolist()),
                    field=dict(ra=field.get(ra, pd.Series(dtype=float)).tolist(), dec=field.get(de, pd.Series(dtype=float)).tolist())),
        vpd=dict(members=dict(pmra=members['pmRA'].tolist(), pmdec=members['pmDE'].tolist(), color=[colors[t] for t in members['Star_Type']]),
                 field=dict(pmra=field['pmRA'].tolist(), pmdec=field['pmDE'].tolist())),
        plx_Cmd=dict(members_plx=members['Plx'].tolist(), field_plx=field['Plx'].tolist(),
                     members_color=members[col].tolist(), members_gmag=members[g].tolist(),
                     field_color=field[col].tolist(), field_gmag=field[g].tolist()),
        stats=dict(n_input=len(clean), total=s['n_in_window'], n_fit=s['n_fit'], k=s['k'], bic={str(k): v for k, v in res.bic.items()},
                   cluster_component=res.cluster_component, components=res.components, k_table=res.k_table,
                   methods=dict(engine='scikit-learn ' + sklearn.__version__ + ' GaussianMixture(full)', optimizer=optimizer_used, tol=(GMM.GMM_TOL if optimizer_used == 'converged' else 1e-3), max_iter=(GMM.GMM_MAX_ITER if optimizer_used == 'converged' else 100), n_init=GMM.N_INIT, n_dense_starts=(GMM.N_DENSE_STARTS if optimizer_used == 'converged' else 0), reg_covar=1e-6, random_state=GMM.RANDOM_STATE, k_mode=('fixed' if p.get('k') else 'BIC over 2..6'), cutoff=_pv(p, 'cutoff', 0.5), distance_lit=d_lit, half_width=half_width, plx_zp=zp), members=s['n_members'], field=s['n_non_members'], threshold=_pv(p, 'cutoff', 0.5),
                   mss_metric=round(s['mss'], 4), median_plx=round(s['median_plx'], 4) if math.isfinite(s['median_plx']) else 0,
                   distance_from_members_pc=round(dist, 1) if math.isfinite(dist) else 0,
                   release=release, quality_preset=preset_name, quality_used={k: v for k, v in q.items() if k not in ('E_PMRA_MAX', 'E_PMDE_MAX')},
                   parallax_correction=finfo.get('parallax_correction', 'none'), unvetted=GMM.unvetted_report(raw),
                   photometric_offset=finfo.get('photometric_offset', 'none'), gspphot=gspphot_crosscheck(members),
                   file_completeness=finfo.get('completeness'), file_warnings=finfo.get('warnings', [])),
        classification_counts=members['Star_Type'].value_counts().to_dict(), run_id=uuid.uuid4().hex[:12])
    out['stats'].update(cluster_rule=p.get('cluster_rule') or GMM.CLUSTER_RULE, lit_pm=p.get('lit_pm') or GMM.LIT_PM, lit_plx=p.get('lit_plx') or GMM.LIT_PLX,
                        window=dict(distance=d_lit, half_width=half_width, distance_given=p.get('distance_lit') is not None,
                                    half_width_source='calculated' if auto else 'typed' if p.get('half_width') is not None else 'default', auto=auto,
                                    **GMM.window_check(clean, res.members, d_lit, half_width, zp)))
    out = _none(out)
    STATE['last_run'] = dict(run_id=out['run_id'], filename=p['filename'], blob=zlib.compress(json.dumps(out).encode(), 1))      # packed: a wide field is several MB
    return out


@app.get(API_PREFIX + '/session')
def session_state(filename: str = ''):
    """What the server still holds for this visitor, so the page can come back after a browser refresh. Changes nothing.
    filename = the raw file the page was working on. Reply: upload = the /upload-raw reply of that file (None: not held any more);
    run = the newest /run-gmm reply if it was made from that file, else None."""
    up, last = STATE['uploads'].get(filename), STATE['last_run']
    run = json.loads(zlib.decompress(last['blob'])) if up and last and last['filename'] == filename and STATE['members'] is not None else None
    return dict(upload=up, run=run)


@app.post(API_PREFIX + '/compute-cmd')
def compute_cmd(req: ComputeCmdReq):
    """Workflow: members CSV -> IRSA E(B-V) (mean) -> E(B-V) in front of the cluster -> per-star extinction columns -> CMD 3.9 PARSEC (Gaia EDR3 or DR4 passbands, A_V forwarded) -> fit.
    iso_extinction='reddened' (default): the MEAN A_V is sent to CMD, stars are plotted observed (G-DM, BP-RP) -> extinction applied once, in the isochrone.
    iso_extinction='intrinsic': CMD gets A_V=0 and the stars are de-reddened (reference code) -> extinction applied once, in the stars.
    photsys='auto' (default): isochrone passbands follow the release of the file (DR3 -> gaiaEDR3, DR4 -> gaiaDR4); see EXT.resolve_photsys.
    allow_network=False (automatic refreshes): only cached IRSA / PARSEC values are used, nothing is requested from the shared servers."""
    p = req.model_dump(exclude_unset=True)
    members = get_rows(p['members_filename'])
    age, mh = float(p['age']), float(p.get('metallicity') or 0.0)
    mode = p.get('ebv_mode') or EXT.EBV_MODE
    handling = p.get('iso_extinction') or 'reddened'
    allow_net = p.get('allow_network', True) is not False
    if handling not in ('reddened', 'intrinsic'):
        raise HTTPException(400, f"iso_extinction must be 'reddened' or 'intrinsic', got {handling!r}")
    if age < EXT.LOGAGE_FLOOR:
        raise HTTPException(400, f'logAge {age} below PARSEC floor {EXT.LOGAGE_FLOOR}')
    if age > EXT.LOGAGE_CEIL:
        raise HTTPException(400, f'logAge {age} above PARSEC ceiling {EXT.LOGAGE_CEIL}')
    if mode == 'fixed' and p.get('ebv') is None:
        raise HTTPException(400, "mode='fixed' requires ebv_fixed")
    wf = dict(n_members=len(members), irsa=dict(), extinction=dict(), parsec=dict(), fit=dict())
    notes = []
    src_release = STATE['release'] if p['members_filename'] == MEMBERS_NAME else (STATE['file_info'].get(p['members_filename']) or {}).get('release')
    photsys, photsys_why, photsys_warn = EXT.resolve_photsys(p.get('photsys'), src_release, members.columns)
    if photsys_warn:
        notes.append('WARNING: ' + photsys_warn)
    kw = dict(plx_zp=p.get('plx_zp') or 0.0, use_cluster_dm=p.get('use_cluster_dm') is not False, photsys=photsys, law=p.get('ext_law'),
              distance_corr=p.get('dust_distance_corr'), ebv_override=p.get('ebv_override'))
    try:
        try:
            d, meta = EXT.apply_extinction(members, mode=mode, ebv_fixed=p.get('ebv'), cache_only=not allow_net, **kw)
            wf['irsa'] = dict(state='done' if mode != 'fixed' else 'manual', mode=mode, queries=meta['irsa_queries'], failed=meta['irsa_failed'],
                              dropped_stars=meta['irsa_dropped_stars'], source=meta['irsa_source'], average=meta['E_BV_map'], n=meta['E_BV_map_n'],
                              min=meta['E_BV_map_min'], max=meta['E_BV_map_max'], edited=meta['E_BV_edited'], scaled=meta['E_BV_scaled'])
            if meta['irsa_fallback']:
                notes.append('WARNING: ' + meta['irsa_fallback'])
        except EXT.NetworkNotAllowed:             # automatic refresh before the user pressed Apply: use the typed E(B-V), ask nobody
            if p.get('ebv') is None:
                raise ValueError('Press "Apply Extinction & Fetch PARSEC" to query IRSA (or choose mode fixed and type an E(B-V)).')
            d, meta = EXT.apply_extinction(members, mode='fixed', ebv_fixed=_pv(p, 'ebv_override', p['ebv']), **kw)
            meta['mode'] = 'fixed (IRSA not queried yet)'
            wf['irsa'] = dict(state='pending', mode=mode)
            notes.append('IRSA / PARSEC have not been queried yet: showing the typed E(B-V). Press "Apply Extinction & Fetch PARSEC".')
    except RuntimeError as e:
        raise HTTPException(502, f'{e}. Switch E(B-V) mode to fixed and type a value.')
    except ValueError as e:
        raise HTTPException(400, str(e))
    av_mean = meta['A_V_mean']
    wf['extinction'] = dict(E_BV_mean=meta['E_BV_mean'], E_BV_std=meta['E_BV_std'], A_V_mean=av_mean, A_G=meta['A_G'],
                            A_BP=meta['A_BP'], A_RP=meta['A_RP'], ext_law=meta['ext_law'], E_BV_map=meta['E_BV_map'], dust_factor=meta['dust_factor'],
                            dust_corrected=meta['dust_corrected'], AV_PER_EBV=EXT.AV_PER_EBV, DM=meta['DM'], d_pc=meta['d_pc'])
    av_send = round(av_mean, 3) if handling == 'reddened' else 0.0

    iso0 = iso_plot = raw_used = None
    check = None
    try:
        r0 = EXT.get_parsec(round(age, 4), round(mh, 4), 0.0, cache_only=not allow_net, photsys=photsys)             # intrinsic: masses, de-reddened plane, shift check
        iso0 = r0['iso']
        rU = r0
        if handling == 'reddened' and av_send > 0.0005:
            try:
                rU = EXT.get_parsec(round(age, 4), round(mh, 4), av_send, cache_only=not allow_net, photsys=photsys)
            except EXT.NetworkNotAllowed:                    # E(B-V) was edited: redden the isochrone at hand (within 0.01 mag of CMD at A_V = 1), nothing is requested
                rU = dict(iso=LAW.redden(iso0, av_send, photsys, 'cmd'), raw=None, params={}, info=dict(source='local_law', service='reddened here (ext_law.py)', ssl_verified=True))
                notes.append('Preview: the isochrone was reddened locally for this E(B-V). Press "Apply Extinction & Fetch PARSEC" for the CMD version.')
            check = EXT.check_reddening_shift(iso0, rU['iso'], av_send)
            if check['ok'] is False:
                notes.append('WARNING: ' + check['message'])
        iso_plot, raw_used = rU['iso'], rU['raw']
        wf['parsec'] = dict(state='done', rows=int(len(iso_plot)), kb=round(len(raw_used or b'') / 1024, 1), logAge=age, MH=mh, A_V_sent=av_send,
                            system=EXT.PHOTSYSTEMS[photsys]['short'] + ' (Vega)', photsys=photsys, photsys_reason=photsys_why, service=rU['info'].get('service', f'CMD {EXT.CMD_VERSION}'), tls_verified=bool(rU['info'].get('ssl_verified')),
                            file_url=rU['info'].get('source_url'), check=check, source=rU['info'].get('source', 'cmd'),
                            interpolated=rU['info'].get('interpolated'), grid_source=rU['info'].get('grid_source'))
        if rU['info'].get('grid_note'):
            notes.append(f"Local PARSEC grid not used ({rU['info']['grid_note']}); CMD was queried instead.")
        if check is not None and rU['info'].get('source') in ('local_grid', 'local_law'):
            check['independent'] = False                         # the shift was applied by us with the same coefficients: sanity check only
            check['message'] = 'reddening applied analytically by this app; sanity check only, not independent'
    except EXT.NetworkNotAllowed:
        wf['parsec'] = dict(state='pending')
        notes.append('PARSEC not fetched yet: press "Apply Extinction & Fetch PARSEC" (one request per logAge / [M/H] / A_V).')
    except (EXT.CMDRequestError, RuntimeError, KeyError, ValueError) as e:        # CMD down / rejected: keep going, tell the user
        wf['parsec'] = dict(state='failed', error=str(e))
        notes.append(f'PARSEC download failed ({e}); isochrone not drawn and masses use the L(M) fallback.')
    d = derive_columns(d, iso=iso0)
    d['E_BV_used'] = meta['E_BV_mean']                      # the E(B-V) actually behind M_G_corr / bp_rp_corr in this table
    prior, prior_ext = STATE['analysis'], STATE['ext']
    # A refresh that could NOT fetch this (logAge, [M/H]) (no network on an automatic refresh, or CMD down) must not replace a table whose masses
    # came from a real isochrone with one that only has the L(M) fallback: keep the good table, flag it stale, and let dependent steps say so.
    keep_prior = (iso0 is None and prior is not None and prior['src'] == p['members_filename'] and prior_ext is not None
                  and 'MC_Mass_src' in prior['df'] and bool((prior['df']['MC_Mass_src'] == 'isochrone').any()))
    if keep_prior:
        STATE['iso_stale'] = dict(logAge=prior_ext.get('logAge'), mh=prior_ext.get('MH'), requested_logAge=age, requested_mh=mh,
                                  photsys=prior_ext.get('photsys'), requested_photsys=photsys)
        notes.append(f"Isochrone for logAge {age}, [M/H] {mh} ({photsys}) is not fetched: the mass table from logAge {prior_ext.get('logAge')} is kept but marked stale. "
                     "Press \"Apply Extinction & Fetch PARSEC\" to refresh it.")
    else:
        STATE['iso_stale'] = None
        STATE['iso'] = iso_plot
        STATE['parsec'] = dict(raw=raw_used, name=f'PARSEC_{photsys}_logAge{age:.2f}_MH{mh:+.2f}_AV{av_send:.3f}.dat') if raw_used else None
        prev, prev_ext = STATE['analysis'], STATE['ext'] or {}
        same = (prev is not None and prev_ext.get('photsys') == photsys and prev_ext.get('law') == meta['ext_law'] and prev['src'] == p['members_filename'] and prev_ext.get('DM') == meta['DM']
                and prev_ext.get('A_V') == av_mean and 'MC_Mass' in prev['df'] and 'MC_Mass' in d
                and np.array_equal(prev['df']['MC_Mass'].to_numpy(float), d['MC_Mass'].to_numpy(float), equal_nan=True))
        if same:                                                  # identical refresh: keep downstream results and companion columns
            for c in ('MC_CompMass', 'MC_Mass_binary', 'is_binary', 'q'):
                if c in prev['df']:
                    d[c] = prev['df'][c].to_numpy()
        else:                                                     # masses / distance changed: everything derived from them is stale
            for k in ('binaries', 'velocities', 'dynamics', 'isofit', 'imf_res', 'imf_bins', 'imf_chi2', 'fit_min_override'):
                STATE[k] = None
        STATE['analysis'] = dict(src=p['members_filename'], df=d)
        STATE['iso0'] = iso0                                # intrinsic (A_V=0) isochrone: G_lim -> mass conversion in /compute-imf
        STATE['ext'] = dict(plx_zp=float(p.get('plx_zp') or 0.0), ebv_mode=meta['mode'], DM=meta['DM'], A_G=meta['A_G'], A_BP=meta['A_BP'], A_RP=meta['A_RP'], A_V=av_mean, law=meta['ext_law'],
                            A_V_map=EXT.AV_PER_EBV * meta['E_BV_map'], dust_corrected=meta['dust_corrected'],
                            E_BV=meta['E_BV_mean'], E_BV_edited=meta['E_BV_edited'], d_pc=meta['d_pc'], logAge=age, MH=mh, photsys=photsys)

    reddened = handling == 'reddened'
    cx, my = ('bp_rp_obs', 'M_G_obs') if reddened else ('bp_rp_corr', 'M_G_corr')
    if iso_plot is not None:
        i = EXT.iso_for_plot(iso_plot)
        icol, imag = (i['G_BPmag'] - i['G_RPmag']).to_numpy(float), i['Gmag'].to_numpy(float)
        isochrone = dict(color=icol.tolist(), mag=imag.tolist(), rows=[], source='parsec')
        okm = d['bprp_corr_ok'].to_numpy(bool) & d['phot_ok'].to_numpy(bool) & (d['Star_Type'] != 'White Dwarf').to_numpy(bool)
        wf['fit'] = dict(state='done', plane='reddened (observed colour, G-DM)' if reddened else 'de-reddened',
                         **EXT.fit_quality(d.loc[okm, cx], d.loc[okm, my], icol, imag))
    else:
        isochrone = dict(color=[], mag=[], rows=[], source='none')
        wf['fit'] = dict(state='pending')
    meta['dust_warning'] = None if meta['E_BV_edited'] else EXT.dust_warning(members, meta.get('mode'), meta['dust_corrected'])     # additive; None when E(B-V) is typed or |b| >= EXT.DUST_WARN_B_DEG
    if meta['dust_warning']:
        notes.append(meta['dust_warning'])
    meta.update(engine='python', photsys=photsys, photsys_reason=photsys_why, note=' '.join(notes), workflow=wf, plot_space='reddened' if reddened else 'intrinsic', A_V_sent=av_send)
    out = dict(empirical=dict(color=d[cx].tolist(), mag=d[my].tolist(), star_type=d['Star_Type'].tolist(),
                              bprp_corr_ok=d['bprp_corr_ok'].tolist()),
               isochrone=isochrone, meta=meta, classification_counts=d['Star_Type'].value_counts().to_dict(),
               total_classified=len(d))
    return _none(out)


@app.post(API_PREFIX + '/compute-kinematics')
def compute_kinematics(req: KinematicsReq):
    """3-D map + PM vectors: the maths lives in kinematics.py (this route only reads the request and shapes the reply)."""
    p = req.model_dump(exclude_unset=True)
    base = _zp_frame(analysis_rows(p['filename']))
    try:
        res = KIN.compute_kinematics(base, mode=p.get('kin3d_mode') or KIN.KIN3D_MODE,
                                     max_frac=float(p.get('kin3d_max_frac') or KIN.KIN3D_MAX_FRAC),
                                     depth_pc=float(p.get('kin3d_depth') or KIN.KIN3D_DEPTH_PC),
                                     frame=p.get('kin3d_frame') or KIN.KIN3D_FRAME, centre=bool(p.get('kin3d_centre', KIN.KIN3D_CENTRE)))
    except ValueError as e:
        raise HTTPException(400, str(e))
    v = res['vectors_2d']; v.pop('res_pmra'); v.pop('res_pmde')            # raw residuals are for the CSV helper, not the page
    name = re.sub(r'newcorrected.*$', '', re.sub(r'^Extinctioncorr_', '', STATE['name'], flags=re.I), flags=re.I).split('_')[0]
    return _none(dict(cluster_name=name, **res))


_wls = IMF.wls_slope        # kept as a module-level alias (same Poisson-weighted line fit, now defined once in imf.py)


def _fit_limit(p: dict, a_src: str | None):
    """Pick the completeness limit for the mass-function fit. Priority: 1) explicit user override (`fit_min_logM` present in the request);
    2) MEASURED limit (G_lim from the retained-fraction curve -> mass on the A_V=0 isochrone); 3) config default FIT_MIN_LOGM.
    Returns (log10 m_min, info dict). The measured limit is only trusted when the table being analysed is the stage-1 member list."""
    comp, iso0, ext = STATE['completeness'], STATE['iso0'], STATE['ext']
    info = dict(source='default', g_lim=None, m_min=None, note='')
    measured = None
    if comp is not None and iso0 is not None and ext is not None and a_src == MEMBERS_NAME and np.isfinite(comp['g_lim']):
        try:
            measured = IMF.g_limit_to_mass(comp['g_lim'], ext['DM'], 0.0, LAW.redden(iso0, ext['A_V'], ext.get('photsys'), ext.get('law')))   # every mass dimmed by its own A_G
            info.update(g_lim=float(comp['g_lim']), m_min=measured['m_min'], clipped=measured['clipped'], M_G_lim=measured['M_G_lim'])
            if measured['clipped']:
                info['note'] = 'G_lim maps outside the isochrone magnitude range: the mass limit is clipped to the isochrone end (a bound, not a measurement).'
        except ValueError as e:
            info['note'] = str(e)
    if p.get('fit_min_logM') is not None:
        info['source'] = 'override'
        return float(p['fit_min_logM']), info
    if measured is not None:
        info['source'] = 'measured'
        return measured['logm'], info
    if comp is not None and not np.isfinite(comp['g_lim']) and not info['note']:
        info['note'] = ('The completeness curve gave no G_lim (no bin with enough stars passes the retained-fraction threshold): '
                        'the fit uses the config default limit, which is not a measurement.')
    if not info['note']:
        info['note'] = 'No measured completeness available (needs stage-1 members + fetched PARSEC isochrone); using the config default.'
    return IMF.FIT_MIN_LOGM, info


@app.post(API_PREFIX + '/compute-imf')
def compute_imf(req: ImfReq):
    p = req.model_dump(exclude_unset=True)
    d_all = analysis_rows(p['filename'])
    a = STATE['analysis']
    a_src = a['src'] if a is not None and a['src'] == p['filename'] else None
    stale = _stale_isochrone_message() if a_src is not None else None
    if stale:
        raise HTTPException(400, stale)
    d = d_all[~d_all['Star_Type'].isin(EVOLVED_TYPES)] if 'Star_Type' in d_all else d_all
    n_excl = len(d_all) - len(d)
    lo, hi = float(p.get('mass_min') or IMF.M_MIN_FLOOR), float(p.get('mass_max') or IMF.M_MAX_CAP)
    if p.get('include_companions') and 'MC_Mass_binary' in d:       # primaries and companions from the same Monte-Carlo solution
        mb = d['MC_Mass_binary'].to_numpy(float)
        d = d.copy()
        d['MC_Mass'] = np.where(np.isfinite(mb), mb, d['MC_Mass'].to_numpy(float))
    # mass-quality gate: approx_ML masses (L(M) fallback) are dropped unless the request opts in
    prim, n_approx = IMF.mass_sample(d, include_approx_ml=bool(p.get('include_approx_ml', IMF.INCLUDE_APPROX_ML)))
    prim = prim[np.isfinite(prim) & (prim >= lo) & (prim <= hi)]
    comp = None
    if p.get('include_companions') and 'MC_CompMass' in d:
        c = d['MC_CompMass'].to_numpy(float)
        comp = c[np.isfinite(c) & (c >= lo) & (c <= hi)]
    logm_lim, lim = _fit_limit(p, a_src)
    if a_src is not None and p.get('fit_min_logM') != STATE['fit_min_override']:           # the user moved (or released) the limit: M_T must follow the same limit
        STATE['fit_min_override'] = p.get('fit_min_logM')
        _refresh_binary_mass(a_src)
    method = p.get('method') or IMF.METHOD
    try:
        r = IMF.compute_imf(prim, comp, fit_min_logm=logm_lim, n_bins=p.get('bins'), method=method)
    except ValueError as e:
        extra = f' ({n_approx} approx_ML masses were excluded; fetch the PARSEC isochrone first or set include_approx_ml)' if n_approx else ''
        raise HTTPException(400, str(e) + extra)
    STATE['imf_bins'], STATE['imf_chi2'], STATE['imf_res'] = r.bins, r.chi2, r         # imf_res: full IMFResult for figure export (report.py)
    b = r.bins
    cb, ib = b[(b['count'] > 0) & b['complete']], b[(b['count'] > 0) & ~b['complete']]
    pack = lambda t: dict(logM_center=t['logM_center'].tolist(), log_dN=t['log_dN'].tolist(), log_err=t['log_err'].tolist(), count=t['count'].tolist())
    m = r.meta
    slope, se, icpt, r2 = m['fit_gamma'], m['fit_gamma_err'], m['fit_intercept'], m['binned']['r2']
    half = m['bin_width_dex'] / 2          # line spans the whole fitted range (bin edges), like the page
    xf = [float(cb['logM_center'].min()) - half, float(cb['logM_center'].max()) + half]
    age = float(p.get('log_age') or 7.5)
    comp_c = STATE['completeness'] if a_src == MEMBERS_NAME else None      # measured curve belongs to the stage-1 member list only
    if comp_c is not None:
        cv = comp_c['curve'].dropna(subset=['fraction'])
        completeness = dict(mag=cv['Gmag'].tolist(), fraction=cv['fraction'].tolist(), n_raw=cv['n_raw'].tolist(), n_clean=cv['n_clean'].tolist(),
                            assumed=False, source='measured', g_lim=lim['g_lim'], frac=comp_c['threshold'], plateau=comp_c['plateau'], rule=comp_c['rule'],
                            mode=comp_c['mode'], norm=comp_c['norm'], prefiltered=comp_c.get('prefiltered', False))
    else:
        g = np.arange(8, 20.01, 0.8)
        completeness = dict(mag=g, fraction=1 / (1 + np.exp((g - COMPLETENESS_G50) / COMPLETENESS_W)), assumed=True, source='assumed')
    out = dict(imf=dict(
        mf_kind=IMF.mf_label(age),
        meta=dict(n_masses=m['n_masses'], n_bins=m['n_bins'], bin_width_dex=round(m['bin_width_dex'], 4),
                  n_fit_bins=m['n_fit_bins'], n_in_fit=m['n_in_fit'], fit_min_logm=m['fit_min_logm'],
                  n_excluded_evolved=n_excl, n_excluded_approx_ml=n_approx, m_range=[round(m['m_range'][0], 3), round(m['m_range'][1], 2)],
                  method=m['method'], stat=m['stat'], fit_min_source=lim['source'], g_lim=lim['g_lim'], m_min=lim['m_min'], limit_note=lim['note'],
                  limit_warning=IMF.lower_edge_warning(m['mle'], lim['source']),
                  mle=m['mle'], binned=m['binned']),
        bins_table=r.bins.to_dict('records'),
        chi2_table=r.chi2.sort_values('red_chi2').round(3).to_dict('records'),
        complete_bins=pack(cb), incomplete_bins=pack(ib), slope=slope, slope_err=se, r_squared=r2, ms_count=m['n_masses'],
        fit_line=dict(x=xf, y=[slope * xf[0] + icpt, slope * xf[1] + icpt], slope=slope, slope_err=se, n_bins=m['n_fit_bins']),
        theoretical=dict(log_m=r.curves['logM'], salpeter=np.log10(np.maximum(r.curves['Salpeter'], 1e-12)),
                         kroupa=np.log10(np.maximum(r.curves['Kroupa'], 1e-12)), chabrier=np.log10(np.maximum(r.curves['Chabrier'], 1e-12)))),
        completeness=completeness)
    return _none(out)


@app.get(API_PREFIX + '/download-members')
def dl_members():
    return _csv(STATE['members'], 'filtered_classified_members.csv')


@app.get(API_PREFIX + '/download-extinction')
def dl_ext():
    return _csv(STATE['analysis']['df'] if STATE['analysis'] else None, 'extinction_corrected.csv')


@app.get(API_PREFIX + '/download-irsa')
def dl_irsa():
    """The member file with the E(B-V) columns IRSA returned for every star (E(B-V) mode 'irsa_table'). Uploading it again needs no new IRSA request."""
    a = STATE['analysis']
    if a is None or not all(c in a['df'] for c in EXT.IRSA_TABLE_KEYS):
        raise HTTPException(404, "No IRSA table yet: choose the E(B-V) mode 'IRSA, every star' and press Apply Extinction & Fetch PARSEC.")
    src = get_rows(a['src'])
    keep = [c for c in src.columns if c in a['df'] and c not in EXT.IRSA_TABLE_KEYS]
    return _csv(a['df'][keep + list(EXT.IRSA_TABLE_KEYS)], 'members_with_irsa_ebv.csv')


@app.get(API_PREFIX + '/download-isochrone')
def dl_iso():
    return _csv(STATE['iso'], 'iso_single.csv')


@app.get(API_PREFIX + '/download-parsec')
def dl_parsec():
    """The PARSEC file exactly as CMD returned it (the isochrone used in the plot), preceded by '#' provenance lines."""
    pz = STATE['parsec']
    if not pz or not pz.get('raw'):
        raise HTTPException(404, 'No PARSEC file yet: press Apply Extinction & Fetch PARSEC first.')
    return Response(pz['raw'], media_type='text/plain', headers={'Content-Disposition': f"attachment; filename={pz['name']}"})


@app.get(API_PREFIX + '/download-imf-bins')
def dl_imf_bins():
    return _csv(STATE['imf_bins'], 'IMF_bins.csv')


@app.get(API_PREFIX + '/download-imf-chi2')
def dl_imf_chi2():
    return _csv(STATE['imf_chi2'], 'IMF_chi2.csv')


# ============================ Analysis endpoints: binaries, dynamics, velocities, likelihood fit, reliability ============================
def _stage2(name: str):
    """Analysis table + intrinsic isochrone + extinction meta, or a 400 that says which step is missing."""
    d = analysis_rows(name)
    stale = _stale_isochrone_message()
    if stale:
        raise HTTPException(400, stale)
    if STATE['iso0'] is None or STATE['ext'] is None:
        raise HTTPException(400, 'Run "Apply Extinction & Fetch PARSEC" first: this step needs the isochrone, DM and A_V.')
    return d, STATE['iso0'], STATE['ext']


def _clean_json(o):
    """Replace numpy arrays by lists and drop non-finite floats so the dict is JSON-safe."""
    return _none(o)


@app.post(API_PREFIX + '/gmm-diagnostics')
def gmm_diagnostics(req: GmmDiagReq):
    """HDBSCAN cross-check + PMemb resampling on the stored GMM fit of the last /run-gmm."""
    p = req.model_dump(exclude_unset=True)
    res = STATE['gmm_res']
    if res is None:
        raise HTTPException(400, 'Run the GMM first.')
    try:
        rs = GMM.resample_pmemb(res, p.get('n_resample'), p.get('seed'))
        hd = GMM.hdbscan_crosscheck(res, p.get('min_cluster_size'))
    except ValueError as e:
        raise HTTPException(400, str(e))
    mem_idx = res.members.index
    m = rs.loc[mem_idx]
    tab = res.working.loc[rs.index, ['PMemb']].join(rs).join(hd['table'])
    out = dict(n_resample=int(p.get('n_resample') or GMM.N_RESAMPLE), hdbscan=hd['stats'],
               members=dict(n=int(len(m)), mean_pmemb_std=float(m['PMemb_std'].mean()), max_pmemb_std=float(m['PMemb_std'].max()),
                            n_unstable=int((m['PMemb_frac_member'] < 0.9).sum()), n_unstable_def='member in < 90 % of the draws'),
               cluster_rule=p.get('cluster_rule') or GMM.CLUSTER_RULE, table=tab.reset_index(drop=True).to_dict('records'))
    STATE['gmm_diag'] = tab
    return _clean_json(out)


def _iso_ms(iso0: pd.DataFrame) -> pd.DataFrame:
    return iso0[iso0['label'].isin([0, 1])] if 'label' in iso0 else iso0         # PMS + MS only: evolved giants are not matched to MS masses


def _binary_mass(tab: pd.DataFrame, d: pd.DataFrame, f_bin: float, lim_req: dict, a_src: str | None):
    """Total cluster mass from the binary table -> (mass dict | None, note).
    TERMINOLOGY: lim_req = {'fit_min_logM': x} when the user set the completeness limit, {} = measured limit. The unseen mass is extrapolated from the
    slope ABOVE this limit, so M_T must use the same limit as the mass function (UPK 166: 1344 Msun with the wrong one, 406 with the right one)."""
    iso_ms = _iso_ms(STATE['iso0'])
    prim = tab['MC_Mass'].to_numpy(float)
    if 'Star_Type' in d:
        prim = prim[~d['Star_Type'].isin(EVOLVED_TYPES).to_numpy()]
    prim = prim[np.isfinite(prim)]
    try:
        logm, lim = _fit_limit(lim_req, a_src)
        mle = IMF.mle_slope(prim, 10 ** logm, seed=IMF.BOOT_SEED)
        m_to = float(iso_ms.loc[iso_ms['label'] == 1, 'Mass'].max()) if 'label' in iso_ms else float(iso_ms['Mass'].max())
        if not np.isfinite(m_to):                                        # isochrone without label 1 rows
            m_to = float(iso_ms['Mass'].max())
        giants = (d['Star_Type'] == 'Red Giant / Supergiant').to_numpy() & tab['MC_Mass'].isna().to_numpy() if 'Star_Type' in d else np.zeros(len(d), bool)
        m_giant = float(np.nansum(d['MC_Mass'].to_numpy(float)[giants])) if 'MC_Mass' in d else 0.0      # giants have no main-sequence match: isochrone mass
        mass = BIN.cluster_mass(tab, mle, m_to, f_bin=f_bin, m_evolved=m_giant)
        mass.update(alpha=mle['alpha'], gamma=mle['gamma'], m_min=mle['m_min'], m_turnoff=m_to, fit_min_source=lim['source'])
        return mass, ''
    except ValueError as e:
        return None, f'cluster mass not computed: {e}'


def _refresh_binary_mass(a_src: str):
    """Recompute M_T of an existing binary table after the completeness limit changed (star-by-star masses do not depend on it)."""
    b = STATE['binaries']
    if b is None or STATE['iso0'] is None or b.get('src') != a_src:
        return
    lim_req = {} if STATE['fit_min_override'] is None else dict(fit_min_logM=STATE['fit_min_override'])
    b['mass'] = _binary_mass(b['table'], STATE['analysis']['df'], b['f_bin'], lim_req, a_src)[0]


@app.post(API_PREFIX + '/compute-binaries')
def compute_binaries(req: BinariesReq):
    """Monte-Carlo masses with unresolved binaries (binaries.py) + total cluster mass."""
    p = req.model_dump(exclude_unset=True)
    d, iso0, ext = _stage2(p['filename'])
    a = STATE['analysis']
    a_src = a['src'] if a is not None and a['src'] == p['filename'] else None
    iso_ms = _iso_ms(iso0)
    f_bin = float(p.get('f_bin', BIN.F_BIN))
    try:
        iso_red = LAW.redden(iso_ms, ext['A_V'], ext.get('photsys'), ext.get('law'))          # each component star is dimmed by its own k_band before fluxes are added
        tab = BIN.assign_masses(d, iso_red, ext['DM'], 0.0, 0.0, 0.0, n_synth=int(p.get('n_synth', BIN.N_SYNTH)),
                                f_bin=f_bin, n_mc=int(p.get('n_mc', BIN.N_MC)), seed=int(p.get('seed', BIN.BIN_SEED)))
    except ValueError as e:
        raise HTTPException(400, str(e))
    lim_user = p['fit_min_logM'] if p.get('fit_min_logM') is not None else (STATE['fit_min_override'] if a_src is not None else None)
    mass, note = _binary_mass(tab, d, f_bin, {} if lim_user is None else dict(fit_min_logM=lim_user), a_src)
    out_tab = tab.copy()
    for c in ('Source', 'Gmag', 'BPmag', 'RPmag'):
        if c in d:
            out_tab.insert(0, c, d[c].to_numpy())
    STATE['binaries'] = dict(table=out_tab, mass=mass, f_bin=f_bin, src=a_src)
    if a_src is not None:                                                         # additive: makes the (unchecked) companion-mass option usable
        for c in ('MC_CompMass', 'is_binary', 'q'):
            a['df'][c] = tab[c].to_numpy()
        a['df']['MC_Mass_binary'] = tab['MC_Mass'].to_numpy()             # primary mass consistent with MC_CompMass
    n_un = int(tab['MC_Mass'].isna().sum())
    warns = []
    if n_un > 0.2 * len(tab):
        warns.append(f'{n_un}/{len(tab)} stars have no synthetic match within {BIN.MATCH_MAX_DIST} mag (isochrone / extinction / DM do not describe them): '
                     'masses and M_T are unreliable.')
    if mass and mass.get('alpha') is not None and min(abs(mass['alpha'] - IMF.ALPHA_BOUNDS[0]), abs(mass['alpha'] - IMF.ALPHA_BOUNDS[1])) < 1e-3:
        warns.append('The mass-function slope hit its bound, so the unseen-mass and white-dwarf extrapolations in M_T are not meaningful.')
    out = dict(n=int(len(tab)), n_binary=int(tab['is_binary'].sum()), observed_binary_fraction=float(tab['is_binary'].mean()),
               n_unmatched=n_un, mass=mass, note=note, warnings=warns, phot_errors_used=BIN.phot_errors_available(d) if BIN.USE_PHOT_ERRORS else 0,
               caveat='is_binary / binary_prob are probabilities under the assumed F_bin prior, not detections.',
               table=out_tab.reset_index(drop=True).to_dict('records'))
    return _clean_json(out)


def _zp_frame(d: pd.DataFrame) -> pd.DataFrame:
    """Apply the parallax zero-point chosen on the Isochrone tab, so velocities, dynamics and 3-D positions use the same distance."""
    zp = (STATE['ext'] or {}).get('plx_zp') or 0.0
    if not zp or 'Plx' not in d:
        return d
    d = d.copy()
    d['Plx'] = d['Plx'] - zp
    return d


def _vetted_only(d: pd.DataFrame) -> pd.DataFrame:
    """Velocity fits use only stars with a Gaia quality solution: stars marked Quality_flag == 'unvetted' (RUWE missing / Nper == 0, kept by the DR4 preset) are left out."""
    return d[d['Quality_flag'] != 'unvetted'] if 'Quality_flag' in d.columns else d


@app.post(API_PREFIX + '/compute-velocities')
def compute_velocities(req: VelocitiesReq):
    """Tangential velocities, v_out / v_az, ML velocity dispersion (kinematics.compute_velocities)."""
    p = req.model_dump(exclude_unset=True)
    d = _zp_frame(_vetted_only(analysis_rows(p['filename'])))
    mass = p.get('mass') or ((STATE['binaries'] or {}).get('mass') or {}).get('M_T')
    try:
        r = KIN.compute_velocities(d, eta=float(p.get('eta', KIN.ETA_VIRIAL)), plx_mode=p.get('plx_mode') or KIN.VEL_PLX_MODE,
                                   epsi_max=p.get('epsi_max', KIN.EPSI_MAX), perspective=p.get('perspective', True) is not False,
                                   mass_msun=float(mass) if mass else None, n_boot=int(p.get('n_boot', KIN.N_BOOT_KIN)),
                                   pm_floor=None if p.get('pm_floor') is None else float(p['pm_floor']),           # None = the sourced default for the file's epoch
                                   pm_err_inflation=float(p.get('pm_err_inflation', KIN.PM_ERR_INFLATION)),
                                   pm_err_inflation_ruwe=bool(p.get('pm_err_inflation_ruwe', False)),
                                   epoch=STATE.get('epoch'))
    except ValueError as e:
        raise HTTPException(400, str(e))
    STATE['velocities'] = r
    return _clean_json(r)


@app.post(API_PREFIX + '/compute-dynamics')
def compute_dynamics(req: DynamicsReq):
    """Mass segregation (MSR), tidal radius, relaxation time, optional orbit / tail check (dynamics.py)."""
    p = req.model_dump(exclude_unset=True)
    d = _zp_frame(analysis_rows(p['filename']))
    if 'MC_Mass' not in d:
        raise HTTPException(400, 'No MC_Mass column: run "Apply Extinction & Fetch PARSEC" first.')
    bt = STATE['binaries']
    masses = d['MC_Mass'].to_numpy(float)
    if bt is not None and len(bt['table']) == len(d):                             # prefer the binary-aware primary mass; fall back per star when unmatched
        mc = bt['table']['MC_Mass'].to_numpy(float).copy()
        if 'Star_Type' in d:
            mc[d['Star_Type'].isin(EVOLVED_TYPES).to_numpy()] = np.nan     # binary matching is main-sequence only
        masses = np.where(np.isfinite(mc), mc, masses)
    ra, dec = d['RA_ICRS'].to_numpy(float), d['DE_ICRS'].to_numpy(float)
    if ra.max() - ra.min() > 180:
        ra = np.where(ra < 180, ra + 360, ra)
    d_pc = float(1000.0 / np.nanmedian(d['Plx'].where(d['Plx'] > 0)))
    tx, ty = KIN.tangent_offsets(ra, dec)
    xy = np.column_stack([tx, ty]) * d_pc
    msr = DYN.mass_segregation_ratio(xy, masses, p.get('n_massive') or DYN.N_MASSIVE, int(p.get('n_random', DYN.N_RANDOM)))
    m_t = p.get('mass') or ((bt or {}).get('mass') or {}).get('M_T') or float(np.nansum(masses))
    out = dict(msr=msr.to_dict('records'), mass_msun=float(m_t), mass_source='user' if p.get('mass') else ('binaries.M_T' if (bt or {}).get('mass') else 'sum of observed MC_Mass (lower limit)'),
               r_t_pc=DYN.tidal_radius(float(m_t)), d_pc=d_pc, notes=[])
    r_hn = KIN.half_number_radius_pc(ra, dec, d_pc)
    out['r_half_number_pc'] = r_hn
    vel = STATE['velocities']
    if vel is None and p.get('sigma_1d') is None:
        try:
            vel = KIN.compute_velocities(_vetted_only(d), n_boot=100)
        except ValueError as e:
            out['notes'].append(f'velocity dispersion unavailable: {e}')
    sig = p.get('sigma_1d') or (vel or {}).get('sigma_1d_kms')
    if sig:
        n_un = ((bt or {}).get('mass') or {}).get('N_unseen')
        if n_un is not None:
            n_guess = len(d) + round(n_un)
        else:
            mean_m = np.nanmean(masses) if np.isfinite(masses).any() else np.nan
            n_guess = max(len(d), round(float(m_t) / max(mean_m, 1e-3))) if np.isfinite(mean_m) else len(d)
        n_tot = int(p.get('n_total') or n_guess)
        out['relaxation'] = DYN.relaxation_time(n_tot, r_hn * 4.0 / 3.0, float(sig))
        age = (STATE['ext'] or {}).get('logAge')
        if age is not None:
            out['relaxation']['age_myr'] = float(10 ** age / 1e6)
            out['relaxation']['age_over_trelax'] = float(10 ** age / 1e6 / out['relaxation']['t_relax_myr'])
    if p.get('orbit', True) is not False:
        rv = (vel or {}).get('rv_cluster_kms')
        if rv is not None and np.isfinite(rv):
            try:
                k3 = KIN.kin3d(ra, dec, d['Plx'].to_numpy(float), d['e_Plx'].to_numpy(float))
                tail = DYN.orbit_tail_check(float(np.median(ra)), float(np.median(dec)), float(np.nanmedian(d['Plx'])),
                                            float(np.median(d['pmRA'])), float(np.median(d['pmDE'])), float(rv), k3['P'])
                tail['orbit_path_pc'] = tail['orbit_path_pc'][::10]
                tail['t_myr'] = tail['t_myr'][::10]
                out['orbit'] = tail
            except (RuntimeError, ValueError, KeyError) as e:
                out['notes'].append(f'orbit / tail check skipped: {e}')
        else:
            out['notes'].append('orbit / tail check skipped: no cluster radial velocity (needs >= 3 Gaia RVs)')
    STATE['dynamics'] = out
    return _clean_json(out)


@app.post(API_PREFIX + '/fit-isochrone-likelihood')
def fit_isochrone_likelihood(req: IsoFitReq):
    """Likelihood isochrone fit (A_V, DM, binary-sequence fraction, outlier fraction) with a selectable dust source."""
    p = req.model_dump(exclude_unset=True)
    d, iso0, ext = _stage2(p['filename'])
    src = p.get('dust_source') or EXT.DUST_SOURCE
    lik = dict(photsys=ext.get('photsys'), law=ext.get('law'))
    try:
        if src == 'bayestar':
            ebv, _ = EXT.get_dust_ebv('bayestar', d, d_pc=ext['d_pc'])
            av_prior = float(EXT.AV_PER_EBV * ebv[0])
        elif src == 'free':
            av_prior = None
        elif src == 'sfd':
            typed = str(ext.get('ebv_mode', '')).startswith('fixed')
            if typed:                                                              # a value the user typed: Gaussian prior
                av_prior = float(ext['A_V'])
            elif ext.get('dust_corrected'):                                        # SFD scaled to the cluster: wide prior, total column as ceiling
                av_prior = float(ext['A_V'])
                lik.update(av_prior_sigma=max(EXT.AV_PRIOR_SIGMA, EXT.AV_PRIOR_FRAC_SFD * av_prior), av_max=float(ext['A_V_map']))
            else:                                                                  # total SFD column (also when the user tuned E(B-V) by eye): only an upper limit, never a best value
                av_prior = None
                lik.update(av_max=float(ext['A_V_map']))
        else:
            raise HTTPException(400, "dust_source must be 'sfd', 'bayestar' or 'free'")
        iso_ms = iso0[iso0['label'] <= EXT.ISO_MAX_LABEL] if 'label' in iso0 else iso0
        use = d['phot_ok'].to_numpy(bool) if 'phot_ok' in d else np.ones(len(d), bool)      # biased / contaminated BP-RP colours and white dwarfs cannot follow the isochrone
        if 'Star_Type' in d:
            use = use & (d['Star_Type'] != 'White Dwarf').to_numpy()
        if EXT.ISO_FIT_MG_MAX is not None and 'M_G_corr' in d and (use & (d['M_G_corr'] <= EXT.ISO_FIT_MG_MAX).to_numpy()).sum() >= MIN_STARS_ISOFIT:
            use = use & (d['M_G_corr'] <= EXT.ISO_FIT_MG_MAX).to_numpy()
        sig_dm = p.get('dm_prior_sigma') or float(np.hypot(EXT.DM_PRIOR_SIGMA, 5 / np.log(10) * EXT.DM_PRIOR_PLX_SYS_MAS * ext['d_pc'] / 1000.0))
        r = EXT.fit_isochrone_likelihood(d[use], iso_ms, ext['DM'], av_prior, src, fit_binaries=p.get('fit_binaries', True) is not False,
                                         dm_prior_sigma=float(sig_dm), **lik)
        r['n_excluded'] = int((~use).sum())                                        # poor BP/RP photometry, white dwarfs, red dwarfs (EXT.ISO_FIT_MG_MAX)
    except RuntimeError as e:
        raise HTTPException(400, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    pb, po = r.pop('p_binary_seq'), r.pop('p_outlier')
    r['dust_warning'] = EXT.dust_warning(d, src, bool(ext.get('dust_corrected'))) if src == 'sfd' and not ext.get('E_BV_edited') and not str(ext.get('ebv_mode', '')).startswith('fixed') else None
    r.update(n_binary_seq=int((pb > 0.5).sum()), n_outlier=int((po > 0.5).sum()), legacy_note='fit_quality (nearest-point distance) is unchanged in /compute-cmd')
    STATE['isofit'] = r
    return _clean_json(r)


@app.get(API_PREFIX + '/hunt-reffert')
def hunt_reffert(name: str):
    """Optional literature prefill (Hunt & Reffert 2023) for distance / PM / parallax. Never applied automatically."""
    try:
        return _clean_json(GMM.hunt_reffert_prefill(name))
    except RuntimeError as e:
        raise HTTPException(502, str(e))


@app.get(API_PREFIX + '/download-binaries')
def dl_binaries():
    b = STATE['binaries']
    return _csv(b['table'] if b else None, 'binaries_masses.csv')


# static files of the front end (JS / CSS / team photos) so that http://localhost:8000/ shows the complete page
for _d in ('assets', 'images'):
    _p = os.path.join(ROOT, _d)
    if os.path.isdir(_p):
        app.mount('/' + _d, StaticFiles(directory=_p), name=_d)


@app.get('/')
def index(request: Request):
    if os.path.exists(FRONTEND_HTML):
        resp = FileResponse(FRONTEND_HTML)
        if not request.cookies.get(SESSION_COOKIE):                # a new visitor gets a private session
            resp.set_cookie(SESSION_COOKIE, uuid.uuid4().hex, max_age=SESSION_TTL_S, httponly=True, samesite='lax')
        return resp
    raise HTTPException(404, 'Put the front end next to the starnest package as index.html to serve it here.')
