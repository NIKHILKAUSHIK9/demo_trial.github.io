"""Read a Gaia file, find out its data release, correct the DR4 parallaxes and check that the field is complete.

TERMINOLOGY
  VizieR / Archive names : Plx, pmRA, Gmag ... / parallax, pmra, phot_g_mean_mag ...; the output always has the VizieR names.
  parallax bias          : DR4 gives a correction for every star (tentative_parallax_bias); Plx = Plx_raw - bias. DR3 is not corrected.
  completeness check     : row limit reached or an empty side of the field = the download was cut.
WORKFLOW
  1) read the first table of the CSV; 2) names -> release (DR3 or DR4); 3) parallax correction; 4) magnitude errors from the flux errors (DR4);
  5) checks; 6) <name>_gaia.csv.
EXAMPLE
  python gaia_file.py UPK_185_DR4_raw.csv
NOTE: membership.py reads the raw file itself and does all of this; give it the raw file, not <name>_gaia.csv.

ONE FILE, NOTHING ELSE OF STARNEST NEEDED: copy it, install the packages, run it.
  pip install numpy pandas
  python gaia_file.py --help            all options;  in Python or a notebook:  from gaia_file import run
Settings: RUN SETTINGS (your data) and METHOD SETTINGS (thresholds) below. Made from the package StarNest by tools/build_standalone.py (source: starnest/steps/gaia_file.py).
"""
from __future__ import annotations

import argparse
import io
import os
import re
import sys

import numpy as np
import pandas as pd

# ===================== GLOBAL CONFIGURATION: RUN SETTINGS (change these) =====================
INPUT_FILE = ''                     # Gaia CSV (VizieR or Gaia Archive); '' = give it on the command line
RELEASE = 'auto'                    # auto | DR3 | DR4
PARALLAX_CORRECTION = 'auto'        # auto (DR4: star by star) | bias_column | none
PHOTOMETRY_SHIFT = 'none'           # none | dr3_equivalent (DR4 magnitudes moved to the DR3 scale, G < 18)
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
REQUIRED_COLUMNS = [COL[k] for k in ('plx', 'e_plx', 'pmra', 'pmde', 'e_pmra', 'e_pmde',
                                     'gmag', 'color', 'ruwe', 'gofal', 'nper')]
# --- paper_figures ---
JOURNALS = {'mnras': dict(label='MNRAS', single=84.0, double=178.0), 'apj': dict(label='ApJ / AAS', single=85.0, double=180.0)}   # figure widths (mm)
PAPER_JOURNAL, PAPER_WIDTH = 'mnras', 'single'
PAPER_FORMATS = ('pdf', 'eps', 'tiff', 'png')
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


def validate_columns(df: pd.DataFrame, required=REQUIRED_COLUMNS) -> list:
    """Return list of missing required columns ([] = OK). Call before anything else on uploads."""
    return [c for c in required if c not in df.columns]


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


def run(path: str, release: str = RELEASE, plx_correction: str = PARALLAX_CORRECTION, phot_offset: str = PHOTOMETRY_SHIFT) -> tuple:
    """Returns (table with VizieR names, info)."""
    return load_gaia_csv(path, release, plx_correction, phot_offset)


def main(argv=None):
    ap = options(__doc__, 'Gaia CSV', INPUT_FILE, has_figures=False)
    ap.add_argument('--release', default=RELEASE, choices=('auto', 'DR3', 'DR4'), help='data release')
    ap.add_argument('--plx-correction', default=PARALLAX_CORRECTION, choices=PLX_CORRECTIONS, help='DR4 parallax bias')
    ap.add_argument('--phot-offset', default=PHOTOMETRY_SHIFT, choices=PHOT_OFFSET_MODES, help='DR4 magnitudes on the DR3 scale')
    a = ap.parse_args(argv)
    if not a.input:
        ap.error('no input file')
    df, info = run(a.input, a.release, a.plx_correction, a.phot_offset)
    name = a.name or cluster_name(a.input)
    miss = validate_columns(df)
    show(f'Gaia file: {name}', [
        ('stars', len(df)), ('release', info['release']), ('column names', info['schema']), ('epoch', info['epoch'], 'yr'), ('parallax correction', info['parallax_correction']),
        ('median parallax bias', info.get('parallax_bias_median'), 'mas'), ('field complete', not info['completeness']['suspect'], '', info['completeness'].get('reason') or ''),
        ('missing columns', ', '.join(miss) or 'none')])
    say(*info['warnings'])
    write(df, a.out, f'{name}_gaia.csv')


if __name__ == '__main__':
    finish(main)
