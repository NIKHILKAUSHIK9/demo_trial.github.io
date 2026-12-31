"""
stars.py -- star types, masses and the small rules shared by the web app, the batch runner and the single scripts (no web code here).

TERMINOLOGY
  Star_Type    : main sequence / pre-main sequence / giant / white dwarf from the place in the colour-magnitude diagram (simple straight-line rules).
  MC_Mass      : mass of a star (Msun) read off the isochrone at its M_G; 'approx_ML' = crude mass-luminosity value when the isochrone does not reach it.
  Mass_quality : 'ok' = usable for a mass function, 'approx' = not.
  label        : evolutionary phase in the PARSEC table (0 = pre-main sequence, 1 = main sequence, 2 and above = evolved).
WORKFLOW
  extinction step -> derive_columns (type, mass, quality) -> measured_mass_limit (faintest complete G -> lowest mass) -> mass function, total mass, isochrone fit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import binaries as BIN
from . import ext_law as LAW
from . import extinction_isochrone as EXT
from . import imf as IMF

# ===================== GLOBAL CONFIGURATION =====================
EVOLVED_TYPES = {'White Dwarf', 'Red Giant / Supergiant'}      # masses from L(M)/MS-interp invalid for these
MASS_QUALITY_OK = ('isochrone', 'user')                          # MC_Mass_src values whose masses are trusted (approx_ML = crude L(M) fallback)
EVOLVED_MIN_LABEL = 2                                          # PARSEC label >= 2 = past the main sequence
PMS_MAX_LOGAGE = 8.7                                           # 0.2 Msun stars reach the main sequence by ~0.5 Gyr: no 'Pre-Main Sequence' label for older clusters
MIN_STARS_ISOFIT = 15                                          # keep the red dwarfs in the isochrone fit when fewer brighter stars than this remain
# =================================================================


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


def provisional_types(df: pd.DataFrame, dm: float) -> pd.DataFrame:
    """Star types before the extinction is known: from observed colours, so provisional. Adds M_G_obs, bp_rp_obs, Star_Type; no masses and no corrected columns."""
    d = df.copy()
    d['M_G_obs'], d['bp_rp_obs'] = d['Gmag'] - dm, d['BP-RP']
    d['Star_Type'] = [classify_star(a, b) for a, b in zip(d['M_G_obs'], d['bp_rp_obs'])]
    d['Star_Type_src'], d['Star_Type_plane'] = 'auto', 'observed (provisional)'
    d['type of stars'] = d['Star_Type']
    return d


def main_sequence_part(iso0: pd.DataFrame) -> pd.DataFrame:
    """Pre-main sequence and main sequence rows of an isochrone."""
    return iso0[iso0['label'].isin([0, 1])] if 'label' in iso0 else iso0


def measured_mass_limit(g_lim: float, dm: float, a_v: float, iso0: pd.DataFrame, photsys: str | None = None, law: str | None = None) -> dict:
    """Faintest magnitude at which the sample is complete -> lowest complete mass. Every mass is dimmed by its own A_G before the comparison."""
    return IMF.g_limit_to_mass(g_lim, dm, 0.0, LAW.redden(iso0, a_v, photsys, law))


def total_mass(tab: pd.DataFrame, d: pd.DataFrame, iso0: pd.DataFrame, logm_min: float, f_bin: float) -> dict:
    """Total cluster mass from the star-by-star Monte-Carlo table `tab` (binaries.assign_masses) of the stars `d`.
    WORKFLOW: 1) slope of the primaries above 10^logm_min; 2) turn-off mass = heaviest main-sequence star of the isochrone; 3) observed + unseen + white dwarfs + giants."""
    iso_ms = main_sequence_part(iso0)
    prim = tab['MC_Mass'].to_numpy(float)
    if 'Star_Type' in d:
        prim = prim[~d['Star_Type'].isin(EVOLVED_TYPES).to_numpy()]
    mle = IMF.mle_slope(prim[np.isfinite(prim)], 10 ** logm_min, seed=IMF.BOOT_SEED)
    m_to = float(iso_ms.loc[iso_ms['label'] == 1, 'Mass'].max()) if 'label' in iso_ms else float(iso_ms['Mass'].max())
    if not np.isfinite(m_to):                                        # isochrone without label 1 rows
        m_to = float(iso_ms['Mass'].max())
    giants = (d['Star_Type'] == 'Red Giant / Supergiant').to_numpy() & tab['MC_Mass'].isna().to_numpy() if 'Star_Type' in d else np.zeros(len(d), bool)
    m_giant = float(np.nansum(d['MC_Mass'].to_numpy(float)[giants])) if 'MC_Mass' in d else 0.0      # giants have no main-sequence match: isochrone mass
    mass = BIN.cluster_mass(tab, mle, m_to, f_bin=f_bin, m_evolved=m_giant)
    mass.update(alpha=mle['alpha'], gamma=mle['gamma'], m_min=mle['m_min'], m_turnoff=m_to)
    return mass


def isofit_stars(d: pd.DataFrame) -> np.ndarray:
    """Stars used by the likelihood isochrone fit: good BP/RP photometry, no white dwarfs, no red dwarfs fainter than ISO_FIT_MG_MAX (if enough stars remain)."""
    use = d['phot_ok'].to_numpy(bool) if 'phot_ok' in d else np.ones(len(d), bool)      # biased / contaminated BP-RP colours and white dwarfs cannot follow the isochrone
    if 'Star_Type' in d:
        use = use & (d['Star_Type'] != 'White Dwarf').to_numpy()
    if EXT.ISO_FIT_MG_MAX is not None and 'M_G_corr' in d and (use & (d['M_G_corr'] <= EXT.ISO_FIT_MG_MAX).to_numpy()).sum() >= MIN_STARS_ISOFIT:
        use = use & (d['M_G_corr'] <= EXT.ISO_FIT_MG_MAX).to_numpy()
    return use


def dust_prior(ebv_mode: str, a_v: float, a_v_map: float | None = None, dust_corrected: bool = False) -> tuple:
    """What the fit may assume about A_V. Returns (centre of the Gaussian prior or None, options for fit_isochrone_likelihood).
    Typed value: prior around it. Map value scaled to the cluster distance: wide prior, total column as ceiling. Total map column: only an upper limit, never a best value."""
    if ebv_mode.startswith('fixed'):
        return float(a_v), {}
    if dust_corrected:
        return float(a_v), dict(av_prior_sigma=max(EXT.AV_PRIOR_SIGMA, EXT.AV_PRIOR_FRAC_SFD * float(a_v)), av_max=float(a_v_map))
    return None, dict(av_max=float(a_v_map))


def dm_prior_width(d_pc: float) -> float:
    """Width (mag) of the distance-modulus prior: DM_PRIOR_SIGMA and the parallax systematic in quadrature."""
    return float(np.hypot(EXT.DM_PRIOR_SIGMA, 5 / np.log(10) * EXT.DM_PRIOR_PLX_SYS_MAS * d_pc / 1000.0))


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
