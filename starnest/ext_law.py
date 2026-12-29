"""
ext_law.py -- colour-dependent Gaia extinction (A_G, A_BP, A_RP per unit A_V), shared by every step that adds or removes reddening.

TERMINOLOGY
  k_band = A_band / A_V : how much a Gaia band is dimmed per magnitude of visual extinction. The Gaia bands are very wide, so k depends on the star's
           spectrum: blue stars emit where dust absorbs most (k_G ~ 1.0), red dwarfs where it absorbs least (k_G ~ 0.6). It also falls slowly with A_V.
  C0     : intrinsic (dust-free) colour (BP-RP)_0. It stands in for temperature.
  law    : 'cmd' = k(C0, A_V) fitted to the reddened PARSEC tables of the CMD 3.9 web service (Cardelli + O'Donnell, R_V = 3.1);
           'fixed' = the three constants of the original analysis script, equal for every star (right only near C0 ~ 1.4).
WHY: the isochrone comes from CMD already reddened star by star. Removing the dust from the stars with one constant puts stars and isochrone on different
  scales: at A_V = 1 a B star is off by +0.20 mag in G and an M dwarf by -0.15 mag.
WORKFLOW
  1) ratios(C0, A_V) -> k_G, k_BP, k_RP;  2) stars: C0 = C_obs - (k_BP - k_RP) A_V is solved by iteration because k needs C0;
  3) isochrone points: C0 is known, so redden() adds k A_V directly.
FIT: polynomial in (C0, A_V) on 105 points per system (logAge 8.0 at A_V 0.3, 1, 2, 3.5, 5 and logAge 6.8 at A_V 1, 3.5; [M/H] = 0), CMD tables of
  29 Dec 2026. Largest residual in k on those points: 0.005 (G), 0.012 (BP), 0.005 (RP). Giants follow the same curve as dwarfs to 0.01.
CHECK against whole CMD tables (rms, G / BP-RP, mag): logAge 8, A_V = 1: 0.003 / 0.009 (constants: 0.130 / 0.049); logAge 9.4, [M/H] 0.1, A_V = 0.3, not used in
  the fit: 0.001 / 0.002 (constants: 0.020 / 0.010); A_V = 3.5: 0.013 / 0.022 (constants: 0.35 / 0.13).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ===================== GLOBAL CONFIGURATION =====================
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
# =================================================================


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
