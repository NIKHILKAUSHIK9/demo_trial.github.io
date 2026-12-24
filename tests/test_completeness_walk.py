"""Completeness limit: sparse noisy bright bins must not end the contiguous walk before the plateau exists (Haffner 14 DR4 returned G_lim = NaN, so the IMF fit
silently used the 0.2 Msun default and gave Gamma = +2.8).
TERMINOLOGY: f(<G) = N_clean/N_raw cumulative retained fraction; plateau = median f over the brightest bins with >= PLATEAU_MIN_RAW raw stars;
G_lim = faintest bin reached before f first falls below 0.9 x plateau.
WORKFLOW: build raw/clean magnitude lists with a bad 7-star bright bin, a ~90 % plateau, and a faint-end drop; require a finite G_lim at the drop."""
# ===================== GLOBAL CONFIGURATION =====================
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BRIGHT_RAW, BRIGHT_CLEAN = 7, 5          # first bins: 7 raw stars, only 5 survive (f = 0.71 < threshold) but n_raw < PLATEAU_MIN_RAW
DROP_G = 17.0                            # beyond this the survivors vanish
# =================================================================
sys.path.insert(0, ROOT)
import numpy as np
import pandas as pd
from starnest import gmm as G


def _windows(seed=0):
    rng = np.random.default_rng(seed)
    bright = np.linspace(13.0, 13.9, BRIGHT_RAW)
    mid = rng.uniform(14.0, 18.5, 400)
    raw = np.concatenate([bright, mid])
    keep = np.concatenate([np.r_[np.ones(BRIGHT_CLEAN), np.zeros(BRIGHT_RAW - BRIGHT_CLEAN)].astype(bool),
                           (mid < DROP_G) & (rng.random(400) < 0.92)])
    return pd.DataFrame({G.COL['gmag']: raw}), pd.DataFrame({G.COL['gmag']: raw[keep]})


def test_noisy_bright_bins_do_not_void_g_lim():
    raw, clean = _windows()
    r = G.completeness_curve(raw, clean, bins=(12.0, 20.0, 0.5))
    assert np.isfinite(r['g_lim']) and DROP_G - 1.0 <= r['g_lim'] <= DROP_G + 1.0


def test_absolute_norm_unchanged():
    raw, clean = _windows()
    r = G.completeness_curve(raw, clean, bins=(12.0, 20.0, 0.5), norm='absolute')
    assert np.isnan(r['g_lim']) or r['g_lim'] < DROP_G + 1.0
