"""Phase 6 input inventory: what is in each Gaia CSV (release, rows, cone centre/radius, key columns)?
TERMINOLOGY: cone = sky disc of the query; radius is estimated as the largest angular distance from the file's median position (a lower bound of the true cone);
release is guessed from columns ('ra'/'parallax'/'ref_epoch'=2017.5 -> DR4, 'RA_ICRS'/'Plx' or 'ref_epoch'=2016 -> DR3).
WORKFLOW: 1) read every CSV in DATA_DIR matching PATTERN; 2) detect RA/Dec/parallax columns; 3) print one row per file; 4) write inventory.csv (index=False).
Send inventory.csv back. Read-only: no input file is modified."""
# ===================== GLOBAL CONFIGURATION =====================
DATA_DIR = 'data'                       # folder holding the CSVs (relative to where you run this)
PATTERN = '*.csv'
EXPECTED = {                            # cluster key -> (RA, Dec) of the intended cone centre (deg), from the Colab notebook table
    'Haffner14': (116.18013, -28.38604), 'Melotte111': (186.017, 26.423), 'NGC2910': (142.625, -52.91667),
    'Ruprecht147': (289.175, -16.300), 'UBC52': (64.741, 52.373), 'UPK545': (130.970, -58.760)}
OUT_CSV = 'inventory.csv'
# =================================================================
import glob
import os

import numpy as np
import pandas as pd

RA = ('ra', 'RA_ICRS', '_RAJ2000')
DE = ('dec', 'DE_ICRS', '_DEJ2000')
PLX = ('parallax', 'Plx')


def pick(cols, names):
    return next((c for c in names if c in cols), None)


def main():
    rows = []
    for p in sorted(glob.glob(os.path.join(DATA_DIR, PATTERN))):
        d = pd.read_csv(p, low_memory=False)
        ra, de, px = pick(d.columns, RA), pick(d.columns, DE), pick(d.columns, PLX)
        r = {'file': os.path.basename(p), 'rows': len(d), 'n_cols': d.shape[1]}
        if ra and de:
            x, y = pd.to_numeric(d[ra], errors='coerce'), pd.to_numeric(d[de], errors='coerce')
            ok = x.notna() & y.notna()
            cx, cy = float(x[ok].median()), float(y[ok].median())
            rad = np.hypot((x[ok] - cx) * np.cos(np.radians(cy)), y[ok] - cy).max() * 60
            key = next((k for k in EXPECTED if k.lower() in os.path.basename(p).lower().replace('_', '')), None)
            off = np.hypot((cx - EXPECTED[key][0]) * np.cos(np.radians(cy)), cy - EXPECTED[key][1]) * 60 if key else np.nan
            r.update(centre_ra=cx, centre_dec=cy, radius_arcmin=float(rad), cluster_guess=key, centre_offset_arcmin=float(off))
        r.update(release='DR4' if 'ref_epoch' in d and pd.to_numeric(d['ref_epoch'], errors='coerce').median() > 2017 else ('DR3' if px else '?'),
                 has_flux_over_error=all(c in d for c in ('phot_g_mean_flux_over_error', 'phot_bp_mean_flux_over_error', 'phot_rp_mean_flux_over_error')),
                 has_tentative_bias='tentative_parallax_bias' in d, has_bp_rp_cols=all(c in d for c in ('phot_bp_mean_mag', 'phot_rp_mean_mag')) or 'BPmag' in d)
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print(out.to_string(index=False))


if __name__ == '__main__':
    main()
