"""phase6_zpt_check.py -- SECONDARY check, declared 2026-12-22 BEFORE it was ever run; the Phase 6 distance GATE is unchanged
(DR3 global zero-point -0.017 mas vs DR4 per-star bias).
QUESTION  How much of the DR3-vs-DR4 distance difference is the crude single DR3 zero-point, rather than the data?
TERMS     zpt = per-star Lindegren+2021 DR3 parallax zero-point stored in the DR3 export (corrected parallax = parallax - zpt);
          global = parallax + 0.017 mas (the gate's convention); pull = (d_DR3 - d_DR4) / sqrt(err3^2 + err4^2) with sampling-only bootstrap errors.
WORKFLOW  1) for each cluster read <run>/<C>__DR3/members.csv and <run>/<C>__DR4/members.csv; 2) join the DR3 members to the clipped DR3 file
          (data_common/<C>_DR3.csv) on source id to get zpt; 3) median parallax: raw, global-corrected, zpt-corrected (members with a finite zpt);
          4) bootstrap the median; 5) distances and pulls against DR4 (members.csv already carries the per-star bias correction); 6) write the CSV.
USAGE     python phase6_kit\\phase6_zpt_check.py [run_dir=phase6/out] [common_dir=phase6/data_common] [Cluster ...]
"""
import os
import sys
import numpy as np
import pandas as pd

# ---------------- GLOBAL CONFIGURATION ----------------
RUN_DIR = 'phase6/out'
COMMON_DIR = 'phase6/data_common'
CLUSTERS = ['UBC52', 'UPK545', 'Haffner14', 'Melotte111', 'NGC2910']       # Ruprecht147 excluded until its membership is understood
TAG3, TAG4, SEP = 'DR3', 'DR4', '__'
DR3_ZP_MAS = -0.017
N_BOOT = 2000
SEED = 1
OUT_CSV = 'phase6_zpt_check.csv'
# -------------------------------------------------------


def _boot_med(x, rng):
    x = np.asarray(x, float)
    return float(np.median(x)), float(np.std([np.median(rng.choice(x, len(x))) for _ in range(N_BOOT)], ddof=1))


def _d(plx, e_plx):
    return 1000.0 / plx, 1000.0 * e_plx / plx ** 2


def check_one(cl, run_dir=RUN_DIR, common_dir=COMMON_DIR):
    rng = np.random.default_rng(SEED)
    m3 = pd.read_csv(os.path.join(run_dir, f'{cl}{SEP}{TAG3}', 'members.csv'))
    m4 = pd.read_csv(os.path.join(run_dir, f'{cl}{SEP}{TAG4}', 'members.csv'))
    idc = 'Source' if 'Source' in m3 else 'source_id'
    raw = pd.read_csv(os.path.join(common_dir, f'{cl}_{TAG3}.csv'), usecols=['source_id', 'zpt'], low_memory=False)
    j = m3[[idc, 'Plx']].merge(raw, left_on=idc, right_on='source_id', how='left')
    ok = np.isfinite(j['zpt'].to_numpy(float))
    p_raw, e_raw = _boot_med(j['Plx'], rng)
    p_glob = p_raw - DR3_ZP_MAS
    p_zpt, e_zpt = _boot_med((j['Plx'] - j['zpt'])[ok], rng)
    p4, e4 = _boot_med(m4['Plx'], rng)
    row = dict(cluster=cl, n_dr3=len(j), n_with_zpt=int(ok.sum()), median_zpt_mas=float(np.median(j['zpt'][ok])), plx_raw=p_raw, plx_global=p_glob,
               plx_zpt=p_zpt, plx_dr4=p4, e_plx_dr3=e_raw, e_plx_zpt=e_zpt, e_plx_dr4=e4)
    for tag, p, e in (('global', p_glob, e_raw), ('zpt', p_zpt, e_zpt)):
        d3, ed3 = _d(p, e)
        d4, ed4 = _d(p4, e4)
        row[f'd_dr3_{tag}'] = d3
        row[f'pull_{tag}'] = (d3 - d4) / float(np.hypot(ed3, ed4))
    row['d_dr4'] = _d(p4, e4)[0]
    return row


def main(argv):
    run_dir = argv[0] if argv else RUN_DIR
    common = argv[1] if len(argv) > 1 else COMMON_DIR
    cls = argv[2:] or CLUSTERS
    out = pd.DataFrame([check_one(c, run_dir, common) for c in cls])
    out.to_csv(OUT_CSV, index=False)
    print(out.round(4).to_string(index=False))


if __name__ == '__main__':
    main(sys.argv[1:])
