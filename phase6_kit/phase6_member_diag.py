"""phase6_member_diag.py -- DIAGNOSTIC (not a gate): where does a DR3 run lose or distort members relative to DR4?
TERMS  shared = Source id in both runs; only_DR3 / only_DR4 = members of one release only; robust sigma = 1.4826*MAD;
       pm_disp = robust sigma of the proper motion of the shared stars in km/s at the DR4 median distance (a descriptive proxy,
       NOT the pipeline sigma_1D, which also deconvolves per-star errors).
WORKFLOW 1) read both members.csv; 2) split shared / only-X; 3) count per mass bin and per Gmag bin; 4) compare medians of
         Gmag, e_pm, RUWE, PMemb per subset; 5) robust PM dispersion on shared stars in each release; 6) write CSVs.
USAGE  python phase6_kit\\phase6_member_diag.py [run_dir=phase6/out] [Cluster ...]    (default: Haffner14)
"""
import os
import sys
import numpy as np
import pandas as pd

# ---------------- GLOBAL CONFIGURATION ----------------
RUN_DIR = 'phase6/out'
CLUSTERS = ['Haffner14']
TAG3, TAG4, SEP = 'DR3', 'DR4', '__'
MASS_BINS = [0.0, 1.0, 1.5, 1.74, 2.0, 2.5, 3.0, 5.0, 100.0]
G_BINS = [0, 13, 14, 15, 16, 17, 18, 21]
STAT_COLS = ['Gmag', 'e_pmRA', 'e_pmDE', 'RUWE', 'PMemb', 'MC_Mass', 'Plx', 'e_Plx']
K_KMS = 4.74047
OUT_BINS, OUT_STATS = 'phase6_member_diag_bins.csv', 'phase6_member_diag_stats.csv'
# -------------------------------------------------------


def _rsig(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) > 2 else np.nan


def diag_one(cl, run_dir=RUN_DIR):
    m3 = pd.read_csv(os.path.join(run_dir, f'{cl}{SEP}{TAG3}', 'members.csv'))
    m4 = pd.read_csv(os.path.join(run_dir, f'{cl}{SEP}{TAG4}', 'members.csv'))
    idc = 'Source' if 'Source' in m3 else 'source_id'
    s3, s4 = set(m3[idc]), set(m4[idc])
    tag = lambda d, other: np.where(d[idc].isin(other), 'shared', 'only')
    m3 = m3.assign(grp=tag(m3, s4)); m4 = m4.assign(grp=tag(m4, s3))
    m3['grp'] = m3['grp'].replace('only', 'only_DR3'); m4['grp'] = m4['grp'].replace('only', 'only_DR4')
    rows_b, rows_s = [], []
    for rel, d in ((TAG3, m3), (TAG4, m4)):
        for col, bins, lab in (('MC_Mass', MASS_BINS, 'mass'), ('Gmag', G_BINS, 'G')):
            if col not in d:
                continue
            cut = pd.cut(d[col], bins)
            for (b, g), n in d.groupby([cut, 'grp'], observed=True).size().items():
                rows_b.append(dict(cluster=cl, release=rel, quantity=lab, bin=str(b), group=g, n=int(n)))
        for g, sub in d.groupby('grp'):
            r = dict(cluster=cl, release=rel, group=g, n=len(sub))
            for c in STAT_COLS:
                if c in sub:
                    r[f'med_{c}'] = float(np.nanmedian(sub[c]))
            rows_s.append(r)
    sh3 = m3[m3.grp == 'shared'].set_index(idc).sort_index(); sh4 = m4[m4.grp == 'shared'].set_index(idc).sort_index()
    d_pc = 1000.0 / np.nanmedian(sh4['Plx']) if 'Plx' in sh4 else np.nan
    for rel, d in ((TAG3, sh3), (TAG4, sh4)):
        if {'pmRA', 'pmDE'} <= set(d):
            rows_s.append(dict(cluster=cl, release=rel, group='shared_pm_disp', n=len(d),
                               pm_disp_kms=float(np.hypot(_rsig(d['pmRA']), _rsig(d['pmDE'])) / np.sqrt(2) * K_KMS * d_pc / 1000.0)))
    return pd.DataFrame(rows_b), pd.DataFrame(rows_s)


def main(argv):
    run_dir = argv[0] if argv else RUN_DIR
    cls = argv[1:] or CLUSTERS
    B, S = [], []
    for cl in cls:
        b, s = diag_one(cl, run_dir)
        B.append(b); S.append(s)
    B, S = pd.concat(B), pd.concat(S)
    B.to_csv(OUT_BINS, index=False); S.to_csv(OUT_STATS, index=False)
    pd.set_option('display.width', 200)
    print(B.pivot_table(index=['cluster', 'quantity', 'bin'], columns=['release', 'group'], values='n', fill_value=0, observed=True).to_string())
    print(S.round(3).to_string(index=False))


if __name__ == '__main__':
    main(sys.argv[1:])
