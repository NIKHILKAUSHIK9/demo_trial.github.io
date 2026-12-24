"""phase6_sigma_diag.py -- DIAGNOSTIC (not a gate): is the DR3 sigma_1D excess carried by the stars only DR3 calls members?
TERMS  sigma_1D = pipeline maximum-likelihood intrinsic 1-D velocity dispersion with per-star error covariance (kinematics.compute_velocities);
       shared / only_X = member Source ids in both releases / in one release only; 'all' must reproduce the pipeline value (check row).
WORKFLOW 1) read both members.csv (vetted rows only, as the pipeline does); 2) label shared / only-X; 3) run compute_velocities on
         all, shared, only-X for each release with the pipeline's epoch-dependent PM floor; 4) write phase6_sigma_diag.csv.
USAGE  python phase6_kit\\phase6_sigma_diag.py [run_dir=phase6/out] [Cluster ...]   (default Haffner14)
"""
import os
import sys
import pandas as pd
from starnest import kinematics as KIN

# ---------------- GLOBAL CONFIGURATION ----------------
RUN_DIR = 'phase6/out'
CLUSTERS = ['Haffner14']
TAG3, TAG4, SEP = 'DR3', 'DR4', '__'
EPOCH = {TAG3: 2016.0, TAG4: 2017.5}
N_BOOT = 300
MIN_STARS = 10
OUT_CSV = 'phase6_sigma_diag.csv'
# -------------------------------------------------------


def _sig(d, epoch):
    if len(d) < MIN_STARS:
        return dict(n=len(d), note=f'< {MIN_STARS} stars')
    try:
        r = KIN.compute_velocities(d, n_boot=N_BOOT, epoch=epoch)
    except ValueError as e:
        return dict(n=len(d), note=str(e)[:80])
    return dict(n=len(d), sigma_1D=r['sigma_1d_kms'], sigma_1D_err=r['sigma_1d_err'], mixture_used=r['mixture_used'])


def diag_one(cl, run_dir=RUN_DIR):
    m = {t: pd.read_csv(os.path.join(run_dir, f'{cl}{SEP}{t}', 'members.csv')) for t in (TAG3, TAG4)}
    idc = 'Source' if 'Source' in m[TAG3] else 'source_id'
    ids = {t: set(d[idc]) for t, d in m.items()}
    rows = []
    for t, other in ((TAG3, TAG4), (TAG4, TAG3)):
        d = m[t]
        if 'Quality_flag' in d:
            d = d[d['Quality_flag'] != 'unvetted']
        sh = d[idc].isin(ids[other])
        for grp, sub in (('all', d), ('shared', d[sh]), (f'only_{t}', d[~sh])):
            rows.append(dict(cluster=cl, release=t, group=grp, **_sig(sub, EPOCH[t])))
    return pd.DataFrame(rows)


def main(argv):
    run_dir = argv[0] if argv else RUN_DIR
    out = pd.concat([diag_one(cl, run_dir) for cl in (argv[1:] or CLUSTERS)])
    out.to_csv(OUT_CSV, index=False)
    print(out.round(3).to_string(index=False))


if __name__ == '__main__':
    main(sys.argv[1:])
