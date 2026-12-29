# ============================ GLOBAL CONFIGURATION ============================
# Run from the StarNest root:  python phase4_kit/phase4_pm_sensitivity.py
CLUSTERS = [                       # (name, members.csv of a GMM run, epoch of the file: 2017.5 = DR4, 2016.0 = DR3)
    ('Haffner14', 'dr4_gmm_only/Haffner14__A/members.csv', 2017.5),
    ('UBC52',     'dr4_gmm_only/UBC52__A/members.csv',     2017.5),
]
INFLATIONS = (1.0, 1.05, 1.3)      # sourced band: DR4 formal uncertainties underestimated by 1.05-1.3 (arXiv 2612.03167, Sect. 7.4)
N_BOOT = 500
ROBUST_SIGMA = 1.0                 # FIXED BEFORE THE RUN: sigma_1D counts as robust if no variant moves it by more than this many base bootstrap errors
OUT_CSV = 'phase4_pm_sensitivity.csv'
# ==============================================================================
# OPTIONAL COMMAND LINE (overrides CLUSTERS, and writes phase6_pm_sensitivity.csv so the Phase 4 csv is never overwritten):
#   python phase4_kit/phase4_pm_sensitivity.py Haffner14_DR3:phase6/out/Haffner14__DR3/members.csv:2016.0 Haffner14_DR4:phase6/out/Haffner14__DR4/members.csv:2017.5
# TERMINOLOGY: floor = correlated systematic PM error (reported on the MEAN velocity, sys_mean_kms; DR4 default 0.0041 mas/yr); inflation = factor on every star's
#   e_pm; RUWE inflation = additionally x max(1, RUWE) per star (convention, not a DR4 prescription); sigma_1D = ML intrinsic 1-D dispersion.
# WORKFLOW: for each cluster refit the velocities for: base (epoch floor, no inflation) / each constant inflation / RUWE inflation / RUWE x 1.3;
#   report sigma_1D, its bootstrap error, the shift vs base in base-sigma units, v_out, the floor's effect on the mean, and PASS/FAIL against ROBUST_SIGMA.
import os
import sys

import numpy as np
import pandas as pd

if len(sys.argv) > 1:                                              # name:path:epoch triples; use RELATIVE paths (a Windows drive letter would add a ':')
    CLUSTERS = [(n, pth, float(ep)) for n, pth, ep in (a.split(':') for a in sys.argv[1:])]
    OUT_CSV = 'phase6_pm_sensitivity.csv'

sys.path.insert(0, os.getcwd())
from starnest import kinematics as K

rows = []
for name, path, epoch in CLUSTERS:
    m = pd.read_csv(path)
    if 'Quality_flag' in m.columns:
        m = m[m['Quality_flag'] != 'unvetted']             # same selection as the velocity step of the app
    variants = [('base', dict())] + [(f'infl_{f:g}', dict(pm_err_inflation=f)) for f in INFLATIONS if f != 1.0] \
        + [('ruwe', dict(pm_err_inflation_ruwe=True)), ('ruwe_x1.3', dict(pm_err_inflation_ruwe=True, pm_err_inflation=1.3)), ('floor_off', dict(pm_floor=0.0))]
    base = None
    for vname, kw in variants:
        r = K.compute_velocities(m, plx_mode=K.VEL_PLX_MODE, n_boot=N_BOOT, epoch=epoch, **kw)
        if base is None:
            base = r
        shift = (r['sigma_1d_kms'] - base['sigma_1d_kms']) / base['sigma_1d_err'] if base['sigma_1d_err'] else np.nan
        rows.append(dict(cluster=name, variant=vname, n=r['n'], sigma_1d=r['sigma_1d_kms'], sigma_err=r['sigma_1d_err'], shift_in_base_sigma=shift,
                         v_out=r['v_out_kms'], pm_floor=r['pm_floor_mas_yr'], sys_mean_kms=r['sys_mean_kms'],
                         sigma_floor_indep=r['sigma_1d_floor_indep_kms'], robust=bool(abs(shift) <= ROBUST_SIGMA) if np.isfinite(shift) else None))
df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)
print(df.round(4).to_string(index=False))
