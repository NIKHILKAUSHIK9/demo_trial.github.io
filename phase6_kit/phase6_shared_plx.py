"""phase6_shared_plx.py - EXPLORATORY diagnostic (no limit evaluated; the Phase 6 gate is unchanged).
QUESTION: Haffner14's DR3(per-star zpt) vs DR4(bias) distance pull is -3.29 although the global-ZP pull is +2.70. Is that a calibration difference for the SAME stars, as a
function of brightness, or a membership / sampling effect?
TERMS: shared stars = members of both the DR3 and the DR4 run (same source_id). zpt = Lindegren+2021 per-star DR3 zero-point (corrected = parallax - zpt);
bias = DR4 tentative_parallax_bias (corrected = parallax - bias). delta_X = (DR3 parallax corrected by X) - (DR4 parallax corrected by its bias), per shared star, in mas.
WORKFLOW: 1) read both member lists, keep shared ids; 2) join raw parallax, zpt, bias from data_common/<C>_DR3.csv and _DR4.csv; 3) per star delta_none / delta_global / delta_zpt;
4) median + bootstrap error overall and in N_BINS equal-count G bins (G from the DR4 member list); 5) write phase6_shared_plx.csv (one row per cluster x bin).
USAGE: python phase6_kit\\phase6_shared_plx.py [run_dir] [common_dir] [Cluster ...]
"""
import os
import sys

import numpy as np
import pandas as pd

# ============================ GLOBAL CONFIGURATION ============================
RUN_DIR = 'phase6/out'
COMMON_DIR = 'phase6/data_common'
CLUSTERS = ['Haffner14', 'NGC2910', 'UBC52']                  # Haffner14 = the question; NGC2910 / UBC52 = clusters where the per-star zpt agrees (control)
TAG3, TAG4, SEP = 'DR3', 'DR4', '__'
DR3_ZP_MAS = -0.017
N_BINS = 3
N_BOOT = 2000
SEED = 1
OUT_CSV = 'phase6_shared_plx.csv'
# ==============================================================================


def _med(x, rng):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (float(np.median(x)) if len(x) else np.nan), np.nan
    return float(np.median(x)), float(np.std([np.median(rng.choice(x, len(x))) for _ in range(N_BOOT)], ddof=1))


def shared_table(m3: pd.DataFrame, m4: pd.DataFrame, raw3: pd.DataFrame, raw4: pd.DataFrame) -> pd.DataFrame:
    """Pure function. m3/m4: member lists (id column 'Source' or 'source_id', 'Gmag'); raw3: source_id, parallax, zpt; raw4: source_id, parallax, tentative_parallax_bias."""
    i3 = 'Source' if 'Source' in m3 else 'source_id'
    i4 = 'Source' if 'Source' in m4 else 'source_id'
    ids = pd.DataFrame({'source_id': sorted(set(m3[i3].dropna().astype('int64')) & set(m4[i4].dropna().astype('int64')))})
    g = m4[[i4, 'Gmag']].rename(columns={i4: 'source_id'}).astype({'source_id': 'int64'})
    d = ids.merge(g, on='source_id').merge(raw3[['source_id', 'parallax', 'zpt']].rename(columns={'parallax': 'plx3'}), on='source_id') \
        .merge(raw4[['source_id', 'parallax', 'tentative_parallax_bias']].rename(columns={'parallax': 'plx4'}), on='source_id')
    plx4c = d['plx4'] - d['tentative_parallax_bias']
    d['delta_none'] = d['plx3'] - d['plx4']                           # raw archive values
    d['delta_global'] = (d['plx3'] - DR3_ZP_MAS) - plx4c              # the gate's convention
    d['delta_zpt'] = (d['plx3'] - d['zpt']) - plx4c                   # secondary check's convention
    d['zpt_minus_bias'] = d['zpt'] - d['tentative_parallax_bias']     # = delta_none - delta_zpt ... the calibration difference itself
    return d


def summarize(d: pd.DataFrame, cluster: str, n_bins: int = N_BINS) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    d = d.copy()
    d['bin'] = pd.qcut(d['Gmag'], n_bins, labels=False, duplicates='drop') if len(d) >= n_bins * 2 else 0
    for label, g in [('all', d)] + [(f'G bin {int(b)}', x) for b, x in d.groupby('bin')]:
        row = dict(cluster=cluster, subset=label, n=len(g), G_lo=float(g['Gmag'].min()), G_hi=float(g['Gmag'].max()))
        for k in ('delta_none', 'delta_global', 'delta_zpt', 'zpt_minus_bias'):
            row[k], row[k + '_err'] = _med(g[k], rng)
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv) -> int:
    run_dir = argv[0] if argv else RUN_DIR
    common = argv[1] if len(argv) > 1 else COMMON_DIR
    cls = argv[2:] or CLUSTERS
    out = []
    for cl in cls:
        m3 = pd.read_csv(os.path.join(run_dir, f'{cl}{SEP}{TAG3}', 'members.csv'))
        m4 = pd.read_csv(os.path.join(run_dir, f'{cl}{SEP}{TAG4}', 'members.csv'))
        raw3 = pd.read_csv(os.path.join(common, f'{cl}_{TAG3}.csv'), usecols=['source_id', 'parallax', 'zpt'], low_memory=False)
        raw4 = pd.read_csv(os.path.join(common, f'{cl}_{TAG4}.csv'), usecols=['source_id', 'parallax', 'tentative_parallax_bias'], low_memory=False)
        out.append(summarize(shared_table(m3, m4, raw3, raw4), cl))
    df = pd.concat(out, ignore_index=True)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(df.round(4).to_string(index=False))
    df.to_csv(OUT_CSV, index=False)
    print(f'wrote {OUT_CSV}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
