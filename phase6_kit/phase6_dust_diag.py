"""phase6_dust_diag.py - EXPLORATORY diagnostic (not part of the Phase 6 gate; no limit is evaluated here).
QUESTION: the gate runs use the 2-D SFD dust column (an UPPER bound for a cluster inside the Galactic plane) as an A_V prior of width 0.10 mag. For NGC2910 (b=-1.2 deg)
that gives E(B-V)=1.83, A_V=5.0. What A_V does the CMD itself want when the distance is held at the parallax value (DM prior 0.05 mag, as in the gate)?
TERMINOLOGY: A_V = V-band extinction; 'free' dust_source = flat prior on A_V (fitted); DM = distance modulus; SFD = Schlegel-Finkbeiner-Davis 2-D dust map.
WORKFLOW:  --stage config : copy phase6/config.phase6.yaml for the chosen clusters, steps gmm,cmd,isofit only, isofit dust_source='free' -> phase6/config.dust_diag.yaml
                            then run:  python -m starnest run phase6\\config.dust_diag.yaml
           --stage summary: table  SFD A_V (gate run)  vs  fitted A_V (free)  and  d_iso(free) vs d_plx -> phase6_dust_diag.csv
SECOND EXPERIMENT (does the SFD overestimate change the MASSES / IMF, not only d_iso?):
           --stage config-fixed : same clusters, cmd with ebv_mode='fixed' at E(B-V) = mean of the DR3/DR4 free-A_V fits (phase6_dust_diag.csv), steps gmm,cmd,imf -> phase6/config.dust_fixed.yaml
           --stage summary-fixed: Gamma, E(B-V), median M_G_corr: gate run (SFD) vs fixed-E(B-V) run -> phase6_dust_fixed.csv
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

# ============================ GLOBAL CONFIGURATION ============================
ROOT = os.getcwd()
GATE_CONFIG = os.path.join('phase6', 'config.phase6.yaml')
GATE_OUT = os.path.join('phase6', 'out')                      # the gate run (SFD prior) - read only
DIAG_CONFIG = os.path.join('phase6', 'config.dust_diag.yaml')
DIAG_OUT = os.path.join('phase6', 'out_dust_diag')            # separate folder: the gate outputs are never overwritten
CLUSTERS = ['NGC2910', 'Haffner14', 'UBC52']                  # low Galactic latitude (|b| 1-2 deg): the SFD column is least trustworthy there
DIAG_STEPS = ['gmm', 'cmd', 'isofit']
FIXED_CONFIG = os.path.join('phase6', 'config.dust_fixed.yaml')
FIXED_OUT = os.path.join('phase6', 'out_dust_fixed')
FIXED_STEPS = ['gmm', 'cmd', 'imf']
FIXED_CLUSTERS = ['NGC2910', 'UBC52']                         # Haffner14 excluded: its free-A_V fits disagree between releases (2.04 vs 1.14 mag), so no single E(B-V) exists
OUT_FIXED_CSV = 'phase6_dust_fixed.csv'
DUST_SOURCE = 'free'                                          # A_V fitted with a flat prior; DM prior stays at the parallax distance (default width 0.05 mag)
AV_PER_EBV = 2.742                                            # same constant as starnest.extinction_isochrone.AV_PER_EBV
OUT_CSV = 'phase6_dust_diag.csv'
# ==============================================================================


def make_diag_config(cfg: dict, names, out_dir: str, steps=DIAG_STEPS, dust_source: str = DUST_SOURCE) -> dict:
    """Pure function: gate config -> diagnostic config (subset of clusters, fewer steps, free A_V, separate output_dir)."""
    cfg = copy.deepcopy(cfg)                                  # never mutate the caller's (gate) config
    runs = [r for r in cfg['clusters'] if r['name'].partition('__')[0] in set(names)]
    if not runs:
        raise SystemExit(f'none of {list(names)} found in the gate config')
    d = dict(cfg)
    d['clusters'] = runs
    d['steps'] = list(steps)
    d['output_dir'] = out_dir
    defaults = dict(cfg.get('defaults', {}))
    defaults['isofit'] = dict(dust_source=dust_source)
    d['defaults'] = defaults
    return d


def make_fixed_config(cfg: dict, names, out_dir: str, ebv_by_cluster: dict, steps=FIXED_STEPS) -> dict:
    """Pure function: gate config -> config whose cmd step uses a FIXED E(B-V) per cluster (same value for DR3 and DR4)."""
    d = make_diag_config(cfg, names, out_dir, steps=steps)
    for r in d['clusters']:
        cl = r['name'].partition('__')[0]
        r['cmd'] = dict(r.get('cmd', {}), ebv_mode='fixed', ebv=float(ebv_by_cluster[cl]))
    d['defaults'] = dict(d['defaults'])
    d['defaults'].pop('isofit', None)
    return d


def _median_col(path: str, col: str) -> float:
    """Median of one column of a CSV; NaN if the file or the column is missing."""
    if not os.path.exists(path):
        return np.nan
    d = pd.read_csv(path)
    return float(pd.to_numeric(d[col], errors='coerce').median()) if col in d else np.nan


def summarize_fixed(gate_out: str, fixed_out: str) -> pd.DataFrame:
    g, f = (pd.read_csv(os.path.join(o, 'summary.csv')).set_index('cluster') for o in (gate_out, fixed_out))
    rows = []
    for name in f.index:
        if name not in g.index:
            continue
        cl, _, rel = name.partition('__')
        row = dict(cluster=cl, release=rel)
        for tag, tab, folder in (('sfd', g, gate_out), ('fixed', f, fixed_out)):
            mp = os.path.join(folder, name, 'extinction_corrected.csv')     # members.csv has no M_G_corr: it is written by the cmd step into this file
            row[f'EBV_{tag}'] = pd.to_numeric(tab.loc[name].get('E(B-V)'), errors='coerce')
            row[f'Gamma_{tag}'] = pd.to_numeric(tab.loc[name].get('Gamma'), errors='coerce')
            row[f'Gamma_err_{tag}'] = pd.to_numeric(tab.loc[name].get('sigma_Gamma'), errors='coerce')
            row[f'median_M_G_corr_{tag}'] = _median_col(mp, 'M_G_corr')
        row['dGamma'] = row['Gamma_fixed'] - row['Gamma_sfd']
        row['dMG_median'] = row['median_M_G_corr_fixed'] - row['median_M_G_corr_sfd']
        rows.append(row)
    return pd.DataFrame(rows)


def _scalars(folder: str) -> dict:
    try:
        return json.load(open(os.path.join(folder, 'result.json'))).get('scalars', {})
    except Exception:
        return {}


def summarize(gate_out: str, diag_out: str) -> pd.DataFrame:
    g = pd.read_csv(os.path.join(gate_out, 'summary.csv')).set_index('cluster')
    rows = []
    for name in g.index:
        cl, _, rel = name.partition('__')
        fd = os.path.join(diag_out, name)
        if not os.path.isdir(fd):
            continue
        sg, sd = _scalars(os.path.join(gate_out, name)), _scalars(fd)
        ig, idg = sg.get('isofit', {}), sd.get('isofit', {})
        ebv = pd.to_numeric(g.loc[name].get('E(B-V)'), errors='coerce')
        mem = os.path.join(gate_out, name, 'members.csv')
        d_plx = float(1000.0 / (np.median(pd.read_csv(mem)['Plx']) - (-0.017 if rel == 'DR3' else 0.0))) if os.path.exists(mem) else np.nan      # median-parallax distance, informational
        rows.append(dict(cluster=cl, release=rel, EBV_sfd=ebv, AV_sfd=ebv * AV_PER_EBV if np.isfinite(ebv) else np.nan,
                         AV_free=idg.get('A_V'), AV_free_err=idg.get('A_V_err'), EBV_free=idg.get('E_BV'),
                         d_iso_sfd=ig.get('d_pc'), d_iso_free=idg.get('d_pc'), d_plx_median=d_plx, converged_free=idg.get('converged')))
    df = pd.DataFrame(rows)
    if len(df):
        df['AV_free_over_sfd'] = df['AV_free'] / df['AV_sfd']
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--stage', choices=['config', 'summary', 'config-fixed', 'summary-fixed'], required=True)
    ap.add_argument('--clusters', nargs='*', default=None)
    a = ap.parse_args(argv)
    names = a.clusters or (FIXED_CLUSTERS if a.stage.endswith('fixed') else CLUSTERS)
    if a.stage == 'config':
        cfg = yaml.safe_load(open(os.path.join(ROOT, GATE_CONFIG)))
        out = make_diag_config(cfg, names, os.path.abspath(os.path.join(ROOT, DIAG_OUT)))
        yaml.safe_dump(out, open(os.path.join(ROOT, DIAG_CONFIG), 'w'), sort_keys=False)
        print(f'wrote {DIAG_CONFIG} ({len(out["clusters"])} runs). Run:  python -m starnest run {DIAG_CONFIG}\nthen:  python phase6_kit\\phase6_dust_diag.py --stage summary')
        return 0
    if a.stage == 'config-fixed':
        cfg = yaml.safe_load(open(os.path.join(ROOT, GATE_CONFIG)))
        dd = pd.read_csv(os.path.join(ROOT, OUT_CSV))
        ebv = dd[dd.cluster.isin(names)].groupby('cluster')['EBV_free'].mean().round(3).to_dict()
        out = make_fixed_config(cfg, names, os.path.abspath(os.path.join(ROOT, FIXED_OUT)), ebv)
        yaml.safe_dump(out, open(os.path.join(ROOT, FIXED_CONFIG), 'w'), sort_keys=False)
        print(f'E(B-V) used (mean of the DR3/DR4 free fits): {ebv}\nwrote {FIXED_CONFIG}. Run:  python -m starnest run {FIXED_CONFIG}\nthen:  python phase6_kit\\phase6_dust_diag.py --stage summary-fixed')
        return 0
    if a.stage == 'summary-fixed':
        df = summarize_fixed(os.path.join(ROOT, GATE_OUT), os.path.join(ROOT, FIXED_OUT))
        pd.set_option('display.width', 220, 'display.max_columns', 30)
        print(df.round(3).to_string(index=False))
        for cl, g in df.groupby('cluster'):
            if len(g) == 2:
                r3, r4 = g[g.release == 'DR3'].iloc[0], g[g.release == 'DR4'].iloc[0]
                for tag in ('sfd', 'fixed'):
                    e = float(np.hypot(r3[f'Gamma_err_{tag}'], r4[f'Gamma_err_{tag}']))
                    print(f'  {cl:8s} Gamma DR3-DR4 pull ({tag}, own mass limits, informational): {(r3[f"Gamma_{tag}"] - r4[f"Gamma_{tag}"]) / e:+.2f}')
        df.to_csv(os.path.join(ROOT, OUT_FIXED_CSV), index=False)
        print(f'wrote {OUT_FIXED_CSV}')
        return 0
    df = summarize(os.path.join(ROOT, GATE_OUT), os.path.join(ROOT, DIAG_OUT))
    pd.set_option('display.width', 220, 'display.max_columns', 30)
    print(df.round(3).to_string(index=False))
    df.to_csv(os.path.join(ROOT, OUT_CSV), index=False)
    print(f'wrote {OUT_CSV}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
