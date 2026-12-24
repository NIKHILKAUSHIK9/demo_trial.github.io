"""phase6_age_scan.py - EXPLORATORY diagnostic (not part of the Phase 6 gate; no limit is evaluated).
QUESTION: Haffner14's free-A_V isochrone fit gave A_V = 2.04 (DR3) vs 1.14 (DR4) with tiny errors. Is that an age / [M/H] degeneracy (age and A_V trade off along the
CMD) or something release-specific? TERMINOLOGY: BIC = -2 lnL + k ln n (lower = better, same members so comparable across ages); A_V free = flat prior (dust_source 'free');
DM prior stays on the parallax distance (width 0.05 mag), so only age, [M/H] and A_V can move.
WORKFLOW: --stage config  : gate-config runs of CLUSTER x AGES x MH_LIST, steps gmm,cmd,isofit, A_V free -> phase6/config.age_scan.yaml
                            then run:  python -m starnest run phase6\\config.age_scan.yaml
          --stage summary : table cluster, logAge, [M/H], release, A_V, d_iso, BIC, converged -> phase6_age_scan.csv, plus the best-BIC row per release
"""
import argparse
import copy
import json
import os
import sys

import pandas as pd
import yaml

# ============================ GLOBAL CONFIGURATION ============================
ROOT = os.getcwd()
GATE_CONFIG = os.path.join('phase6', 'config.phase6.yaml')
SCAN_CONFIG = os.path.join('phase6', 'config.age_scan.yaml')
SCAN_OUT = os.path.join('phase6', 'out_age_scan')              # separate folder: gate outputs are never touched
CLUSTER = 'Haffner14'
AGES = [8.4, 8.5, 8.6, 8.7, 8.8]                               # logAge grid; 8.6 is the gate value
MH_LIST = [0.0, 0.22]                                          # 0.22 is the gate value (unconfirmed literature value), 0.0 = solar
STEPS = ['gmm', 'cmd', 'isofit']
DUST_SOURCE = 'free'
OUT_CSV = 'phase6_age_scan.csv'
# ==============================================================================


def paths(tag: str = ''):
    """(config path, output folder, csv name) for an optional tag; tag '' = the default scan."""
    return SCAN_CONFIG.replace('.yaml', f'{tag}.yaml'), SCAN_OUT + tag, OUT_CSV.replace('.csv', f'{tag}.csv')


def tag(age: float, mh: float) -> str:
    return f'{CLUSTER}_a{age:g}_m{mh:g}'


def make_scan_config(cfg: dict, cluster: str, ages, mhs, out_dir: str, steps=STEPS, dust_source=DUST_SOURCE) -> dict:
    """Pure function: gate config -> one run per (age, [M/H], release) for one cluster; names '<cluster>_a<age>_m<mh>__<release>'."""
    cfg = copy.deepcopy(cfg)
    base = [r for r in cfg['clusters'] if r['name'].partition('__')[0] == cluster]
    if not base:
        raise SystemExit(f'{cluster} not found in the gate config')
    runs = []
    for age in ages:
        for mh in mhs:
            for r in base:
                rel = r['name'].partition('__')[2]
                n = copy.deepcopy(r)
                n['name'] = f'{cluster}_a{age:g}_m{mh:g}__{rel}'
                n['cmd'] = dict(n.get('cmd', {}), age=float(age), metallicity=float(mh))
                runs.append(n)
    d = dict(cfg, clusters=runs, steps=list(steps), output_dir=out_dir)
    defaults = dict(cfg.get('defaults', {}))
    defaults['isofit'] = dict(dust_source=dust_source)
    d['defaults'] = defaults
    return d


def summarize_scan(out_dir: str) -> pd.DataFrame:
    rows = []
    for name in pd.read_csv(os.path.join(out_dir, 'summary.csv'))['cluster']:
        cl, _, rel = name.partition('__')
        try:
            sc = json.load(open(os.path.join(out_dir, name, 'result.json'))).get('scalars', {})
        except Exception:
            continue
        iso = sc.get('isofit', {})
        if not iso:
            continue
        body = cl.split('_a', 1)[1]
        age, mh = (float(x) for x in body.split('_m'))
        rows.append(dict(logAge=age, mh=mh, release=rel, A_V=iso.get('A_V'), A_V_err=iso.get('A_V_err'), d_iso=iso.get('d_pc'), f_bin=iso.get('f_bin'),
                         loglike=iso.get('loglike'), BIC=iso.get('bic'), converged=iso.get('converged')))
    return pd.DataFrame(rows).sort_values(['release', 'mh', 'logAge']).reset_index(drop=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--stage', choices=['config', 'summary'], required=True)
    ap.add_argument('--ages', nargs='*', type=float, default=None, help='override AGES (logAge grid)')
    ap.add_argument('--mh', nargs='*', type=float, default=None, help='override MH_LIST')
    ap.add_argument('--tag', default='', help='suffix for config / output folder / csv, so an extra scan never overwrites an earlier one (use the same tag in both stages)')
    a = ap.parse_args(argv)
    scan_config, scan_out, out_csv = paths(a.tag)
    if a.stage == 'config':
        cfg = yaml.safe_load(open(os.path.join(ROOT, GATE_CONFIG)))
        out = make_scan_config(cfg, CLUSTER, a.ages or AGES, a.mh or MH_LIST, os.path.abspath(os.path.join(ROOT, scan_out)))
        yaml.safe_dump(out, open(os.path.join(ROOT, scan_config), 'w'), sort_keys=False)
        extra = f' --tag {a.tag}' if a.tag else ''
        print(f'wrote {scan_config} ({len(out["clusters"])} runs). Run:  python -m starnest run {scan_config}\nthen:  python phase6_kit\\phase6_age_scan.py --stage summary{extra}')
        return 0
    df = summarize_scan(os.path.join(ROOT, scan_out))
    pd.set_option('display.width', 220, 'display.max_columns', 30)
    print(df.round(3).to_string(index=False))
    for (rel, mh), g in df.groupby(['release', 'mh']):
        b = g.loc[g['BIC'].idxmin()]
        print(f'  best BIC  {rel} [M/H]={mh:g}: logAge={b.logAge:g}  A_V={b.A_V:.2f}  d_iso={b.d_iso:.0f} pc')
    df.to_csv(os.path.join(ROOT, out_csv), index=False)
    print(f'wrote {out_csv}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
