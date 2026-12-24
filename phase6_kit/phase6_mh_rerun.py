"""phase6_mh_rerun.py - EXPLORATORY re-run (NOT a re-score of the Phase 6 gate; no limit is evaluated or changed here).
QUESTION: the gate run assumed [M/H] = 0.0 for five of six clusters. Do the isochrone-dependent rows (d_iso, A_V, f_bin, Gamma, G_lim, masses) change when the
[M/H] values of the Notion CLUSTER INFO TABLE are used instead?
TERMINOLOGY: [M/H] = metallicity in dex, selects the PARSEC isochrone; Z_sun = 0.0152 converts Z -> [M/H] = log10(Z / Z_sun). d_iso = isochrone-fit distance;
A_V = fitted V-band extinction; Gamma = IMF slope (log dN/dlogM); G_lim = faintest member used for the IMF. Membership (gmm), parallax distance and velocities do NOT depend
on [M/H]: they are not re-run, and the summary checks that the member counts are unchanged.
WORKFLOW  --stage config : copy phase6/config.phase6.yaml, set cmd.metallicity per cluster from MH_NOTION, steps gmm,cmd,imf,binaries,isofit (no velocities / dynamics),
                           output_dir phase6/out_mh -> phase6/config.mh_rerun.yaml.   Then run:  python -m starnest run phase6\\config.mh_rerun.yaml   (needs network: isochrone server)
          --stage summary: gate run (read only) vs [M/H] run, row by row (cluster, release) -> phase6_mh_rerun.csv, plus the DR3-vs-DR4 pairs -> phase6_mh_rerun_pairs.csv
USAGE     python phase6_kit/phase6_mh_rerun.py --stage config | summary [--clusters A B ...]
READING   Every number printed is EXPLORATORY. The pre-registered gate stays as it was run; these rows can only explain it, never replace it.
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
GATE_OUT = os.path.join('phase6', 'out')                      # gate run, read only
MH_CONFIG = os.path.join('phase6', 'config.mh_rerun.yaml')
MH_OUT = os.path.join('phase6', 'out_mh')                     # separate folder: the gate outputs are never overwritten
MH_STEPS = ['gmm', 'cmd', 'imf', 'binaries', 'isofit']        # the steps whose result depends on [M/H] (gmm only to rebuild members for them)
OUT_CSV, OUT_PAIRS_CSV = 'phase6_mh_rerun.csv', 'phase6_mh_rerun_pairs.csv'
SEP = '__'
AV_BOUNDS, AV_PEG_TOL = (0.0, 5.0), 0.01                       # same as starnest.extinction_isochrone (a test checks equality)
Z_SUN = 0.0152                                                # reproduces the Notion table's own Z <-> [M/H] pairs (0.0241 -> +0.200, 0.02 -> +0.119)
# [M/H] per cluster from the Notion CLUSTER INFO TABLE (page last edited 2026-07-05). Provenance is kept per value:
MH_NOTION = {
    'Haffner14': 0.22,            # [M/H] cell
    'NGC2910': 0.20,              # [M/H] cell (Z 0.0241)
    'Ruprecht147': 0.16,          # [M/H] cell
    'UPK545': 0.121,              # [M/H] cell
    'Melotte111': 0.1192,         # NOT an [M/H] cell: blank in Notion; this is the Fe/H cell (Z 0.02)
    'UBC52': round(float(np.log10(0.0157 / Z_SUN)), 3),   # NOT an [M/H] cell: blank in Notion; derived from its Z = 0.0157
}
MH_PROVENANCE = {'Melotte111': 'Fe/H cell used as [M/H]', 'UBC52': 'derived from Z=0.0157, Z_sun=0.0152'}
ISO_ERR_FLOOR_FRAC = 0.03                                     # same floor as phase6_compare.ISO_ERR_FLOOR_FRAC
N_BOOT, SEED = 500, 42
DR3_PLX_ZP_MAS = -0.017                                       # same as phase6_compare.DR3_PLX_ZP_MAS
# ==============================================================================


def make_mh_config(cfg: dict, mh_by_cluster: dict, out_dir: str, steps=MH_STEPS) -> dict:
    """Pure function: gate config -> [M/H] config (cmd.metallicity replaced per cluster, fewer steps, separate output_dir). The input is never mutated."""
    cfg = copy.deepcopy(cfg)
    runs = [r for r in cfg['clusters'] if r['name'].partition(SEP)[0] in mh_by_cluster]
    if not runs:
        raise SystemExit(f'none of {sorted(mh_by_cluster)} found in the gate config')
    for r in runs:
        r['cmd'] = dict(r.get('cmd', {}), metallicity=float(mh_by_cluster[r['name'].partition(SEP)[0]]))
    cfg['clusters'], cfg['steps'], cfg['output_dir'] = runs, list(steps), out_dir
    return cfg


def _scalars(folder: str) -> dict:
    try:
        return json.load(open(os.path.join(folder, 'result.json'))).get('scalars', {})
    except Exception:
        return {}


def _d_plx(folder: str, release: str):
    """(d, err) = 1000 / median member parallax (DR3: global zero-point removed) with a bootstrap error; NaN if members.csv is missing."""
    p = os.path.join(folder, 'members.csv')
    if not os.path.exists(p):
        return np.nan, np.nan
    plx = pd.to_numeric(pd.read_csv(p)['Plx'], errors='coerce').to_numpy(float)
    plx = plx[np.isfinite(plx)] - (DR3_PLX_ZP_MAS if release == 'DR3' else 0.0)
    rng = np.random.default_rng(SEED)
    med = np.median(plx)
    bs = [np.median(rng.choice(plx, len(plx))) for _ in range(N_BOOT)]
    return float(1000.0 / med), float(1000.0 / med * np.std(bs) / med)


def _pull(x, ex, y, ey) -> float:
    den = np.hypot(ex, ey)
    return float((x - y) / den) if np.isfinite(den) and den > 0 else np.nan


def _median_col(path: str, col: str) -> float:
    if not os.path.exists(path):
        return np.nan
    d = pd.read_csv(path)
    return float(pd.to_numeric(d[col], errors='coerce').median()) if col in d else np.nan


def _row(out: str, name: str, summ: pd.DataFrame, release: str) -> dict:
    """One run -> the [M/H]-dependent quantities. Missing pieces give NaN (a step that failed is a result, not a crash)."""
    folder = os.path.join(out, name)
    sc = _scalars(folder)
    iso, imf = sc.get('isofit', {}), sc.get('imf_fit', {})
    d_iso = pd.to_numeric(iso.get('d_pc'), errors='coerce')
    dm_err = pd.to_numeric(iso.get('DM_err'), errors='coerce')
    err = d_iso * np.log(10) / 5 * dm_err if np.isfinite(d_iso) and np.isfinite(dm_err) else np.nan
    d_iso_err = max(err, ISO_ERR_FLOOR_FRAC * d_iso) if np.isfinite(err) else (ISO_ERR_FLOOR_FRAC * d_iso if np.isfinite(d_iso) else np.nan)
    d_plx, d_plx_err = _d_plx(folder, release)
    s = summ.loc[name] if name in summ.index else pd.Series(dtype=object)
    mem = os.path.join(folder, 'members.csv')
    return dict(N=len(pd.read_csv(mem)) if os.path.exists(mem) else np.nan, d_iso=d_iso, d_iso_err=d_iso_err, d_plx=d_plx, d_plx_err=d_plx_err,
                pull_diso_dplx=_pull(d_iso, d_iso_err, d_plx, d_plx_err), A_V=pd.to_numeric(iso.get('A_V'), errors='coerce'),
                EBV=pd.to_numeric(s.get('E(B-V)'), errors='coerce'), f_bin=pd.to_numeric(iso.get('f_bin'), errors='coerce'), G_lim=imf.get('g_lim'),
                Gamma=pd.to_numeric(s.get('Gamma'), errors='coerce'), Gamma_err=pd.to_numeric(s.get('sigma_Gamma'), errors='coerce'),
                av_pegged=iso.get('av_pegged', 'lower' if pd.to_numeric(iso.get('A_V'), errors='coerce') <= AV_BOUNDS[0] + AV_PEG_TOL else
                                  'upper' if pd.to_numeric(iso.get('A_V'), errors='coerce') >= AV_BOUNDS[1] - AV_PEG_TOL else None),
                median_M_G_corr=_median_col(os.path.join(folder, 'extinction_corrected.csv'), 'M_G_corr'))


def _mh_of(cfg: dict) -> dict:
    return {r['name']: (r.get('cmd') or {}).get('metallicity') for r in cfg['clusters']}


def summarize(gate_out: str, mh_out: str, gate_cfg: dict, mh_cfg: dict):
    """Returns (rows, pairs). rows: gate vs [M/H] run, one line per (cluster, release), columns <q>_gate, <q>_mh, d<q>. pairs: DR3-vs-DR4 pulls in both runs (informational)."""
    sg, sm = (pd.read_csv(os.path.join(o, 'summary.csv')).set_index('cluster') for o in (gate_out, mh_out))
    mh_g, mh_n = _mh_of(gate_cfg), _mh_of(mh_cfg)
    rows = []
    for name in sm.index:
        if name not in sg.index:
            continue
        cl, _, rel = name.partition(SEP)
        r = dict(cluster=cl, release=rel, mh_gate=mh_g.get(name), mh_new=mh_n.get(name), mh_source=MH_PROVENANCE.get(cl, 'Notion [M/H] cell'))
        a, b = _row(gate_out, name, sg, rel), _row(mh_out, name, sm, rel)
        for k in a:
            r[f'{k}_gate'], r[f'{k}_mh'] = a[k], b[k]
        for k in ('d_iso', 'A_V', 'f_bin', 'Gamma', 'median_M_G_corr'):
            r[f'd_{k}'] = r[f'{k}_mh'] - r[f'{k}_gate']
        r['members_unchanged'] = bool(r['N_gate'] == r['N_mh'])
        rows.append(r)
    rows = pd.DataFrame(rows)
    pairs = []
    for cl, g in rows.groupby('cluster'):
        if set(g['release']) != {'DR3', 'DR4'}:
            continue
        x, y = g[g.release == 'DR3'].iloc[0], g[g.release == 'DR4'].iloc[0]
        p = dict(cluster=cl)
        for tag in ('gate', 'mh'):
            p[f'pull_Gamma_{tag}'] = _pull(x[f'Gamma_{tag}'], x[f'Gamma_err_{tag}'], y[f'Gamma_{tag}'], y[f'Gamma_err_{tag}'])
            p[f'pull_d_iso_DR3_DR4_{tag}'] = _pull(x[f'd_iso_{tag}'], x[f'd_iso_err_{tag}'], y[f'd_iso_{tag}'], y[f'd_iso_err_{tag}'])
            for rel, z in (('DR3', x), ('DR4', y)):
                p[f'pull_diso_dplx_{rel}_{tag}'] = z[f'pull_diso_dplx_{tag}']
        pairs.append(p)
    return rows, pd.DataFrame(pairs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--stage', choices=['config', 'summary'], required=True)
    ap.add_argument('--clusters', nargs='*', default=None, help='default: every cluster in MH_NOTION')
    a = ap.parse_args(argv)
    mh = {k: v for k, v in MH_NOTION.items() if not a.clusters or k in a.clusters}
    gate_cfg = yaml.safe_load(open(os.path.join(ROOT, GATE_CONFIG)))
    if a.stage == 'config':
        out = make_mh_config(gate_cfg, mh, os.path.abspath(os.path.join(ROOT, MH_OUT)))
        yaml.safe_dump(out, open(os.path.join(ROOT, MH_CONFIG), 'w'), sort_keys=False)
        print('[M/H] used (gate run -> exploratory):')
        for k, v in mh.items():
            print(f"  {k:12s} {_mh_of(gate_cfg).get(k + SEP + 'DR4')} -> {v}   ({MH_PROVENANCE.get(k, 'Notion [M/H] cell')})")
        print(f'wrote {MH_CONFIG} ({len(out["clusters"])} runs, steps {MH_STEPS}). Run:  python -m starnest run {MH_CONFIG}\nthen:  python phase6_kit\\phase6_mh_rerun.py --stage summary')
        return 0
    mh_cfg = yaml.safe_load(open(os.path.join(ROOT, MH_CONFIG)))
    rows, pairs = summarize(os.path.join(ROOT, GATE_OUT), os.path.join(ROOT, MH_OUT), gate_cfg, mh_cfg)
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    show = ['cluster', 'release', 'mh_gate', 'mh_new', 'd_iso_gate', 'd_iso_mh', 'A_V_gate', 'A_V_mh', 'av_pegged_gate', 'av_pegged_mh', 'f_bin_gate', 'f_bin_mh', 'Gamma_gate', 'Gamma_mh', 'G_lim_gate', 'G_lim_mh',
            'members_unchanged']
    print('EXPLORATORY: gate run ([M/H] as run) vs Notion [M/H]; the pre-registered verdicts are NOT re-scored\n')
    print(rows[[c for c in show if c in rows]].round(3).to_string(index=False))
    print('\nPAIRS (informational pulls, DR3 vs DR4 and d_iso vs d_plx, in both runs)')
    print(pairs.round(2).to_string(index=False))
    if len(rows) and not rows['members_unchanged'].all():
        print('\nWARNING: member counts differ between the gate run and this run for:', list(rows.loc[~rows['members_unchanged'], 'cluster'] + SEP + rows.loc[~rows['members_unchanged'], 'release']))
    rows.to_csv(os.path.join(ROOT, OUT_CSV), index=False)
    pairs.to_csv(os.path.join(ROOT, OUT_PAIRS_CSV), index=False)
    print(f'wrote {OUT_CSV}, {OUT_PAIRS_CSV}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
