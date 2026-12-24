"""Phase 6 IMF gate: DR3 vs DR4 slope of every cluster, both refitted on the SAME mass interval (the Phase 4 gate, applied to all pairs).
TERMINOLOGY: Gamma = slope of log dN/dlogM (Salpeter -1.35), truncated-power-law MLE (starnest.imf.mle_slope, bootstrap sigma). Common range =
[max(m_min of both runs), min(m_max of both runs)]: a different completeness limit (or a default limit, see Haffner 14 DR3) cannot create a difference.
WORKFLOW: 1) for each cluster read '<cluster>__DR4' and '<cluster>__DR3' (extinction_corrected.csv, result.json imf_fit.m_min_fit); 2) own-limit fits (reference);
3) refit both on the common interval; 4) gate |G4 - G3| <= GATE_K * sigma_combined; 5) write phase6_imf_gate.csv (index=False).
GATE_K = 2.0 is the value fixed in advance in Phase 4 (1 sigma would fail ~32 % of identical-truth pairs); the quadrature sum ignores the member overlap, so it is conservative.
USAGE: python phase6_kit/phase6_imf_gate.py [run_dir=phase6/out] [Cluster1 Cluster2 ...]   (no names = every cluster that has both runs)
"""
# ===================== GLOBAL CONFIGURATION =====================
import json
import os
import sys

import numpy as np
import pandas as pd

RUN_DIR = sys.argv[1] if len(sys.argv) > 1 else 'phase6/out'
CLUSTERS = sys.argv[2:]                    # empty -> discover from folder names
TAG3, TAG4, SEP = 'DR3', 'DR4', '__'
GATE_K = 2.0                               # fixed in Phase 4, before any slope was seen
N_BOOT = 1000
EVOLVED = ('White Dwarf', 'Red Giant / Supergiant')      # same exclusion as api.EVOLVED_TYPES
M_FLOOR, M_CAP = 0.08, 50.0                               # same bounds as imf.M_MIN_FLOOR / M_MAX_CAP
MIN_STARS = 8                              # fewer stars on the common interval: gate not computable
OUT_CSV = 'phase6_imf_gate.csv'
# =================================================================
sys.path.insert(0, os.getcwd())
from starnest import imf as IMF  # noqa: E402


def load(run_dir: str, run: str):
    d = os.path.join(run_dir, run)
    t = pd.read_csv(os.path.join(d, 'extinction_corrected.csv'))
    if 'Star_Type' in t:
        t = t[~t['Star_Type'].isin(EVOLVED)]
    m, _ = IMF.mass_sample(t)
    m = np.sort(m[np.isfinite(m) & (m >= M_FLOOR) & (m <= M_CAP)])
    fit = {}
    try:
        fit = json.load(open(os.path.join(d, 'result.json')))['scalars'].get('imf_fit') or {}
    except (OSError, KeyError, ValueError):
        pass
    lo = fit.get('m_min_fit')
    if lo is None:                                        # no IMF step result: lowest complete bin edge
        b = pd.read_csv(os.path.join(d, 'imf_bins.csv'))
        w = float(np.median(np.diff(b['logM_center'])))
        lo = 10 ** (b.loc[b['complete'].astype(bool), 'logM_center'].min() - w / 2)
    return m, float(lo), fit.get('fit_min_source', 'unknown')


def _fit(m, lo, hi):
    r = IMF.mle_slope(m, lo, hi, n_boot=N_BOOT, seed=IMF.BOOT_SEED)
    return r['gamma'], r['gamma_err'], r['n']


def gate_one(run_dir: str, cluster: str) -> dict:
    (m4, lo4, s4), (m3, lo3, s3) = load(run_dir, f'{cluster}{SEP}{TAG4}'), load(run_dir, f'{cluster}{SEP}{TAG3}')
    hi, lo = float(min(m4.max(), m3.max())), max(lo4, lo3)
    row = {'cluster': cluster, 'm_lo_common': lo, 'm_hi_common': hi, 'lo_source_dr4': s4, 'lo_source_dr3': s3, 'm_lo_dr4': lo4, 'm_lo_dr3': lo3}
    n4c, n3c = int(((m4 >= lo) & (m4 <= hi)).sum()), int(((m3 >= lo) & (m3 <= hi)).sum())
    if min(n4c, n3c) < MIN_STARS or hi <= lo:
        return {**row, 'n_dr4': n4c, 'n_dr3': n3c, 'gate_pass': None, 'note': f'fewer than {MIN_STARS} stars on the common interval: gate not computable'}
    g4o, e4o, n4o = _fit(m4, lo4, None)
    g3o, e3o, n3o = _fit(m3, lo3, None)
    g4, e4, n4 = _fit(m4, lo, hi)
    g3, e3, n3 = _fit(m3, lo, hi)
    sig = float(np.hypot(e4, e3))
    # EXPLORATORY (added after the first Haffner 14 result; NOT the gate): refit above the lowest star that BOTH releases actually contain, to test whether one
    # release is incomplete near the common limit. A data-driven range: it can explain a failure, never turn it into a pass.
    lo_obs = float(max(m4[m4 >= lo].min(), m3[m3 >= lo].min()))
    expl = {}
    if lo_obs > lo and hi - lo_obs > 0 and min(((m4 >= lo_obs) & (m4 <= hi)).sum(), ((m3 >= lo_obs) & (m3 <= hi)).sum()) >= MIN_STARS:
        ge4, ee4, ne4 = _fit(m4, lo_obs, hi)
        ge3, ee3, ne3 = _fit(m3, lo_obs, hi)
        expl = {'expl_m_lo': lo_obs, 'expl_gamma_dr4': ge4, 'expl_err_dr4': ee4, 'expl_n_dr4': ne4, 'expl_gamma_dr3': ge3, 'expl_err_dr3': ee3, 'expl_n_dr3': ne3,
                'expl_delta_over_sigma': (ge4 - ge3) / float(np.hypot(ee4, ee3))}
    return {**row, **expl, 'gamma_dr4_own': g4o, 'err_dr4_own': e4o, 'n_dr4_own': n4o, 'gamma_dr3_own': g3o, 'err_dr3_own': e3o, 'n_dr3_own': n3o, 'gamma_dr4': g4, 'err_dr4': e4, 'n_dr4': n4,
            'gamma_dr3': g3, 'err_dr3': e3, 'n_dr3': n3, 'delta': g4 - g3, 'sigma_combined': sig, 'delta_over_sigma': (g4 - g3) / sig, 'gate_k': GATE_K,
            'gate_pass': bool(abs(g4 - g3) <= GATE_K * sig), 'note': ''}


def discover(run_dir: str) -> list[str]:
    names = {n for n in os.listdir(run_dir) if os.path.isdir(os.path.join(run_dir, n))}
    return sorted(n.rsplit(SEP, 1)[0] for n in names if n.endswith(SEP + TAG4) and n.rsplit(SEP, 1)[0] + SEP + TAG3 in names)


def main() -> None:
    rows = []
    for c in (CLUSTERS or discover(RUN_DIR)):
        try:
            rows.append(gate_one(RUN_DIR, c))
        except FileNotFoundError as e:                    # IMF step failed or was not run for one of the releases
            rows.append({'cluster': c, 'gate_pass': None, 'note': f'no IMF output for this pair (the imf step failed or was skipped): {os.path.basename(str(e.filename))}'})
        except Exception as e:                            # a cluster without an IMF result must not stop the others
            rows.append({'cluster': c, 'gate_pass': None, 'note': f'{type(e).__name__}: {e}'})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    cols = ['cluster', 'm_lo_common', 'm_hi_common', 'n_dr4', 'n_dr3', 'gamma_dr4', 'err_dr4', 'gamma_dr3', 'err_dr3', 'delta_over_sigma', 'gate_pass', 'expl_m_lo', 'expl_delta_over_sigma', 'note']
    print(df[[c for c in cols if c in df]].round(3).to_string(index=False))
    for r in rows:
        tag = 'N/A ' if r['gate_pass'] is None else ('PASS' if r['gate_pass'] else 'FAIL')
        print(f"  {tag} {r['cluster']:12s} {r.get('note', '')}")
    print('wrote', OUT_CSV)


if __name__ == '__main__':
    main()
