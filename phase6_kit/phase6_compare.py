"""Phase 6 comparison: DR3 vs DR4 for every cluster, with pre-registered pass/fail checks.

TERMINOLOGY
  run        = '<cluster>__DR3' or '<cluster>__DR4' (written by phase6_prepare.py; same sky circle, same window, same age and [M/H]).
  overlap    = share of members present in both releases, matched on the Gaia source_id column 'Source'. Gaia can renumber a source between
               releases, so a LOW overlap is partly a cross-match limit: the column match_rate says how many ids exist in both input files at all.
  d_plx      = 1000 / median member parallax; DR3 parallax has the global zero-point DR3_PLX_ZP_MAS removed here (members.csv keeps the raw value);
               DR4 members.csv already carries the per-star bias correction. Error = bootstrap of the members (sampling error only).
  d_iso      = isochrone-fit distance (DM -> pc) with DM_err; floored at ISO_ERR_FLOOR_FRAC of d_iso (A_V-DM-age degeneracy).
  pull       = (x - y) / sqrt(err_x^2 + err_y^2): the difference in units of the combined error.
  K          = number of GMM components chosen by BIC (result.json scalars gmm_fit.k); G_lim = faintest member and IMF limit (imf_fit.g_lim).
WORKFLOW  1) read summary.csv, run_manifest.json, members.csv, result.json of each run; 2) one row per run; 3) one row per cluster pair;
          4) apply the CRITERIA below (fixed before any Phase 6 result was seen: do not edit them after looking); 5) write CSVs, print verdicts.
GATE (planner Phase 6): distance difference within the combined error AFTER the parallax correction, for every cluster. Failures are reported, not hidden.
USAGE  python phase6_kit/phase6_compare.py phase6/out
"""
# ===================== GLOBAL CONFIGURATION =====================
import json
import os
import sys

import numpy as np
import pandas as pd

RUN_DIR = sys.argv[1] if len(sys.argv) > 1 else 'phase6/out'
OUT_RUNS, OUT_PAIRS, OUT_VERDICTS = 'phase6_runs.csv', 'phase6_pairs.csv', 'phase6_verdicts.csv'
SEP, TAG3, TAG4 = '__', 'DR3', 'DR4'
DR3_PLX_ZP_MAS = -0.017           # must equal dr3_plx_zp_mas in clusters.phase6.yaml (global DR3 zero-point)
SYS_PLX_MAS = {'DR3': 0.010, 'DR4': 0.008}   # INFORMATIONAL systematic floor added in quadrature in the *_sys columns only; never used for a verdict
N_BOOT, SEED = 500, 42
ID_COLUMNS = ('Source', 'source_id')
# ---- pre-registered acceptance criteria (|pull| limits) ----
GATE_D_PULL = 1.0                 # d_plx DR3 vs DR4 (the Phase 6 gate)
PULL_MAX = 1.0                    # sigma_1D and Gamma agreement
F_BIN_PEG_HI, F_BIN_PEG_LO = 0.99, 0.01   # same thresholds as starnest.extinction_isochrone (informational flag only)
AV_BOUNDS, AV_PEG_TOL = (0.0, 5.0), 0.01   # same as starnest.extinction_isochrone (a test checks equality); A_V within AV_PEG_TOL of a bound = pegged (informational flag only)
ISO_PULL_MAX = 2.0                # d_iso within 2 sigma of the same release's d_plx
ISO_ERR_FLOOR_FRAC = 0.03
SIGMA_1D_INVALID_KMS = 5.0       # VALIDITY GUARD (fixed 2026-12-22 before the Ruprecht147 re-run): sigma_1D above this in either release = the mixture did not isolate a cluster -> cluster INVALID, its other rows are not computable
MIN_OVERLAP = 0.5                 # overlap = |both| / min(N3, N4); below this the two member lists are largely different stars: flagged, not a pass/fail on science
GAMMA_BOUNDS = (1 - 4.5, 1 - 0.5)            # Gamma = 1 - alpha with imf.ALPHA_BOUNDS = (0.5, 4.5); a value on an edge is a boundary artefact
GAMMA_BOUND_TOL, GAMMA_ERR_MIN = 1e-3, 1e-6
# ==================================================================


def _boot_d(plx: np.ndarray, zp: float = 0.0) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    plx = plx[np.isfinite(plx)] - zp
    med = np.median(plx)
    bs = [np.median(rng.choice(plx, len(plx))) for _ in range(N_BOOT)]
    return float(1000.0 / med), float(1000.0 / med * np.std(bs) / med)


def _pull(x, ex, y, ey):
    den = np.hypot(ex, ey)
    return float((x - y) / den) if np.isfinite(den) and den > 0 else np.nan


def _gamma_at_bound(g, ge) -> bool:
    if g is None or not np.isfinite(g):
        return False
    on_edge = min(abs(g - GAMMA_BOUNDS[0]), abs(g - GAMMA_BOUNDS[1])) < GAMMA_BOUND_TOL
    return bool(on_edge or (ge is not None and np.isfinite(ge) and ge < GAMMA_ERR_MIN))


def _ids(m: pd.DataFrame):
    col = next((c for c in ID_COLUMNS if c in m.columns), None)
    return set(m[col].dropna().astype('int64')) if col else None


def build_runs(run_dir: str) -> pd.DataFrame:
    summ = pd.read_csv(os.path.join(run_dir, 'summary.csv')).set_index('cluster')
    man = {c['name']: c for c in json.load(open(os.path.join(run_dir, 'run_manifest.json')))['clusters']}
    rows = []
    for name, s in summ.iterrows():
        cl, _, tag = name.partition(SEP)
        row = dict(cluster=cl, release=tag, status=s['status'], failed_steps=s.get('failed_steps'))
        mpath = os.path.join(run_dir, name.replace(' ', '_'), 'members.csv')
        if os.path.exists(mpath):
            m = pd.read_csv(mpath)
            zp = DR3_PLX_ZP_MAS if tag == TAG3 else 0.0
            d, de = _boot_d(m['Plx'].to_numpy(float), zp)
            d_raw, _ = _boot_d(m['Plx'].to_numpy(float), 0.0)
            row.update(N=len(m), G_lim_members=float(m['Gmag'].max()), d_plx=d, d_plx_err=de, d_plx_uncorrected=d_raw)
        rel = (man.get(name) or {}).get('release') or {}
        row.update(preset=rel.get('quality_preset'), plx_correction=rel.get('parallax_correction'), file_suspect=(rel.get('completeness') or {}).get('suspect'))
        try:
            sc = json.load(open(os.path.join(run_dir, name.replace(' ', '_'), 'result.json'))).get('scalars', {})
        except Exception:
            sc = {}
        iso, fit, gfit = sc.get('isofit', {}), sc.get('imf_fit', {}), sc.get('gmm_fit', {})
        row.update(K=gfit.get('k'), G_lim_imf=fit.get('g_lim'), imf_limit_source=fit.get('fit_min_source'), imf_lower_edge_loose=bool(fit.get('lower_edge_loose')))
        if iso.get('d_pc') is not None:
            d_iso = float(iso['d_pc'])
            dm_err = float(iso.get('DM_err', np.nan))
            err = d_iso * np.log(10) / 5 * dm_err if np.isfinite(dm_err) else np.nan
            row.update(d_iso=d_iso, d_iso_err=max(err, ISO_ERR_FLOOR_FRAC * d_iso) if np.isfinite(err) else ISO_ERR_FLOOR_FRAC * d_iso, converged=iso.get('converged'), f_bin=iso.get('f_bin'), A_V=iso.get('A_V'))
        for k_out, k_in in (('E(B-V)', 'E(B-V)'), ('Gamma', 'Gamma'), ('Gamma_err', 'sigma_Gamma'), ('sigma_1D', 'sigma_1D'), ('sigma_1D_err', 'sigma_1D_err'),
                            ('v_out', 'v_out'), ('MSR', 'MSR')):
            row[k_out] = s.get(k_in)
        row['Gamma_at_bound'] = _gamma_at_bound(pd.to_numeric(row.get('Gamma'), errors='coerce'), pd.to_numeric(row.get('Gamma_err'), errors='coerce'))
        rows.append(row)
    return pd.DataFrame(rows)


def build_pairs(runs: pd.DataFrame, run_dir: str) -> pd.DataFrame:
    out = []
    for cl, g in runs.groupby('cluster'):
        v = {r['release']: r for _, r in g.iterrows()}
        if TAG3 not in v or TAG4 not in v:
            out.append(dict(cluster=cl, note='needs both a DR3 and a DR4 run'))
            continue
        a, b = v[TAG3], v[TAG4]
        row = dict(cluster=cl, status_DR3=a['status'], status_DR4=b['status'], N_DR3=a.get('N'), N_DR4=b.get('N'), K_DR3=a.get('K'), K_DR4=b.get('K'),
                   G_lim_DR3=a.get('G_lim_imf'), G_lim_DR4=b.get('G_lim_imf'))
        try:
            i3 = _ids(pd.read_csv(os.path.join(run_dir, f'{cl}{SEP}{TAG3}', 'members.csv')))
            i4 = _ids(pd.read_csv(os.path.join(run_dir, f'{cl}{SEP}{TAG4}', 'members.csv')))
        except Exception:
            i3 = i4 = None
        if i3 is not None and i4 is not None and i3 and i4:
            both = len(i3 & i4)
            row.update(n_both=both, overlap=both / min(len(i3), len(i4)), jaccard=both / len(i3 | i4))
        for key, ek, nm in (('d_plx', 'd_plx_err', 'd_plx'), ('d_iso', 'd_iso_err', 'd_iso'), ('sigma_1D', 'sigma_1D_err', 'sigma_1D'), ('Gamma', 'Gamma_err', 'Gamma')):
            if key in a and key in b:
                row[f'{nm}_DR3'], row[f'{nm}_DR4'] = a[key], b[key]
                row[f'pull_{nm}'] = _pull(a[key], a[ek], b[key], b[ek])
        if pd.notna(a.get('d_plx')) and pd.notna(b.get('d_plx')):          # informational: add the systematic floor in quadrature
            e3 = np.hypot(a['d_plx_err'], a['d_plx'] ** 2 * SYS_PLX_MAS['DR3'] / 1000.0)
            e4 = np.hypot(b['d_plx_err'], b['d_plx'] ** 2 * SYS_PLX_MAS['DR4'] / 1000.0)
            row['pull_d_plx_with_sys'] = _pull(a['d_plx'], e3, b['d_plx'], e4)
            row['d_plx_DR3_uncorrected'] = a.get('d_plx_uncorrected')
        out.append(row)
    return pd.DataFrame(out)


def failure_summary(vd):
    """Every non-informational check that FAILED (passed is False) or could not be computed (passed is None), grouped by cluster.
    Reporting only: no limit and no verdict is changed. Terminology: 'GATE' rows are the d_plx check; the rest are sigma_1D, Gamma, d_iso rows."""
    keep = vd[~vd['informational'].astype(bool)]
    fail = keep[keep['passed'].map(lambda v: pd.notna(v) and not bool(v))]                    # passed holds True / False / None
    nc = keep[keep['passed'].isna()]
    return ({cl: list(g['check']) for cl, g in fail.groupby('cluster', sort=False)},
            {cl: list(g['check']) for cl, g in nc.groupby('cluster', sort=False)})


def verdicts(pairs: pd.DataFrame, runs: pd.DataFrame) -> list[dict]:
    out = []

    def add(cl, check, pull, lim, informational=False):
        ok = None if not np.isfinite(pull) else bool(abs(pull) <= lim)
        out.append(dict(cluster=cl, check=check, pull=pull, limit=lim, passed=ok, informational=informational))

    for _, p in pairs.iterrows():
        cl = p['cluster']
        if 'note' in p and isinstance(p['note'], str):
            out.append(dict(cluster=cl, check=p['note'], pull=np.nan, limit=np.nan, passed=None, informational=False))
            continue
        add(cl, 'GATE d_plx DR3(zp-corrected) vs DR4(bias-corrected)', p.get('pull_d_plx', np.nan), GATE_D_PULL)
        add(cl, 'sigma_1D DR3 vs DR4', p.get('pull_sigma_1D', np.nan), PULL_MAX)
        g = runs[runs.cluster == cl].set_index('release')
        if TAG3 in g.index and TAG4 in g.index and (g.loc[TAG3, 'Gamma_at_bound'] or g.loc[TAG4, 'Gamma_at_bound']):
            out.append(dict(cluster=cl, check='Gamma DR3 vs DR4 [pegged at IMF bound -> invalid]', pull=np.nan, limit=PULL_MAX, passed=None, informational=False))
        else:
            flagged = [t for t in (TAG3, TAG4) if t in g.index and (g.loc[t, 'imf_limit_source'] == 'default' or bool(g.loc[t, 'imf_lower_edge_loose']))]
            note = f" [{'/'.join(flagged)}: IMF used the default lower limit or lower edge is loose -> Gamma is not a mass-function slope; compare with phase4_imf_gate on the common range]" if flagged else ''
            add(cl, 'Gamma DR3 vs DR4' + note, p.get('pull_Gamma', np.nan), PULL_MAX)             # verdict number unchanged: the flag is annotation, not a new pass
        for tag in (TAG3, TAG4):
            if tag in g.index and pd.notna(g.loc[tag].get('d_iso')) and pd.notna(g.loc[tag].get('d_plx')):
                r = g.loc[tag]
                add(cl, f'd_iso vs d_plx within {tag}', _pull(r['d_iso'], r['d_iso_err'], r['d_plx'], r['d_plx_err']), ISO_PULL_MAX)
        for tag in (TAG3, TAG4):                                         # informational only: never changes a pass/fail
            fb = pd.to_numeric(g.loc[tag].get('f_bin'), errors='coerce') if tag in g.index else np.nan
            if pd.notna(fb) and (fb >= F_BIN_PEG_HI or fb <= F_BIN_PEG_LO):
                out.append(dict(cluster=cl, check=f"isofit f_bin pegged at {'upper' if fb >= F_BIN_PEG_HI else 'lower'} bound in {tag} (f_bin={fb:.2f}): "
                                f"{'d_iso / A_V of this fit are unconstrained' if fb >= F_BIN_PEG_HI else 'no binary sequence detected'} (informational)",
                                pull=np.nan, limit=np.nan, passed=None, informational=True))
        for tag in (TAG3, TAG4):                                         # informational only: A_V on its bound -> the bound, not the CMD, set A_V and d_iso
            av = pd.to_numeric(g.loc[tag].get('A_V'), errors='coerce') if tag in g.index else np.nan
            if pd.notna(av) and (av <= AV_BOUNDS[0] + AV_PEG_TOL or av >= AV_BOUNDS[1] - AV_PEG_TOL):
                out.append(dict(cluster=cl, check=f"isofit A_V pegged at {'lower' if av <= AV_BOUNDS[0] + AV_PEG_TOL else 'upper'} bound in {tag} (A_V={av:.3f}): "
                                'A_V and d_iso of this fit are set by the bound / prior, not the CMD (informational)', pull=np.nan, limit=np.nan, passed=None, informational=True))
        add(cl, 'd_plx with systematic floor (informational)', p.get('pull_d_plx_with_sys', np.nan), GATE_D_PULL, informational=True)
        if pd.notna(p.get('overlap')):
            out.append(dict(cluster=cl, check=f"member overlap {p['overlap']:.2f} >= {MIN_OVERLAP} (informational)", pull=np.nan, limit=MIN_OVERLAP,
                            passed=bool(p['overlap'] >= MIN_OVERLAP), informational=True))
        for key in ('K', 'G_lim'):
            if pd.notna(p.get(f'{key}_DR3')) and pd.notna(p.get(f'{key}_DR4')) and p[f'{key}_DR3'] != p[f'{key}_DR4']:
                out.append(dict(cluster=cl, check=f"{key} differs: DR3 {p[f'{key}_DR3']} vs DR4 {p[f'{key}_DR4']} (informational)", pull=np.nan, limit=np.nan, passed=None,
                                informational=True))
    return apply_validity_guard(out, runs)


def apply_validity_guard(out: list[dict], runs: pd.DataFrame) -> list[dict]:
    """Terminology: a cluster is INVALID when sigma_1D > SIGMA_1D_INVALID_KMS in either release (real open clusters have ~0.2-1 km/s; ~20 km/s means the GMM
    locked onto a field population). Workflow: (1) find such clusters in runs, (2) set passed=None on all their non-informational rows and tag the
    check text, (3) add one non-informational FAIL row so the cluster is never silently dropped. Limits of every other check are untouched."""
    bad = {}
    for cl, g in runs.groupby('cluster'):
        s = {r['release']: r.get('sigma_1D') for _, r in g.iterrows() if pd.notna(r.get('sigma_1D')) and r.get('sigma_1D') > SIGMA_1D_INVALID_KMS}
        if s:
            bad[cl] = s
    if not bad:
        return out
    res = []
    for r in out:
        if r['cluster'] in bad and not r['informational']:
            r = dict(r, passed=None, check='[INVALID cluster] ' + r['check'])
        res.append(r)
    for cl, s in bad.items():
        res.append(dict(cluster=cl, check='VALIDITY sigma_1D > %.1f km/s (%s) -> cluster INVALID, not a cluster' % (SIGMA_1D_INVALID_KMS, ', '.join(f'{k} {v:.1f}' for k, v in s.items())),
                        pull=np.nan, limit=SIGMA_1D_INVALID_KMS, passed=False, informational=False))
    return res


if __name__ == '__main__':
    runs = build_runs(RUN_DIR)
    pairs = build_pairs(runs, RUN_DIR)
    vd = pd.DataFrame(verdicts(pairs, runs))
    runs.to_csv(OUT_RUNS, index=False)
    pairs.to_csv(OUT_PAIRS, index=False)
    vd.to_csv(OUT_VERDICTS, index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(runs[[c for c in ['cluster', 'release', 'status', 'N', 'K', 'G_lim_imf', 'd_plx', 'd_plx_err', 'd_iso', 'd_iso_err', 'Gamma', 'Gamma_err', 'sigma_1D',
                            'sigma_1D_err', 'file_suspect'] if c in runs]].round(3).to_string(index=False))
    print('\nPAIRS')
    print(pairs.round(3).to_string(index=False))
    print('\nVERDICTS (limits fixed in advance; informational rows never decide the gate)')
    for r in vd.to_dict('records'):
        tag = 'N/A ' if r['passed'] is None else ('PASS' if r['passed'] else 'FAIL')
        pull = f"pull={r['pull']:+.2f} (limit {r['limit']})" if np.isfinite(r['pull']) else ''
        print(f"  {tag}  {r['cluster']:12s} {r['check']:72s} {pull}")
    gate = vd[vd['check'].str.contains('GATE')]
    g_fail = [c for c, v in zip(gate['cluster'], gate['passed']) if v is not None and pd.notna(v) and not bool(v)]
    g_nc = [c for c, v in zip(gate['cluster'], gate['passed']) if v is None or pd.isna(v)]
    inv = list(vd.loc[vd['check'].str.startswith('VALIDITY'), 'cluster'])
    print('\nPHASE 6 GATE:', 'PASSED for every valid cluster' if not g_fail else 'FAILED for: %s (document, do not hide)' % g_fail,
          '' if not g_nc else '| NOT COMPUTABLE for: %s' % g_nc, '' if not inv else '| INVALID (validity guard): %s' % inv)
    failed, notcomp = failure_summary(vd)
    print('\nALL NON-INFORMATIONAL FAILURES (gate line above counts d_plx only):')
    for cl, checks in failed.items():
        for c in checks:
            print(f'  FAIL  {cl:12s} {c}')
    for cl, checks in notcomp.items():
        for c in checks:
            print(f'  N/C   {cl:12s} {c}')
    if not failed and not notcomp:
        print('  none')
    print(f'wrote {OUT_RUNS}, {OUT_PAIRS}, {OUT_VERDICTS}')
