"""Phase 6 kit tests (synthetic data, MOCK isochrone grid, no network).
TERMINOLOGY: common circle = largest circle inside both release cones; clip = keep rows inside it; pair = DR3 run + DR4 run of one cluster.
WORKFLOW: geometry -> cone estimate -> clip two synthetic exports -> frozen half-width rule -> config generation (validated by the CLI loader) ->
compare on hand-made run folders -> one real CLI run of the generated config on a synthetic DR3/DR4 pair (checks K is exposed and the release presets apply)."""
# ===================== GLOBAL CONFIGURATION =====================
import importlib.util
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
KIT = os.path.join(ROOT, 'phase6_kit')
CONE3, CONE4 = (150.0, -30.0, 70.0), (150.15, -30.05, 60.0)     # (ra, dec, radius arcmin) of the two synthetic exports
# ================================================================
sys.path.insert(0, os.path.join(ROOT, 'tests'))
import numpy as np
import pandas as pd
import pytest
import yaml
from starnest import cli
from starnest import gaia_release as GR
from test_cli import CLUSTER_AGE, env  # noqa: F401  (module fixture: MOCK grid + patches)
from test_methods import gaia_like


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(KIT, name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _load('phase6_prepare')


def _cone_rows(df, cone):
    return df[P.sep_arcmin(df['RA_ICRS'].to_numpy(), df['DE_ICRS'].to_numpy(), cone[0], cone[1]) <= cone[2]].reset_index(drop=True)


def _to_archive(df, bias=-0.05):
    inv = {v: k for k, v in GR.ARCHIVE_TO_INTERNAL.items()}
    a = df.rename(columns=inv)
    a['tentative_parallax_bias'] = bias
    a['unreliable_astrometry'], a['unreliable_g_photometry'] = 'false', 'false'
    for c in ('phot_g_mean_flux_over_error', 'phot_bp_mean_flux_over_error', 'phot_rp_mean_flux_over_error'):
        a[c] = 100.0
    a['parallax'] = a['parallax'] + bias                         # raw archive parallax = truth + bias; the pipeline subtracts the bias -> back to the truth
    return a


def _make_pair(tmp, name='SYN', n_fld=2500):
    base = gaia_like(300, n_fld, seed=5)
    base['Source'] = np.arange(1, len(base) + 1, dtype='int64')
    d3, d4 = _cone_rows(base, CONE3), _cone_rows(base, CONE4)
    data = tmp / 'data'
    data.mkdir(exist_ok=True)
    d3.to_csv(data / f'{name}_gaiadr3_raw.csv', index=False)
    _to_archive(d4).to_csv(data / f'{name}_gaiadr4_raw.csv', index=False)
    return d3, d4


def _table(tmp, hw=150, extra=''):
    t = dict(defaults=dict(data_dir='data', out_dir='phase6', dr3_plx_zp_mas=-0.017),
             clusters=[dict(name='SYN', dr3_csv='SYN_gaiadr3_raw.csv', dr4_csv='SYN_gaiadr4_raw.csv', distance_lit=340, half_width=hw, logAge=8.8, mh=0.0)])
    p = tmp / 'table.yaml'
    p.write_text(yaml.safe_dump(t) + extra)
    return str(p)


# ---------------- geometry ----------------
def test_separation_known_values():
    assert P.sep_arcmin(10, 0, 10, 1 / 60) == pytest.approx(1.0, abs=1e-6)
    assert P.sep_arcmin(0, 89.9, 180, 89.9) == pytest.approx(12.0, abs=1e-6)               # across the pole: 0.2 deg
    assert P.sep_arcmin(359.999, 0, 0.001, 0) == pytest.approx(0.12, abs=1e-6)             # RA wrap


def test_estimate_cone_recovers_uniform_disc():
    rng = np.random.default_rng(0)
    r = 30.0 * np.sqrt(rng.uniform(size=20000))
    th = rng.uniform(0, 2 * np.pi, 20000)
    ra, de = 200 + (r / 60) * np.cos(th) / np.cos(np.radians(-40)), -40 + (r / 60) * np.sin(th)
    ra0, de0, rad = P.estimate_cone(ra, de)
    assert P.sep_arcmin(ra0, de0, 200, -40) < 0.3 and 29.3 < rad < 30.7


def test_common_circle_cases():
    inside = P.common_circle((10, 0, 60), (10, 0.1, 10))                                    # 6' apart, small circle inside the big one
    assert inside['radius_arcmin'] == pytest.approx(10) and inside['relation'] == 'second_inside_first'
    swapped = P.common_circle((10, 0.1, 10), (10, 0, 60))
    assert swapped['radius_arcmin'] == pytest.approx(10) and swapped['relation'] == 'first_inside_second'
    lens = P.common_circle((10, 0, 30), (10, 0.5, 30))                                      # 30' apart: radius (30 + 30 - 30) / 2 = 15
    assert lens['relation'] == 'lens' and lens['radius_arcmin'] == pytest.approx(15, abs=0.05)
    assert P.sep_arcmin(lens['ra'], lens['dec'], 10, 0.25) < 0.05                           # centre halfway for equal radii
    c1, c2 = (10, 0, 30), (10.4, 0.2, 20)                                                   # unequal radii: the new circle must lie inside BOTH
    c = P.common_circle(c1, c2)
    assert P.sep_arcmin(c['ra'], c['dec'], 10, 0) + c['radius_arcmin'] <= 30 + 1e-3
    assert P.sep_arcmin(c['ra'], c['dec'], 10.4, 0.2) + c['radius_arcmin'] <= 20 + 1e-3
    assert P.common_circle(c1, c2, safety=0.9)['radius_arcmin'] == pytest.approx(0.9 * c['radius_arcmin'])
    with pytest.raises(ValueError, match='do not overlap'):
        P.common_circle((10, 0, 5), (11, 0, 5))


# ---------------- frozen rule ----------------
def test_frozen_halfwidth_matches_original_formula():
    rng = np.random.default_rng(1)
    p, e = rng.normal(0.274, 0.02, 181), np.full(181, 0.027)
    r = P.frozen_halfwidth(p, e, 4800.0)
    med = np.median(p)
    sig = 1.4826 * np.median(np.abs(p - med))
    delta = max(3.0 * sig, 3.0 * 0.027)                                                     # halfwidth_rule.py, line for line
    hw = np.ceil(max(abs(1000 / (med - delta) - 4800), abs(1000 / (med + delta) - 4800)) / 10) * 10
    assert r['half_width'] == hw and r['floor_binding'] == (3 * 0.027 > 3 * sig)
    with pytest.raises(ValueError):
        P.frozen_halfwidth(np.array([0.05, 0.06, 0.04]), np.array([0.1, 0.1, 0.1]), 3000)  # window reaches zero parallax


# ---------------- clip / config ----------------
def test_row_capped_export_is_refused(tmp_path):
    _make_pair(tmp_path)
    f = tmp_path / 'data' / 'SYN_gaiadr3_raw.csv'
    pd.read_csv(f).head(2000).to_csv(f, index=False)                                         # exactly a typical cap: an arbitrary subset of the sky
    rep = P.stage_clip(P.load_table(_table(tmp_path)), str(tmp_path)).iloc[0]
    assert rep['status'] == 'failed' and 'row cap' in rep['note'] and 'DR3' in rep['note']
    assert not (tmp_path / 'phase6/data_common/SYN_DR3.csv').exists()
    t = yaml.safe_load(open(_table(tmp_path)))
    t['clusters'][0]['accept_row_cap'] = True
    (tmp_path / 't3.yaml').write_text(yaml.safe_dump(t))
    assert P.stage_clip(P.load_table(str(tmp_path / 't3.yaml')), str(tmp_path)).iloc[0]['status'] == 'ok'



def test_clip_writes_same_circle_for_both_releases(tmp_path):
    d3, d4 = _make_pair(tmp_path)
    cfg = P.load_table(_table(tmp_path))
    rep = P.stage_clip(cfg, str(tmp_path)).iloc[0]
    assert rep['status'] == 'ok' and rep['DR3_n_in'] == len(d3) and rep['DR4_n_in'] == len(d4)
    assert 0.9 * 60 < rep['common_r_arcmin'] < 60 * 1.0 and rep['relation'] in ('lens', 'second_inside_first')
    c3 = pd.read_csv(tmp_path / 'phase6/data_common/SYN_DR3.csv')
    c4 = pd.read_csv(tmp_path / 'phase6/data_common/SYN_DR4.csv')
    assert 'ra' in c4.columns and 'RA_ICRS' in c3.columns                                    # schemas untouched (clip does not rename)
    for df, (ra, de) in ((c3, ('RA_ICRS', 'DE_ICRS')), (c4, ('ra', 'dec'))):
        assert P.sep_arcmin(df[ra].to_numpy(), df[de].to_numpy(), rep['common_ra'], rep['common_dec']).max() <= rep['common_r_arcmin'] + 1e-6
    assert abs(len(c3) - len(c4)) <= 0.05 * len(c3) and len(c3) < len(d3)                    # same sky, same stars (synthetic: ids shared) -> near-equal counts
    assert not pd.read_csv(tmp_path / 'phase6/clip_report.csv').columns.str.startswith('Unnamed').any()


def test_clip_failure_is_isolated_and_wrong_configured_cone_is_caught(tmp_path):
    _make_pair(tmp_path)
    t = yaml.safe_load(open(_table(tmp_path)))
    t['clusters'].append(dict(name='GONE', dr3_csv='x3.csv', dr4_csv='x4.csv', distance_lit=100, half_width=10, logAge=8.0, mh=0.0))
    t['clusters'][0]['cone_dr3'] = dict(ra=150.0, dec=-30.0, radius_arcmin=5.0)               # claims 5' but the file reaches ~70'
    (tmp_path / 't2.yaml').write_text(yaml.safe_dump(t))
    rep = P.stage_clip(P.load_table(str(tmp_path / 't2.yaml')), str(tmp_path)).set_index('cluster')
    assert rep.loc['GONE', 'status'] == 'failed' and 'x3.csv' in rep.loc['GONE', 'note']
    assert rep.loc['SYN', 'status'] == 'failed' and 'wrong cone' in rep.loc['SYN', 'note']


def test_config_is_valid_for_the_cli_and_differs_only_by_release(tmp_path):
    _make_pair(tmp_path)
    cfg = P.load_table(_table(tmp_path))
    P.stage_clip(cfg, str(tmp_path))
    path = P.stage_config(cfg, str(tmp_path))
    loaded = cli.load_config(path)                                                           # the real validator: unknown keys / bad values raise
    runs = {c['name']: c for c in loaded['clusters']}
    a, b = runs['SYN__DR3'], runs['SYN__DR4']
    assert a['release'] == 'DR3' and b['release'] == 'DR4'
    assert a['gmm']['half_width'] == b['gmm']['half_width'] == 150 and a['cmd']['age'] == b['cmd']['age'] == 8.8
    assert a['gmm']['plx_zp'] == -0.017 and 'plx_zp' not in b['gmm']                          # zero-point only on DR3; DR4 uses the per-star bias
    assert loaded['output_dir_resolved'] == os.path.abspath(os.path.join(str(tmp_path), 'phase6', 'out'))        # CLI resolves output_dir against the CWD, not the config file
    assert 'ruwe_max' not in a['gmm'] and 'ruwe_max' not in b['gmm']                         # presets must not be overridden


def test_null_halfwidth_needs_pass1_then_resolves(tmp_path):
    _make_pair(tmp_path)
    cfg = P.load_table(_table(tmp_path, hw=None))
    P.stage_clip(cfg, str(tmp_path))
    with pytest.raises(SystemExit):
        P.stage_config(cfg, str(tmp_path))                                                   # refuses to guess
    p1 = yaml.safe_load(open(P.stage_pass1(cfg, str(tmp_path))))
    r = p1['clusters'][0]
    assert r['name'] == 'SYN__pass1' and r['release'] == 'DR4' and r['plx_correction'] == 'none' and r['gmm']['half_width'] == pytest.approx(0.96 * 340, abs=0.1)
    assert p1['output_dir'] == os.path.abspath(os.path.join(str(tmp_path), 'phase6', 'out_pass1'))     # where stage_halfwidth reads
    out = tmp_path / 'phase6/out_pass1/SYN__pass1'
    out.mkdir(parents=True)
    m = _cone_rows(gaia_like(300, 0, seed=5), CONE4).assign(Plx=lambda d: d['Plx'])
    m.to_csv(out / 'members.csv', index=False)                                               # stands in for the pass-1 GMM output
    hw = P.stage_halfwidth(cfg, str(tmp_path)).iloc[0]
    assert hw['half_width'] % 10 == 0 and hw['half_width'] > 0
    assert yaml.safe_load(open(P.stage_config(cfg, str(tmp_path))))['clusters'][0]['gmm']['half_width'] == hw['half_width']


# ---------------- compare ----------------
def _fake_run(run_dir, name, release, N, d_plx_mas, d_iso, gamma, k, ids, sigma=0.5):
    cd = run_dir / name
    cd.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(len(name))
    pd.DataFrame(dict(Source=ids, Plx=rng.normal(d_plx_mas, 0.01, N), Gmag=rng.uniform(8, 17, N))).to_csv(cd / 'members.csv', index=False)
    json.dump(dict(scalars=dict(isofit=dict(d_pc=d_iso, DM_err=0.1, converged=True), imf_fit=dict(g_lim=17.0), gmm_fit=dict(k=k))), open(cd / 'result.json', 'w'))
    return dict(cluster=name, status='ok', N=N, d=0, **{'E(B-V)': 0.1, 'logAge': 8.8, 'Gamma': gamma, 'sigma_Gamma': 0.3, 'MSR': 1, 'v_out': 0.1, 'sigma_1D': sigma,
                                                         'sigma_1D_err': 0.05, 'v_out_err': 0.1, 'failed_steps': ''}), dict(name=name, release=dict(release=release))


def _fake_dir(tmp, specs):
    run_dir = tmp / 'out'
    rows, man = [], []
    for s in specs:
        r, m = _fake_run(run_dir, *s)
        rows.append(r), man.append(m)
    pd.DataFrame(rows).to_csv(run_dir / 'summary.csv', index=False)
    json.dump(dict(clusters=man), open(run_dir / 'run_manifest.json', 'w'))
    return str(run_dir)


def test_compare_gate_pass_and_fail(tmp_path, monkeypatch):
    C = _load('phase6_compare')
    ids = np.arange(100)
    d = _fake_dir(tmp_path, [
        ('GOOD__DR3', 'DR3', 100, 2.917, 340.0, -0.6, 2, ids),        # DR3 zp-corrected: plx 2.917 + 0.017 = 2.934 -> 340.8 pc
        ('GOOD__DR4', 'DR4', 100, 2.934, 341.0, -0.7, 2, ids),
        ('BAD__DR3', 'DR3', 100, 2.917, 340.0, -0.6, 2, ids),
        ('BAD__DR4', 'DR4', 100, 2.800, 357.0, -0.7, 3, np.arange(1000, 1100))])     # 4 % farther, other K, 0 member overlap
    runs = C.build_runs(d)
    pairs = C.build_pairs(runs, d).set_index('cluster')
    assert pairs.loc['GOOD', 'overlap'] == 1.0 and pairs.loc['BAD', 'overlap'] == 0.0
    assert pairs.loc['GOOD', 'K_DR3'] == 2 and pairs.loc['BAD', 'K_DR4'] == 3
    assert abs(pairs.loc['GOOD', 'pull_d_plx']) < 1.0 < abs(pairs.loc['BAD', 'pull_d_plx'])
    assert pairs.loc['GOOD', 'd_plx_DR3_uncorrected'] > pairs.loc['GOOD', 'd_plx_DR3']       # the zero-point shortens DR3 distances
    vd = pd.DataFrame(C.verdicts(pairs.reset_index(), runs))
    gate = vd[vd['check'].str.startswith('GATE')].set_index('cluster')['passed']
    assert bool(gate['GOOD']) is True and bool(gate['BAD']) is False
    ov = vd[vd['check'].str.startswith('member overlap')].set_index('cluster')
    assert bool(ov.loc['BAD', 'passed']) is False and bool(ov.loc['BAD', 'informational']) is True          # flagged, never part of the gate


def test_compare_flags_default_imf_limit_without_changing_the_verdict(tmp_path):
    C = _load('phase6_compare')
    ids = np.arange(80)
    d = _fake_dir(tmp_path, [('F__DR3', 'DR3', 80, 2.917, 340.0, 3.0, 3, ids), ('F__DR4', 'DR4', 80, 2.934, 341.0, -0.6, 3, ids)])
    rj = tmp_path / 'out' / 'F__DR3' / 'result.json'
    r = json.load(open(rj))
    r['scalars']['imf_fit'] = dict(g_lim=None, fit_min_source='default', lower_edge_loose=True)
    json.dump(r, open(rj, 'w'))
    runs = C.build_runs(d)
    vd = pd.DataFrame(C.verdicts(C.build_pairs(runs, d), runs))
    g = vd[vd['check'].str.startswith('Gamma')].iloc[0]
    assert 'DR3' in g['check'] and 'not a mass-function slope' in g['check']
    assert bool(g['passed']) is False                                                           # annotation only: the number still fails


def test_compare_pegged_gamma_is_invalid_not_pass(tmp_path):
    C = _load('phase6_compare')
    ids = np.arange(60)
    d = _fake_dir(tmp_path, [('P__DR3', 'DR3', 60, 2.917, 340.0, -3.5, 1, ids), ('P__DR4', 'DR4', 60, 2.934, 341.0, -3.5, 1, ids)])    # Gamma = 1 - 4.5: on the bound
    runs = C.build_runs(d)
    vd = pd.DataFrame(C.verdicts(C.build_pairs(runs, d), runs))
    g = vd[vd['check'].str.startswith('Gamma')]
    assert len(g) == 1 and 'invalid' in g.iloc[0]['check'] and g.iloc[0]['passed'] is None


def _load_gate(run_dir):
    old = sys.argv
    sys.argv = ['x', run_dir]
    try:
        return _load('phase6_imf_gate')
    finally:
        sys.argv = old


# ---------------- verify.py per-release rows ----------------
def test_verify_matches_release_rows_and_uses_release_floors(tmp_path, monkeypatch):
    V = _load_verify()
    summ = pd.DataFrame([dict(cluster='AA__DR3', status='ok', N=100, d=340.0), dict(cluster='AA__DR4', status='ok', N=100, d=341.0)])
    summ.to_csv(tmp_path / 'summary.csv', index=False)
    lit = pd.DataFrame([dict(cluster='AA', release='DR3', source='synthetic', d_pc=340.0), dict(cluster='AA', release='DR4', source='synthetic', d_pc=400.0)])
    lit.to_csv(tmp_path / 'lit.csv', index=False)
    s, lt = V.load_tables(str(tmp_path / 'summary.csv'), str(tmp_path / 'lit.csv'))
    chk = V.run_checks(s, lt, str(tmp_path)).set_index('cluster')
    assert chk.loc['AA[DR3]'].query("quantity == 'd_pc'")['status'].iloc[0] == 'PASS' and chk.loc['AA[DR4]'].query("quantity == 'd_pc'")['status'].iloc[0] == 'FAIL'
    monkeypatch.setitem(V.TOL_BY_RELEASE, 'DR4', dict(PM_TOL_FLOOR_MASYR=0.01, PLX_TOL_FLOOR_MAS=0.002))        # the DR4 floors are independent of the DR3 floors
    assert V.TOL_BY_RELEASE['DR3']['PLX_TOL_FLOOR_MAS'] == V.PLX_TOL_FLOOR_MAS == 0.03
    lit.loc[0, 'release'] = 'DR5'
    lit.to_csv(tmp_path / 'lit.csv', index=False)
    with pytest.raises(SystemExit):
        V.run_checks(*V.load_tables(str(tmp_path / 'summary.csv'), str(tmp_path / 'lit.csv')), str(tmp_path))


def _load_verify():
    spec = importlib.util.spec_from_file_location('verify_mod', os.path.join(ROOT, 'examples', 'verify.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------- end to end ----------------
def test_generated_config_runs_end_to_end_and_exposes_k(env, tmp_path):                      # noqa: F811
    d, _ = env
    _make_pair(tmp_path)
    cfg = P.load_table(_table(tmp_path))
    P.stage_clip(cfg, str(tmp_path))
    gen = yaml.safe_load(open(P.stage_config(cfg, str(tmp_path))))
    gen['steps'] = ['gmm', 'cmd', 'imf', 'velocities']                                       # fast subset; the mock grid is covered by test_cli
    assert gen['defaults']['cmd']['ext_law'] == 'fixed' and gen['defaults']['cmd']['dust_distance_corr'] is False
    assert gen['defaults']['cmd']['photsys'] == 'gaiaEDR3'                                     # the registered set-up: EDR3 passbands for both releases
    gen['defaults']['cmd'] = dict(ebv_mode='fixed', ebv=0.15, allow_network=False, photsys='gaiaEDR3', ext_law='fixed', dust_distance_corr=False)
    gen['defaults']['velocities'] = dict(n_boot=50)
    gen['output_dir'] = str(tmp_path / 'run')
    for c in gen['clusters']:
        c['cmd']['metallicity'] = 0.05
        c['cmd']['age'] = CLUSTER_AGE                                                        # inside the mock grid box
        c['csv'] = str(tmp_path / 'phase6' / c['csv'])
    cp = tmp_path / 'cfg.yaml'
    cp.write_text(yaml.safe_dump(gen))
    assert cli.run(str(cp), argv=['python', '-m', 'starnest', 'run', 'cfg.yaml']) == 0
    s = pd.read_csv(tmp_path / 'run' / 'summary.csv').set_index('cluster')
    assert set(s.index) == {'SYN__DR3', 'SYN__DR4'} and (s['status'] == 'ok').all()
    man = {c['name']: c for c in json.load(open(tmp_path / 'run' / 'run_manifest.json'))['clusters']}
    assert man['SYN__DR3']['release']['release'] == 'DR3' and man['SYN__DR4']['release']['release'] == 'DR4'
    assert man['SYN__DR4']['release']['parallax_correction'] == 'per_star_bias' and man['SYN__DR3']['release']['parallax_correction'] == 'none'
    for n in s.index:
        sc = json.load(open(tmp_path / 'run' / n / 'result.json'))['scalars']
        assert sc['gmm_fit']['k'] >= 1 and sc['gmm_fit']['n_fit'] > 50                         # K exposed for the comparison
    G = _load_gate(str(tmp_path / 'run'))
    row = G.gate_one(str(tmp_path / 'run'), 'SYN')                                             # same mass interval for both releases
    assert row['m_lo_common'] == max(row['m_lo_dr4'], row['m_lo_dr3']) and (row['gate_pass'] is None or row['gate_pass'] in (True, False))
    assert G.discover(str(tmp_path / 'run')) == ['SYN']
    C = _load('phase6_compare')
    runs = C.build_runs(str(tmp_path / 'run'))
    pair = C.build_pairs(runs, str(tmp_path / 'run')).iloc[0]
    assert pair['overlap'] > 0.8 and abs(pair['d_plx_DR3'] - pair['d_plx_DR4']) < 0.03 * pair['d_plx_DR4']      # same stars, DR4 bias undone, DR3 zp removed


def test_upload_limit_env_var():
    """STARNEST_MAX_UPLOAD_MB raises the in-process upload limit (default stays 50 for the public app)."""
    import subprocess
    import sys
    code = 'import starnest.api as a; print(a.MAX_UPLOAD_MB)'
    run = lambda e: subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=e, check=True).stdout.strip()
    base = {k: v for k, v in os.environ.items() if k != 'STARNEST_MAX_UPLOAD_MB'}
    assert run(base) == '50'
    assert run({**base, 'STARNEST_MAX_UPLOAD_MB': '500'}) == '500'


def test_compare_failure_summary_lists_every_noninformational_failure(tmp_path):
    """The gate line counts d_plx rows only; failure_summary must also list sigma_1D / Gamma / d_iso failures and skip informational rows."""
    C = _load('phase6_compare')
    vd = pd.DataFrame([
        dict(cluster='A', check='GATE d_plx', pull=0.5, limit=1.0, passed=True, informational=False),
        dict(cluster='A', check='sigma_1D DR3 vs DR4', pull=2.04, limit=1.0, passed=False, informational=False),
        dict(cluster='B', check='GATE d_plx', pull=2.8, limit=1.0, passed=False, informational=False),
        dict(cluster='B', check='member overlap 0.20 >= 0.5 (informational)', pull=np.nan, limit=0.5, passed=False, informational=True),
        dict(cluster='C', check='Gamma DR3 vs DR4 [pegged at IMF bound -> invalid]', pull=np.nan, limit=1.0, passed=None, informational=False)])
    failed, notcomp = C.failure_summary(vd)
    assert failed == {'A': ['sigma_1D DR3 vs DR4'], 'B': ['GATE d_plx']}
    assert notcomp == {'C': ['Gamma DR3 vs DR4 [pegged at IMF bound -> invalid]']}


def test_validity_guard_marks_field_population_invalid_without_touching_other_clusters(tmp_path):
    """sigma_1D ~21 km/s (Ruprecht147 first run) must turn the cluster INVALID: other rows -> not computable, one FAIL row added; a sane cluster is unchanged."""
    C = _load('phase6_compare')
    ids = np.arange(100)
    d = _fake_dir(tmp_path, [('OK__DR3', 'DR3', 100, 2.917, 340.0, -0.6, 2, ids), ('OK__DR4', 'DR4', 100, 2.934, 341.0, -0.7, 2, ids),
                             ('FIELD__DR3', 'DR3', 100, 2.917, 340.0, -0.6, 2, ids), ('FIELD__DR4', 'DR4', 100, 2.934, 341.0, -0.7, 2, ids)])
    runs = C.build_runs(d)
    runs.loc[runs.cluster == 'FIELD', 'sigma_1D'] = 21.0
    vd = pd.DataFrame(C.verdicts(C.build_pairs(runs, d), runs))
    f = vd[vd.cluster == 'FIELD']
    nonin = f[~f.informational.astype(bool)]
    assert nonin.loc[nonin.check.str.startswith('VALIDITY'), 'passed'].iloc[0] is False or not bool(nonin.loc[nonin.check.str.startswith('VALIDITY'), 'passed'].iloc[0])
    others = nonin[~nonin.check.str.startswith('VALIDITY')]
    assert others['passed'].isna().all() and others['check'].str.startswith('[INVALID cluster]').all()
    ok = vd[(vd.cluster == 'OK') & vd.check.str.startswith('GATE')]
    assert bool(ok['passed'].iloc[0]) is True and not vd[vd.cluster == 'OK']['check'].str.contains('INVALID').any()
    failed, notcomp = C.failure_summary(vd)
    assert 'FIELD' in failed and any(c.startswith('VALIDITY') for c in failed['FIELD']) and 'OK' not in failed


def test_dust_diag_config_is_subset_free_av_and_separate_output(tmp_path):
    D = _load('phase6_dust_diag')
    cfg = dict(output_dir='X', steps=['gmm', 'cmd', 'imf', 'isofit'], defaults=dict(isofit=dict(dust_source='sfd'), cmd=dict(ebv_mode='center')),
               clusters=[dict(name='A__DR3'), dict(name='A__DR4'), dict(name='B__DR3')])
    out = D.make_diag_config(cfg, ['A'], str(tmp_path / 'diag'))
    assert [r['name'] for r in out['clusters']] == ['A__DR3', 'A__DR4']
    assert out['defaults']['isofit'] == dict(dust_source='free') and out['defaults']['cmd'] == dict(ebv_mode='center')
    assert out['steps'] == ['gmm', 'cmd', 'isofit'] and out['output_dir'] == str(tmp_path / 'diag')
    assert cfg['defaults']['isofit']['dust_source'] == 'sfd' and cfg['output_dir'] == 'X'            # the gate config object is not mutated


def test_dust_fixed_config_pins_ebv_per_cluster_and_summary_reads_both_runs(tmp_path):
    D = _load('phase6_dust_diag')
    cfg = dict(output_dir='X', steps=['gmm'], defaults=dict(isofit=dict(dust_source='sfd'), cmd=dict(ebv_mode='center')),
               clusters=[dict(name='A__DR3', cmd=dict(age=8.0)), dict(name='A__DR4', cmd=dict(age=8.0)), dict(name='B__DR3', cmd=dict(age=9.0))])
    out = D.make_fixed_config(cfg, ['A'], 'o', dict(A=0.27))
    assert [r['cmd'] for r in out['clusters']] == [dict(age=8.0, ebv_mode='fixed', ebv=0.27)] * 2
    assert out['steps'] == ['gmm', 'cmd', 'imf'] and 'isofit' not in out['defaults'] and cfg['clusters'][0]['cmd'] == dict(age=8.0)
    for tag, ebv, gam, mg in (('g', 1.8, 2.0, -2.0), ('f', 0.27, 1.0, 1.0)):
        (tmp_path / tag / 'A__DR3').mkdir(parents=True)
        pd.DataFrame({'cluster': ['A__DR3'], 'E(B-V)': [ebv], 'Gamma': [gam], 'sigma_Gamma': [0.1]}).to_csv(tmp_path / tag / 'summary.csv', index=False)
        pd.DataFrame({'M_G_corr': [mg, mg]}).to_csv(tmp_path / tag / 'A__DR3' / 'extinction_corrected.csv', index=False)
    r = D.summarize_fixed(str(tmp_path / 'g'), str(tmp_path / 'f')).iloc[0]
    assert r['dGamma'] == -1.0 and r['dMG_median'] == 3.0 and r['EBV_fixed'] == 0.27


def test_age_scan_config_grid_names_and_summary(tmp_path):
    S = _load('phase6_age_scan')
    cfg = dict(output_dir='X', steps=['gmm'], defaults=dict(isofit=dict(dust_source='sfd')),
               clusters=[dict(name='Haffner14__DR3', cmd=dict(age=8.6, metallicity=0.22)), dict(name='Haffner14__DR4', cmd=dict(age=8.6, metallicity=0.22)),
                         dict(name='Other__DR3', cmd=dict(age=9.0))])
    out = S.make_scan_config(cfg, 'Haffner14', [8.5, 8.7], [0.0, 0.22], 'o')
    names = [r['name'] for r in out['clusters']]
    assert len(names) == 8 and 'Haffner14_a8.5_m0__DR3' in names and 'Haffner14_a8.7_m0.22__DR4' in names and not any('Other' in n for n in names)
    r = next(r for r in out['clusters'] if r['name'] == 'Haffner14_a8.7_m0__DR4')
    assert r['cmd'] == dict(age=8.7, metallicity=0.0) and out['defaults']['isofit'] == dict(dust_source='free') and cfg['clusters'][0]['cmd']['age'] == 8.6
    for n, av, bic in (('Haffner14_a8.5_m0__DR3', 2.0, 100.0), ('Haffner14_a8.7_m0__DR3', 1.5, 90.0)):
        (tmp_path / n).mkdir()
        json.dump(dict(scalars=dict(isofit=dict(A_V=av, A_V_err=0.03, d_pc=3800.0, f_bin=0.3, loglike=-40.0, bic=bic, converged=True))), open(tmp_path / n / 'result.json', 'w'))
    pd.DataFrame({'cluster': ['Haffner14_a8.5_m0__DR3', 'Haffner14_a8.7_m0__DR3']}).to_csv(tmp_path / 'summary.csv', index=False)
    df = S.summarize_scan(str(tmp_path))
    assert list(df['logAge']) == [8.5, 8.7] and list(df['BIC']) == [100.0, 90.0] and set(df['mh']) == {0.0}


def test_age_scan_paths_with_tag_never_collide_with_default():
    S = _load('phase6_age_scan')
    assert S.paths('')[1] == S.SCAN_OUT and S.paths('_ext')[1] == S.SCAN_OUT + '_ext'
    assert S.paths('_ext')[0].endswith('config.age_scan_ext.yaml') and S.paths('_ext')[2] == 'phase6_age_scan_ext.csv' and S.paths('')[2] == S.OUT_CSV


def test_shared_plx_deltas_use_the_right_sign_and_bins():
    P = _load('phase6_shared_plx')
    n = 60
    ids = np.arange(1000, 1000 + n)
    G = np.linspace(12, 18, n)
    m3, m4 = pd.DataFrame({'Source': ids, 'Gmag': G}), pd.DataFrame({'Source': ids[5:], 'Gmag': G[5:]})
    zpt, bias, true = -0.040, -0.050, 0.30
    raw3 = pd.DataFrame({'source_id': ids, 'parallax': true + zpt, 'zpt': zpt})
    raw4 = pd.DataFrame({'source_id': ids, 'parallax': true + bias, 'tentative_parallax_bias': bias})
    d = P.shared_table(m3, m4, raw3, raw4)
    assert len(d) == n - 5                                                        # only shared stars
    assert np.allclose(d['delta_zpt'], 0.0) and np.allclose(d['delta_none'], zpt - bias)       # both calibrations recover `true`; raw values differ by zpt - bias
    assert np.allclose(d['delta_global'], zpt + 0.017)                           # global ZP -0.017 leaves zpt + 0.017 of this star's calibration
    s = P.summarize(d, 'X', 3)
    assert list(s['subset']) == ['all', 'G bin 0', 'G bin 1', 'G bin 2'] and s['n'].iloc[0] == n - 5 and abs(s['delta_zpt'].iloc[0]) < 1e-12


def test_compare_flags_pegged_fbin_informational_only(tmp_path):
    C = _load('phase6_compare')
    ids = np.arange(80)
    d = _fake_dir(tmp_path, [('F__DR3', 'DR3', 80, 2.917, 340.0, -0.6, 2, ids), ('F__DR4', 'DR4', 80, 2.934, 341.0, -0.6, 2, ids)])
    base = pd.DataFrame(C.verdicts(C.build_pairs(C.build_runs(d), d), C.build_runs(d)))
    assert not base['check'].str.contains('f_bin pegged').any()                                   # no f_bin in the files: silent
    rj = tmp_path / 'out' / 'F__DR3' / 'result.json'
    r = json.load(open(rj)); r['scalars']['isofit']['f_bin'] = 1.0; json.dump(r, open(rj, 'w'))
    runs = C.build_runs(d)
    vd = pd.DataFrame(C.verdicts(C.build_pairs(runs, d), runs))
    fb = vd[vd['check'].str.contains('f_bin pegged')]
    assert len(fb) == 1 and bool(fb['informational'].iloc[0]) is True and 'DR3' in fb['check'].iloc[0]
    key = lambda v: v[~v['check'].str.contains('f_bin pegged')][['cluster', 'check', 'passed']].astype(str).reset_index(drop=True)
    pd.testing.assert_frame_equal(key(vd), key(base))                                          # every other verdict identical


def test_mh_rerun_config_sets_metallicity_per_cluster_and_is_separate(tmp_path):
    M = _load('phase6_mh_rerun')
    cfg = dict(output_dir='X', steps=['gmm', 'cmd', 'imf', 'velocities', 'dynamics', 'isofit'], defaults=dict(cmd=dict(ebv_mode='center')),
               clusters=[dict(name='A__DR3', cmd=dict(age=8.0, metallicity=0.0)), dict(name='A__DR4', cmd=dict(age=8.0, metallicity=0.0)),
                         dict(name='B__DR3', cmd=dict(age=9.0, metallicity=0.0))])
    out = M.make_mh_config(cfg, dict(A=0.2), str(tmp_path / 'mh'))
    assert [r['name'] for r in out['clusters']] == ['A__DR3', 'A__DR4']
    assert [r['cmd'] for r in out['clusters']] == [dict(age=8.0, metallicity=0.2)] * 2
    assert out['steps'] == ['gmm', 'cmd', 'imf', 'binaries', 'isofit'] and 'velocities' not in out['steps'] and out['output_dir'] == str(tmp_path / 'mh')
    assert cfg['clusters'][0]['cmd']['metallicity'] == 0.0 and cfg['output_dir'] == 'X'           # the gate config object is not mutated
    assert set(M.MH_NOTION) == {'Haffner14', 'NGC2910', 'Ruprecht147', 'UPK545', 'Melotte111', 'UBC52'}
    assert abs(M.MH_NOTION['UBC52'] - 0.014) < 1e-9 and set(M.MH_PROVENANCE) == {'Melotte111', 'UBC52'}     # the two non-[M/H] cells stay labelled
    with pytest.raises(SystemExit):
        M.make_mh_config(cfg, dict(Z=0.1), 'o')


def test_mh_rerun_summary_reads_both_runs_and_checks_members(tmp_path):
    M = _load('phase6_mh_rerun')
    rng = np.random.default_rng(1)
    gate_cfg = dict(clusters=[dict(name=f'A__{r}', cmd=dict(metallicity=0.0)) for r in ('DR3', 'DR4')])
    mh_cfg = dict(clusters=[dict(name=f'A__{r}', cmd=dict(metallicity=0.2)) for r in ('DR3', 'DR4')])
    for tag, d_iso, gam, n in (('g', 300.0, -1.0, 50), ('m', 310.0, -1.2, 50)):
        names = ['A__DR3', 'A__DR4']
        (tmp_path / tag).mkdir()
        pd.DataFrame({'cluster': names, 'E(B-V)': [0.1, 0.1], 'Gamma': [gam, gam], 'sigma_Gamma': [0.1, 0.1]}).to_csv(tmp_path / tag / 'summary.csv', index=False)
        for nm in names:
            (tmp_path / tag / nm).mkdir()
            pd.DataFrame({'Plx': 3.33 + 0.02 * rng.standard_normal(n)}).to_csv(tmp_path / tag / nm / 'members.csv', index=False)
            pd.DataFrame({'M_G_corr': [1.0, 2.0]}).to_csv(tmp_path / tag / nm / 'extinction_corrected.csv', index=False)
            json.dump(dict(scalars=dict(isofit=dict(d_pc=d_iso, DM_err=0.05, A_V=0.3, f_bin=0.4), imf_fit=dict(g_lim=18.0))), open(tmp_path / tag / nm / 'result.json', 'w'))
    rows, pairs = M.summarize(str(tmp_path / 'g'), str(tmp_path / 'm'), gate_cfg, mh_cfg)
    r = rows[rows.release == 'DR4'].iloc[0]
    assert r['mh_gate'] == 0.0 and r['mh_new'] == 0.2 and r['d_d_iso'] == pytest.approx(10.0) and r['d_Gamma'] == pytest.approx(-0.2) and bool(r['members_unchanged'])
    assert np.isfinite(r['pull_diso_dplx_mh']) and len(pairs) == 1 and abs(pairs.iloc[0]['pull_Gamma_mh']) < 1e-9


def test_compare_flags_pegged_av_informational_only_and_constants_match_the_package(tmp_path):
    C, M = _load('phase6_compare'), _load('phase6_mh_rerun')
    from starnest import extinction_isochrone as E
    assert C.AV_BOUNDS == E.AV_BOUNDS == M.AV_BOUNDS and C.AV_PEG_TOL == E.AV_PEG_TOL == M.AV_PEG_TOL          # kit constants cannot drift from the fit
    ids = np.arange(80)
    d = _fake_dir(tmp_path, [('F__DR3', 'DR3', 80, 2.917, 340.0, -0.6, 2, ids), ('F__DR4', 'DR4', 80, 2.934, 341.0, -0.6, 2, ids)])

    def verdict_with(av3, av4):
        for nm, av in (('F__DR3', av3), ('F__DR4', av4)):
            rj = tmp_path / 'out' / nm / 'result.json'
            r = json.load(open(rj)); r['scalars']['isofit']['A_V'] = av; json.dump(r, open(rj, 'w'))
        runs = C.build_runs(d)
        return pd.DataFrame(C.verdicts(C.build_pairs(runs, d), runs))
    base = verdict_with(1.5, 1.5)
    assert not base['check'].str.contains('A_V pegged').any()                                      # inside the bounds: silent
    vd = verdict_with(1.5, 4.997)                                                                    # NGC 2910 DR4 in the real re-run
    row = vd[vd['check'].str.contains('A_V pegged')]
    assert len(row) == 1 and 'upper' in row['check'].iloc[0] and 'DR4' in row['check'].iloc[0] and bool(row['informational'].iloc[0]) is True
    assert vd[vd['check'].str.contains('A_V pegged')]['passed'].isna().all()
    vd2 = verdict_with(0.0, 1.5)                                                                     # Melotte 111 in the real re-run
    assert 'lower' in vd2[vd2['check'].str.contains('A_V pegged')]['check'].iloc[0]
    key = lambda v: v[~v['check'].str.contains('A_V pegged')][['cluster', 'check', 'passed']].astype(str).reset_index(drop=True)
    pd.testing.assert_frame_equal(key(vd), key(base))                                                # every other verdict identical
