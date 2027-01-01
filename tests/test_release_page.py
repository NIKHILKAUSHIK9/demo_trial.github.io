"""The page side of DR3 / DR4 handling (assets/js/release.js) and the two additive back-end fields.
TERMINOLOGY: alias = Gaia Archive column name mapped to the internal VizieR-style name; parity = the browser mirror (release.js) must agree with
starnest/gaia_release.py and starnest/gmm.py; harness = release.js run inside node's vm with stub window/document.
WORKFLOW: (1) static wiring (mount id, script order, Streamlit inliner, app.js hooks); (2) parity of the alias map, DR4-only columns and cut presets;
(3) behaviour of prepare(): detection, aliasing, per-star bias, forced-release refusal, row-cap warning, DR3 untouched; (4) back end: health flags,
drop_unreliable / keep_unvetted overrides reach the cuts."""
# ===================== GLOBAL CONFIGURATION =====================
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
N_CL, N_FLD = 150, 400
# =================================================================
import pytest
from fastapi.testclient import TestClient

import starnest.api as main
from starnest import gaia_release as R
from starnest import gmm as G
from test_methods import gaia_like
from test_release import csv_bytes, to_dr4

JS = os.path.join(ROOT, 'assets/js/release.js')
HARNESS = r"""
const vm = require('vm'), fs = require('fs');
const code = fs.readFileSync(process.argv[1], 'utf8');
const els = {};
const sel = { 'rel-release': process.argv[3] || 'auto', 'rel-plxcorr': process.argv[4] || 'auto' };
const ctx = { window: {}, document: { readyState: 'complete', getElementById: (id) => (id in sel ? { value: sel[id] } : null), addEventListener() {} } };
ctx.window.window = ctx.window; vm.createContext(ctx); vm.runInContext(code, ctx);
const rows = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const out = ctx.window.StarnestRelease.prepare(rows, 'x.csv');
console.log(JSON.stringify({ rows: out.rows.slice(0, 3), info: out.info, error: out.error, cfg: ctx.window.StarnestRelease.CFG }));
"""


def _prep(rows, release='auto', corr='auto', tmp=None):
    p = os.path.join(tmp, 'rows.json')
    with open(p, 'w') as f:
        json.dump(rows, f)
    r = subprocess.run(['node', '-e', HARNESS, JS, p, release, corr], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.fixture(scope='module')
def dr3():
    return gaia_like(N_CL, N_FLD)


@pytest.fixture(scope='module')
def dr4(dr3):
    return to_dr4(dr3)


def _rows(df, n=5):
    return json.loads(df.head(n).to_json(orient='records'))


# ----------------------------- (1) wiring -----------------------------
def test_wiring_mount_order_inliner_hooks():
    html = open(os.path.join(ROOT, 'index.html'), encoding='utf-8').read()
    assert html.count('id="panel-release"') == 1
    assert html.index('assets/js/app.js') < html.index('assets/js/panels.js') < html.index('assets/js/release.js') < html.index('assets/js/footer.js')
    assert '"release"' in open(os.path.join(ROOT, 'streamlit_app/streamlit_app.py'), encoding='utf-8').read()
    app = open(os.path.join(ROOT, 'assets/js/app.js'), encoding='utf-8').read()
    for hook in ('StarnestRelease.prepare', 'StarnestRelease.addFormFields', 'StarnestRelease.showError', 'starnestQualityParams', 'StarnestRelease.gRange', 'params.drop_unreliable'):
        assert hook in app, hook
    assert subprocess.run(['node', '--check', JS], capture_output=True).returncode == 0


# ----------------------------- (2) parity -----------------------------
def test_alias_map_dr4_columns_and_presets_match_python(tmp_path, dr4):
    cfg = _prep(_rows(dr4), tmp=str(tmp_path))['cfg']
    assert cfg['ARCHIVE_TO_INTERNAL'] == R.ARCHIVE_TO_INTERNAL
    assert cfg['DR4_ONLY'] == list(R.DR4_ONLY) and cfg['BOOL_COLUMNS'] == list(R.BOOL_COLUMNS)
    assert cfg['EPOCH'] == R.EPOCH and cfg['BIAS_COLUMN'] == R.BIAS_COLUMN and cfg['ROW_CAPS'] == list(R.ROW_CAPS)
    for rel in ('DR3', 'DR4'):
        q, c = G.QUALITY_BY_RELEASE[rel], cfg['PRESETS'][rel]
        assert (c['ruwe'], c['nper'], c['dropUnreliable'], c['keepUnvetted']) == (q['RUWE_MAX'], q['NPER_MIN'], q['DROP_UNRELIABLE'], q['KEEP_UNVETTED'])
    assert cfg['G_AXIS_MAX']['DR4'] == G.G_BINS_BY_RELEASE['DR4'][1] and cfg['G_AXIS_MAX']['DR3'] == G.G_BINS_BY_RELEASE['DR3'][1]


# ----------------------------- (3) prepare() -----------------------------
def test_dr4_file_is_aliased_and_parallax_corrected(tmp_path, dr4):
    out = _prep(_rows(dr4), tmp=str(tmp_path))
    r0, info = out['rows'][0], out['info']
    assert out['error'] is None and info['release'] == 'DR4' and info['epoch'] == 2017.5 and info['correction'] == 'per_star_bias'
    assert 'parallax' not in r0 and r0['RUWE'] == pytest.approx(dr4['ruwe'].iloc[0])
    assert r0['Plx_raw'] == pytest.approx(dr4['parallax'].iloc[0])
    assert r0['Plx'] == pytest.approx(dr4['parallax'].iloc[0] - dr4['tentative_parallax_bias'].iloc[0])      # parallax - bias
    assert r0['unreliable_astrometry'] in (0, 1) and info['biasMedian'] == pytest.approx(-0.055)


def test_plx_correction_none_leaves_parallax(tmp_path, dr4):
    out = _prep(_rows(dr4), corr='none', tmp=str(tmp_path))
    assert out['info']['correction'] == 'none' and out['rows'][0]['Plx'] == pytest.approx(dr4['parallax'].iloc[0])


def test_saved_dr4_table_is_dr4_and_not_corrected_twice(tmp_path, dr4):
    saved, _ = R.load_gaia_csv(csv_bytes(dr4))                                    # what gaia_file.py writes: internal names + the DR4 columns
    for corr, col in (('auto', 'Plx'), ('none', 'Plx_raw')):
        out = _prep(_rows(saved), corr=corr, tmp=str(tmp_path))
        assert out['error'] is None and (out['info']['schema'], out['info']['release']) == ('vizier', 'DR4')
        assert out['rows'][0]['Plx'] == pytest.approx(saved[col].iloc[0])
        assert out['info']['correction'] == ('per_star_bias' if corr == 'auto' else 'none')
    assert 'DR4-only' in _prep(_rows(saved), release='DR3', tmp=str(tmp_path))['error']
    assert _prep(_rows(saved), release='DR4', tmp=str(tmp_path))['error'] is None


def test_dr3_file_is_untouched(tmp_path, dr3):
    rows = _rows(dr3)
    out = _prep(rows, tmp=str(tmp_path))
    assert out['info']['release'] == 'DR3' and out['info']['epoch'] == 2016.0 and out['info']['correction'] == 'none'
    assert out['rows'][:3] == rows[:3] and out['info']['warnings'] == []


def test_forced_release_mismatch_is_refused_both_ways(tmp_path, dr3, dr4):
    e = _prep(_rows(dr4), release='DR3', tmp=str(tmp_path))['error']
    assert e and 'DR3' in e and 'DR4-only' in e
    e = _prep(_rows(dr3), release='DR4', tmp=str(tmp_path))['error']
    assert e and 'VizieR' in e


def test_dr4_without_bias_column_warns_and_row_cap_warns(tmp_path, dr4):
    d = dr4.drop(columns=['tentative_parallax_bias'])
    out = _prep(_rows(d), tmp=str(tmp_path))
    assert out['info']['correction'] == 'none' and any('tentative_parallax_bias' in w for w in out['info']['warnings'])
    rows = _rows(dr4, 1000)
    rows = (rows * 2)[:1000]
    assert any('row limit' in w for w in _prep(rows, tmp=str(tmp_path))['info']['warnings'])


# ----------------------------- (4) back end -----------------------------
@pytest.fixture()
def client():
    main._SESSIONS.clear()
    return TestClient(main.app)


def _find(o, key):
    if isinstance(o, dict):
        if key in o:
            return o[key]
        for v in o.values():
            r = _find(v, key)
            if r is not None:
                return r
    return None


def test_health_advertises_release_features(client):
    h = client.get('/api/health').json()
    assert h['status'] == 'ok' and h['releases'] == ['DR3', 'DR4'] and 'dr4_cut_controls' in h['features']


def test_drop_unreliable_and_keep_unvetted_overrides_reach_the_cuts(client, dr4):
    client.post('/api/upload-raw', files={'file': ('d4.csv', csv_bytes(dr4), 'text/csv')})
    base = dict(filename='d4.csv', distance_lit=325, half_width=150)
    a = client.post('/api/run-gmm', json=base).json()
    q = _find(a, 'quality_used')
    assert q['DROP_UNRELIABLE'] is True and q['KEEP_UNVETTED'] is True              # release preset by default
    b = client.post('/api/run-gmm', json=dict(base, drop_unreliable=False, keep_unvetted=False)).json()
    q = _find(b, 'quality_used')
    assert q['DROP_UNRELIABLE'] is False and q['KEEP_UNVETTED'] is False
    n_a, n_b = _find(a, 'n_clean'), _find(b, 'n_clean')
    if n_a is not None and n_b is not None:
        assert n_b > n_a                                                            # unreliable stars (10 % of the file) stay in
