"""Half width calculated from the file (box left empty / half_width_mode='auto').
TERMINOLOGY: half width = how far (pc) from the typed distance a star may lie and still be searched; sigma = larger of the robust scatter and the median error of
the member parallaxes; pass 1 = first GMM used only to measure sigma; far cluster = parallax only a few sigma from zero.
WORKFLOW: 1) the rule on known numbers; 2) the two-pass calculation on a synthetic cluster; 3) API and defaults; 4) the page and the in-browser engine use the same rule."""
# ===================== GLOBAL CONFIGURATION =====================
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P0, E0 = 2.0, 0.04                    # mas: parallax and median error of the hand-calculated example (500 pc)
D_PC = 1000 / 2.94                    # synthetic cluster of gaia_like
# =================================================================
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from starnest import api  # noqa: E402
from starnest import gmm as GMM  # noqa: E402
from test_methods import gaia_like  # noqa: E402


def _read(*p):
    with open(os.path.join(ROOT, *p), encoding='utf-8') as f:
        return f.read()


@pytest.fixture(scope='module')
def clean():
    return GMM.apply_quality_cuts(gaia_like(), GMM.quality_for('DR3'))


def test_rule_by_hand():
    r = GMM.half_width_rule([P0] * 9, [E0] * 9, 500.0, nsig=5)               # no scatter -> the error decides: edges 1.8 and 2.2 mas = 555.6 and 454.5 pc
    assert r['uses'] == 'error' and r['far_pc'] == pytest.approx(1000 / 1.8) and r['near_pc'] == pytest.approx(1000 / 2.2)
    assert r['half_width'] == 60.0                                          # 55.6 -> next 10 pc
    x = P0 + 0.1 * np.array([-2, -1, -1, 0, 0, 0, 1, 1, 2])                 # MAD 0.1 -> scatter 0.148 > error
    assert GMM.half_width_rule(x, [E0] * 9, 500.0)['uses'] == 'scatter'


def test_wrong_typed_distance_widens_the_window():
    a, b = (GMM.half_width_rule([P0] * 9, [E0] * 9, d)['half_width'] for d in (500.0, 450.0))
    assert b == a + 50                                                       # the farthest edge is measured from the TYPED distance


def test_far_cluster_keeps_a_finite_window():
    r = GMM.half_width_rule([0.2] * 9, [0.05] * 9, 5000.0)                   # 5 sigma = 0.25 mas > parallax
    assert np.isfinite(r['half_width']) and r['far_pc'] == pytest.approx(1000 / (0.2 * (1 - GMM.HALF_WIDTH_MAX_FRAC)))


@pytest.mark.parametrize('f', [0.85, 0.92, 1.0, 1.08, 1.2])
def test_auto_window_holds_the_cluster_even_if_the_distance_is_a_bit_off(clean, f):
    d = f * D_PC
    a = GMM.auto_half_width(clean, d, k=2)
    assert a['basis'] == 'members' and a['n_pass1'] > 100
    m = GMM.run_gmm(clean, d, a['half_width'], k=2).members
    assert GMM.window_check(clean, m, d, a['half_width'])['lost_frac'] < 0.02 and len(m) > 140


def test_a_cluster_far_from_the_typed_distance_is_reported(clean):
    for d, hw in ((20000.0, None), (1.3 * D_PC, 200.0)):                     # calculated and typed windows that hold a cluster which is not at the typed distance
        hw = hw or GMM.auto_half_width(clean, d, k=2)['half_width']
        w = GMM.window_check(clean, GMM.run_gmm(clean, d, hw, k=2).members, d, hw)
        assert 'you typed' in w['message'] and abs(w['suggest_distance'] - D_PC) < 0.03 * D_PC
    assert GMM.window_check(clean, GMM.run_gmm(clean, D_PC, 200.0, k=2).members, D_PC, 200.0)['message'] is None


def test_empty_window_says_where_the_stars_are(clean):
    with pytest.raises(ValueError, match=r'Only 0 stars in distance window \(9000 .* Most stars of this file lie between \d+ and \d+ pc'):
        GMM.run_gmm(clean, 9000.0, 10.0)


def test_api_auto_typed_and_default():
    c, h = TestClient(api.app), {'X-Session-Id': 'autohalfw01'}
    fn = c.post('/api/upload-raw', files={'file': ('a.csv', gaia_like().to_csv(index=False).encode())}, headers=h).json()['filename']
    post = lambda **k: c.post('/api/run-gmm', json=dict(filename=fn, k=2, **k), headers=h)
    a = post(distance_lit=D_PC, half_width_mode='auto').json()['stats']
    assert a['window']['half_width_source'] == 'calculated' and a['window']['half_width'] == a['window']['auto']['half_width'] == a['methods']['half_width']
    t = post(distance_lit=D_PC, half_width=a['window']['half_width']).json()['stats']                  # typing the calculated number gives the same run
    assert t['window']['half_width_source'] == 'typed' and t['window']['auto'] is None and t['members'] == a['members']
    assert post().json()['stats']['window'] ['half_width_source'] == 'default'                          # API default (341 +- 195.5) unchanged
    r = post(half_width_mode='auto')
    assert r.status_code == 400 and 'distance' in r.json()['detail']


def test_page_leaves_the_box_empty_and_says_what_was_used():
    page, js = _read('index.html'), _read('assets', 'js', 'app.js')
    tag = re.search(r'<input id="input-half-width"[^>]*>', page).group(0)
    assert 'value=""' in tag and 'placeholder="auto"' in tag and 'id="gmm-window-used"' in page
    assert "half_width_mode: 'auto'" in js and 'renderWindowUsed(stats);' in js
    for name in ('HALF_WIDTH_NSIG', 'HALF_WIDTH_MAX_FRAC', 'HALF_WIDTH_N_NEAR', 'HALF_WIDTH_PASS1_NSIG', 'HALF_WIDTH_PASS1_FRAC', 'NOT_COMPACT_RATIO', 'NOT_COMPACT_PC', 'WINDOW_LOSS_WARN', 'WINDOW_CONTROLS', 'WINDOW_CONTROL_SHIFT'):                    # same numbers in both engines
        assert float(re.search(name + r' = ([0-9.]+)', js).group(1)) == getattr(GMM, name)


@pytest.mark.skipif(shutil.which('node') is None, reason='node not installed')
def test_browser_engine_gives_the_same_half_width(clean):
    js = _read('assets', 'js', 'app.js')
    med = js[js.index('    function medianOf(arr) {'):]
    med = med[:med.index('\n    }\n') + 7]
    rule = js[js.index('    const HALF_WIDTH_NSIG'):js.index('    // Same steps as gmm.auto_half_width')]
    m = GMM.run_gmm(clean, D_PC, 60.0, k=2).members
    x, e = m['Plx'].tolist(), m['e_Plx'].tolist()
    out = subprocess.run(['node', '-e', f'{med}{rule}console.log(JSON.stringify(halfWidthRuleJS({json.dumps(x)},{json.dumps(e)},{D_PC})))'], capture_output=True, text=True, check=True)
    a, b = json.loads(out.stdout), GMM.half_width_rule(x, e, D_PC)
    assert a['half_width'] == b['half_width'] and a['sigma_plx'] == pytest.approx(b['sigma_plx']) and a['uses'] == b['uses']


@pytest.mark.skipif(shutil.which('node') is None, reason='node not installed')
@pytest.mark.parametrize('d,hw', [(D_PC, 60.0), (D_PC - 62.0, 60.0), (1.3 * D_PC, 200.0)])
def test_browser_engine_gives_the_same_window_check(clean, d, hw):
    js = _read('assets', 'js', 'app.js')
    med = js[js.index('    function medianOf(arr) {'):]
    med = med[:med.index('\n    }\n') + 7]
    code = js[js.index('    const HALF_WIDTH_NSIG'):js.index('    async function localBackendEngine(endpoint')]
    m = GMM.run_gmm(clean, d, hw, k=2).members
    cols = ['pmRA', 'e_pmRA', 'pmDE', 'e_pmDE', 'Plx', 'e_Plx']
    out = subprocess.run(['node', '-e', f'{med}{code}console.log(JSON.stringify(windowCheckJS({clean[cols].to_json(orient="records", double_precision=15)},{m[cols].to_json(orient="records", double_precision=15)},{d},{hw},0)))'],
                         capture_output=True, text=True, check=True)
    a, b = json.loads(out.stdout), GMM.window_check(clean, m, d, hw)
    assert a['n_like'] == b['n_like'] and a['lost_frac'] == pytest.approx(b['lost_frac'], abs=1e-4) and a['n_field'] == pytest.approx(b['n_field'], abs=0.06)
    assert (a['suggest_distance'], a['suggest_half_width']) == (b['suggest_distance'], b['suggest_half_width']) and bool(a['message']) == bool(b['message'])


def test_field_stars_in_a_rich_field_do_not_raise_the_alarm(clean):
    rng = np.random.default_rng(3)
    n = 4000                                                                 # field with the proper motions of the cluster region and parallaxes all over the place
    far = clean.sample(n, replace=True, random_state=1).assign(pmRA=rng.uniform(3, 7, n), pmDE=rng.uniform(-5, -1, n), Plx=rng.uniform(1.0, 5.0, n), e_Plx=0.15)
    rich = GMM.pd.concat([clean, far], ignore_index=True)
    m = clean[(clean.pmRA.sub(5).abs() < 0.4) & (clean.pmDE.add(3).abs() < 0.4) & (clean.Plx.sub(2.94).abs() < 0.15)]
    w = GMM.window_check(rich, m, D_PC, 60.0)
    assert w['n_field'] > 10 and w['lost_frac'] < GMM.WINDOW_LOSS_WARN and w['message'] is None


def test_field_stars_taken_for_members_are_reported(clean):
    m = clean[clean.pmRA.abs().between(0, 3)]                                 # a loose bunch at all distances
    w = GMM.window_check(clean, m, D_PC, 5000.0)
    assert 'not one compact group' in w['message'] and w['suggest_distance'] is None
    assert not GMM.half_width_rule(m.Plx, m.e_Plx, D_PC)['compact']
