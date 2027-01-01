"""Wrong-distance guard, rule wording, colours, phone navigation, coming back after a refresh.
TERMINOLOGY: window = distance +- half width (pc); lost_frac = share of the cluster-like stars outside the window (gmm.window_check);
run_id = label of one /run-gmm reply; GET /session = what the server still holds for this visitor.
WORKFLOW: 1) synthetic cluster at a known distance, right and wrong windows; 2) the same through the API; 3) static checks of the shipped page."""
# ===================== GLOBAL CONFIGURATION =====================
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D_PC = 1000 / 2.94                                  # distance of the synthetic cluster (gaia_like: Plx = 2.94 mas)
GOOD, NEAR_MISS, NARROW = (D_PC, 60.0), (D_PC - 62.0, 60.0), (D_PC, 3.0)      # (distance, half width) in pc: holds it / cuts it / far too narrow
# =================================================================
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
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


def test_good_window_is_silent(clean):
    w = GMM.window_check(clean, GMM.run_gmm(clean, *GOOD, k=2).members, *GOOD)
    assert w['message'] is None and w['lost_frac'] < GMM.WINDOW_LOSS_WARN and w['n_like'] > 100


@pytest.mark.parametrize('win', [NEAR_MISS, NARROW])
def test_window_that_cuts_the_cluster_warns_and_points_to_it(clean, win):
    w = GMM.window_check(clean, GMM.run_gmm(clean, *win, k=2).members, *win)
    assert w['message'] and w['lost_frac'] >= GMM.WINDOW_LOSS_WARN
    assert abs(w['suggest_distance'] - D_PC) < 0.03 * D_PC
    again = GMM.run_gmm(clean, w['suggest_distance'], w['suggest_half_width'], k=2)                   # the suggested window holds the cluster
    assert GMM.window_check(clean, again.members, w['suggest_distance'], w['suggest_half_width'])['message'] is None


def test_too_few_members_gives_no_verdict(clean):
    assert GMM.window_check(clean, clean.head(3), *GOOD)['message'] is None


def _client():
    return TestClient(api.app)


def _upload(c, h, name='a.csv'):
    return c.post('/api/upload-raw', files={'file': (name, gaia_like().to_csv(index=False).encode())}, headers=h).json()


def test_reply_says_which_rule_and_window_were_used():
    c, h = _client(), {'X-Session-Id': 'firstfixes01'}
    fn = _upload(c, h)['filename']
    base = dict(filename=fn, distance_lit=D_PC, half_width=60, k=2)
    a = c.post('/api/run-gmm', json=base, headers=h).json()['stats']
    b = c.post('/api/run-gmm', json=dict(base, cluster_rule='closest_to_literature', lit_pm=[5, -3], lit_plx=2.94), headers=h).json()['stats']
    assert a['cluster_rule'] == 'smallest_det' and b['cluster_rule'] == 'closest_to_literature' and b['lit_pm'] == [5, -3] and b['lit_plx'] == 2.94
    assert a['window']['distance_given'] and a['window']['message'] is None
    d = c.post('/api/run-gmm', json=dict(filename=fn, k=2), headers=h).json()['stats']['window']       # API default kept, but visible in the reply
    assert d['distance'] == 341.0 and d['distance_given'] is False


def test_session_gives_the_run_back_only_to_its_visitor_and_file():
    c, h = _client(), {'X-Session-Id': 'firstfixes02'}
    fn = _upload(c, h)['filename']
    assert c.get('/api/session', params={'filename': fn}, headers=h).json()['run'] is None             # uploaded, not run yet
    run = c.post('/api/run-gmm', json=dict(filename=fn, distance_lit=D_PC, half_width=60, k=2), headers=h).json()
    s = c.get('/api/session', params={'filename': fn}, headers=h).json()
    assert s['run'] == run and s['upload']['filename'] == fn
    assert c.get('/api/session', params={'filename': fn}, headers={'X-Session-Id': 'firstfixes03'}).json() == dict(upload=None, run=None)
    other = _upload(c, h, 'b.csv')['filename']
    assert c.get('/api/session', params={'filename': other}, headers=h).json()['run'] is None


def test_page_has_no_default_distance_and_one_colour_per_group():
    page, js = _read('index.html'), _read('assets', 'js', 'app.js')
    tag = re.search(r'<input id="input-distance"[^>]*>', page).group(0)
    assert 'value=""' in tag and 'required' in tag
    assert "field: '#3b82f6'" in js and "'#ef4444'" not in js                       # red = red giant only, never field stars or "member"
    assert 'smallest det' not in page                                                # the rule is written by renderGMMRule, not fixed in the page


def test_phone_layout_and_restore_are_shipped():
    css, js = _read('assets', 'css', 'styles.css'), _read('assets', 'js', 'app.js')
    assert re.search(r'@media \(max-width: 639px\) \{\s*#navbar > div \{ flex-direction: column', css)
    assert 'setTimeout(restorePage, 0)' in js and "'pagehide', savePageState" in js


def test_automatic_refresh_leaves_the_apply_button_alone():
    js = _read('assets', 'js', 'app.js')
    assert len(re.findall(r"if \(userClick\) setButtonLoading\('btn-apply-extinction'", js)) == js.count("setButtonLoading('btn-apply-extinction'") == 2
