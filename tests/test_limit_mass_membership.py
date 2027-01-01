"""Completeness limit, total mass and membership on sparse or crowded fields.
TERMINOLOGY: G_lim = faintest complete G magnitude; override = fit_min_logM chosen by the user; M_T = total cluster mass (observed + unseen + white dwarfs);
start = one initial guess of the EM fit; spike = a Gaussian collapsed onto < MIN_COMPONENT_STARS stars.
WORKFLOW: 1) a sparse noisy bright bin must neither void nor cut short the completeness walk, a real drop must still stop it;
2) M_T must use the limit the user set for the mass function; 3) the member list must not depend on the row order of the file."""
# ===================== GLOBAL CONFIGURATION =====================
import io, json, os, shutil, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G_STEP = 0.5                                             # mag, bin width of the completeness curve
N_CLUSTER, N_FIELD = 100, 2500                           # synthetic member / field counts of the membership test
LIT_PM, LIT_PLX = (0.4, -10.0), 1.49                     # synthetic cluster centre (mas/yr, mas)
AGE, LOGM_USER = 8.2, -0.10                              # isochrone age ; user-set completeness limit log10(M/Msun)
# =================================================================
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
import starnest.api as main
from starnest import extinction_isochrone as E
from starnest import gmm as G
from test_methods import gaia_like, toy_iso


def _curve(bins):
    """bins = [(faint edge G, n_raw, n_clean), ...] -> completeness_curve of exactly these counts."""
    raw = np.concatenate([np.full(r, g - G_STEP / 2) for g, r, _ in bins])
    cln = np.concatenate([np.full(c, g - G_STEP / 2) for g, _, c in bins])
    return G.completeness_curve(pd.DataFrame({G.COL['gmag']: raw}), pd.DataFrame({G.COL['gmag']: cln}), bins=(6.0, 21.0, G_STEP))


FAINT = [(g, 30, 27) for g in np.arange(12.0, 19.01, G_STEP)] + [(19.5, 60, 5), (20.0, 200, 0)]        # 90 % kept to G = 19, then the quality cuts bite


def test_noisy_first_bright_bin_does_not_void_the_limit():
    """UBC 290: 7 of the 10 brightest stars kept (0.70 +- 0.14) against a threshold of 0.79 -> G_lim was NaN and Gamma +0.39 instead of -1.15."""
    r = _curve([(11.5, 10, 7)] + FAINT)
    assert r['g_lim'] == pytest.approx(19.0)


def test_one_sparse_bin_does_not_cut_the_walk_short():
    """UPK 166: 8 of 13 stars kept at G = 14 ended the walk at 13.5 although every fainter bin down to 19.5 was complete."""
    r = _curve([(11.5, 20, 18)] + [(g, 13, 8) if g == 14.0 else (g, n, c) for g, n, c in FAINT])
    assert r['g_lim'] == pytest.approx(19.0)


def test_a_real_drop_still_stops_the_walk():
    r = _curve([(g, 40, 36) for g in np.arange(12.0, 16.01, G_STEP)] + [(16.5, 40, 16), (17.0, 60, 20), (17.5, 90, 30)])
    assert r['g_lim'] == pytest.approx(16.0)


@pytest.fixture(scope='module')
def api():
    iso0 = toy_iso()
    def fake(logage, mh, av=0.0, cache_only=False, cmd_url=None, photsys=None):
        iso = iso0.copy(); iso['Gmag'] += E.AG_AV * av; iso['G_BPmag'] += E.ABP_AV * av; iso['G_RPmag'] += E.ARP_AV * av
        return dict(iso=iso, raw=b'#mock', params={}, info={'ssl_verified': True, 'source_url': 'mock'}, key=(logage, mh, av, 'mock'))
    mp = pytest.MonkeyPatch(); mp.setattr(E, 'get_parsec', fake)
    c = TestClient(main.app, headers={'X-Session-Id': 'limit-mass-starts'})
    d = gaia_like(180, 500)
    assert c.post('/api/upload-raw', files={'file': ('lms.csv', io.BytesIO(d.to_csv(index=False).encode()), 'text/csv')}).status_code == 200
    assert c.post('/api/run-gmm', json=dict(filename='lms.csv', distance_lit=340.0, half_width=150.0)).status_code == 200
    r = c.post('/api/compute-cmd', json=dict(members_filename=main.MEMBERS_NAME, age=AGE, metallicity=0.0, ebv_mode='fixed', ebv=0.13))
    assert r.status_code == 200, r.text
    yield c
    mp.undo()


def _post(c, ep, **b):
    r = c.post('/api/' + ep, json=dict(filename=main.MEMBERS_NAME, **b))
    assert r.status_code == 200, r.text
    return r.json()


def test_total_mass_uses_the_limit_the_user_set(api):
    """UPK 166: the slope followed the slider, M_T (and with it r_t and t_relax) did not: 1344 instead of 406 Msun."""
    kw = dict(n_mc=4, n_synth=1500)
    base = _post(api, 'compute-binaries', **kw)['mass']
    assert base['fit_min_source'] != 'override'
    imf = _post(api, 'compute-imf', log_age=AGE, fit_min_logM=LOGM_USER)['imf']['meta']
    after = _post(api, 'compute-binaries', **kw)['mass']
    assert after['fit_min_source'] == 'override' and after['m_min'] == pytest.approx(10 ** LOGM_USER) == pytest.approx(imf['mle']['m_min'])
    assert after['M_T'] != pytest.approx(base['M_T'], rel=1e-6)
    _post(api, 'compute-imf', log_age=AGE)                                                       # slider released: measured / default limit again
    assert _post(api, 'compute-binaries', **kw)['mass']['M_T'] == pytest.approx(base['M_T'])
    direct = _post(api, 'compute-binaries', fit_min_logM=LOGM_USER, **kw)['mass']                # API / batch use without an IMF call
    assert direct['M_T'] == pytest.approx(after['M_T'])


def test_changing_the_limit_after_the_mass_step_refreshes_the_mass(api):
    kw = dict(n_mc=4, n_synth=1500)
    _post(api, 'compute-imf', log_age=AGE)
    base = _post(api, 'compute-binaries', **kw)['mass']['M_T']
    _post(api, 'compute-imf', log_age=AGE, fit_min_logM=LOGM_USER)
    m = _post(api, 'compute-dynamics', orbit=False)
    assert m['mass_source'] == 'binaries.M_T' and m['mass_msun'] != pytest.approx(base, rel=1e-6)
    _post(api, 'compute-imf', log_age=AGE)
    assert _post(api, 'compute-dynamics', orbit=False)['mass_msun'] == pytest.approx(base)


def test_unmeasured_or_loose_limit_is_reported(api):
    assert _post(api, 'compute-imf', log_age=AGE, fit_min_logM=-1.5)['imf']['meta']['limit_warning']


def _field_and_cluster(seed):
    r = np.random.default_rng(seed)
    f = np.c_[r.normal(0, 1, N_FIELD) * r.choice([3, 8], N_FIELD) - 1, r.normal(0, 1, N_FIELD) * r.choice([3, 9], N_FIELD) - 4, r.uniform(1.30, 1.70, N_FIELD)]
    c = np.c_[r.normal(LIT_PM[0], 0.12, N_CLUSTER), r.normal(LIT_PM[1], 0.12, N_CLUSTER), r.normal(LIT_PLX, 0.02, N_CLUSTER)]
    d = pd.DataFrame(np.r_[f, c], columns=G.FEATURES)
    d['Source'], d['is_c'] = np.arange(len(d)), np.r_[np.zeros(N_FIELD), np.ones(N_CLUSTER)]
    return d


@pytest.mark.parametrize('rule', ['smallest_det', 'closest_to_literature'])
def test_members_do_not_depend_on_row_order_or_lucky_starts(rule):
    """UPK 66: 69 members in one row order, 481 in another. Five random starts can all miss a tight clump in a dense field."""
    d, kw = _field_and_cluster(3), dict(distance_lit_pc=675, half_width_pc=120, cluster_rule=rule)
    if rule != 'smallest_det':
        kw.update(lit_pm=LIT_PM, lit_plx=LIT_PLX)
    sets = [G.run_gmm(d.sample(frac=1, random_state=s), **kw) for s in (0, 1)]
    ids = [frozenset(r.members['Source']) for r in sets]
    assert ids[0] == ids[1]
    assert 0.95 * N_CLUSTER <= len(ids[0]) <= 1.1 * N_CLUSTER and sets[0].members['is_c'].mean() > 0.95


def test_membership_survives_another_seed():
    d = _field_and_cluster(3)
    n = [len(G.run_gmm(d, 675, 120, random_state=s).members) for s in (1, 2)]
    assert all(0.95 * N_CLUSTER <= k <= 1.1 * N_CLUSTER for k in n), n


def test_a_spike_start_does_not_discard_the_whole_k():
    r = G.run_gmm(_field_and_cluster(3), 675, 120)
    best = next(t for t in r.k_table if t['k'] == r.k)
    assert best['n_starts'] == G.N_INIT + G.N_DENSE_STARTS and 1 <= best['n_valid'] <= best['n_starts']


def test_colab_mode_is_untouched():
    """optimizer='colab' must stay the plain scikit-learn call (it exists to reproduce the original script)."""
    from sklearn.mixture import GaussianMixture
    d = _field_and_cluster(1)
    r = G.run_gmm(d, 675, 120, k=2, optimizer='colab')
    Z = G._standardise(G.distance_window(d, 675, 120)[list(G.FEATURES)])
    g = GaussianMixture(2, covariance_type='full', n_init=G.N_INIT, tol=1e-3, max_iter=100, random_state=G.RANDOM_STATE).fit(Z)
    assert r.bic[2] == pytest.approx(g.bic(Z), rel=1e-12)


@pytest.mark.skipif(shutil.which('node') is None, reason='node not installed')
def test_browser_engine_finds_the_same_cluster():
    """The in-browser fallback engine must reach the same solution from its own random stream."""
    js = open(os.path.join(ROOT, 'assets', 'js', 'app.js'), encoding='utf-8').read()
    code = js[js.index('    function det3x3'):js.index('    // ---- 3-D cluster map')]
    d = _field_and_cluster(3).sample(frac=1, random_state=0).reset_index(drop=True)
    w = G.distance_window(d, 675, 120)
    Z = G._standardise(w[list(G.FEATURES)]).to_numpy()
    run = (code + f'const X={json.dumps(Z.round(8).tolist())};const c=gmmDenseCores(X);let b=null;'
           'for(let k=2;k<=6;k++){const m=fitFullGMM3D(X,k,GMM_N_INIT,GMM_MAX_ITER,GMM_TOL,GMM_REG,c);if(Number.isFinite(m.bic)&&(!b||m.bic<b.bic))b=m;}'
           'console.log(JSON.stringify({k:b.K,m:b.probs.map((p,i)=>p>=0.5?i:-1).filter(i=>i>=0),c}))')
    with tempfile.NamedTemporaryFile('w', suffix='.js', delete=False) as f:
        f.write(run)
    try:
        out = json.loads(subprocess.run(['node', f.name], capture_output=True, text=True, check=True).stdout)
    finally:
        os.unlink(f.name)
    py = G.run_gmm(d, 675, 120)
    a, b = set(w.index[out['m']]), set(py.members.index)
    assert len(a & b) / len(a | b) > 0.97
    assert [set(c) for c in out['c']] == [set(c.tolist()) for c in G._dense_cores(Z)]            # same clumps in both engines
