"""Single-file scripts of standalone/: up to date, free of StarNest imports, and with the same results as the web app.
TERMINOLOGY: alone = run with Python's isolated mode from an empty folder with the import of starnest blocked.
WORKFLOW: 1) generated files = files in the folder; 2) synthetic cluster through the web routes and through the copied files; 3) compare every number; 4) plain use with a small own table."""
# ===================== GLOBAL CONFIGURATION =====================
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST, HALF_WIDTH, AGE, MH, EBV = 340.0, 150.0, 7.65, 0.05, 0.15
TOL = 1e-6                                          # relative difference allowed
RUNNER = "import sys, runpy; sys.modules['starnest'] = None; sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')"
# =================================================================
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import build_standalone as BS
from starnest import api
from starnest import build_grid as BG
from starnest import extinction_isochrone as EXT
from test_methods import gaia_like

FILES = [f'{s}.py' for s in BS.STEPS]


def _read(p):
    with open(p, encoding='utf-8') as f:
        return f.read()


@pytest.mark.skipif(sys.version_info < (3, 12), reason='the build tool needs Python 3.12')
def test_files_are_up_to_date():
    mods = {m: BS.Module(m) for m in list(BS.ORDER) + [f'steps.{s}' for s in BS.STEPS]}
    stale = [s for s in BS.STEPS if BS.build(s, mods) != _read(os.path.join(BS.OUT, f'{s}.py'))]
    assert not stale, f'run python tools/build_standalone.py (out of date: {stale})'


@pytest.mark.parametrize('f', FILES)
def test_file_stands_alone(f):
    t = _read(os.path.join(BS.OUT, f))
    assert not re.search(r'^\s*(from\s+(\.|starnest)|import\s+starnest)', t, re.M)
    assert t.index('RUN SETTINGS (change these)') < t.index(': METHOD SETTINGS') < t.index('\ndef ')           # settings first
    assert 'TERMINOLOGY' in t and 'WORKFLOW' in t and 'EXAMPLE' in t and 'plt.show' not in t
    assert not re.findall(r'to_csv\((?![^\n]*index=False)', t)


@pytest.fixture(scope='module')
def both(tmp_path_factory):
    """(results of the web routes, folder with the results of the single files)"""
    d = tmp_path_factory.mktemp('alone')
    raw = gaia_like(160, 400)
    raw['BPmag'], raw['RPmag'] = raw['Gmag'] + 0.3 * (raw['Gmag'] - 9) / 2, raw['Gmag'] - 0.3 * (raw['Gmag'] - 9) / 2       # a colour-magnitude sequence
    raw['BP-RP'] = raw['BPmag'] - raw['RPmag']
    raw['Source'], raw['RV'] = np.arange(len(raw)), np.where(np.arange(len(raw)) < 6, 12.0, np.nan)
    raw.to_csv(d / 'SYN_1_raw.csv', index=False)
    iso0 = BG.mock_isochrone(AGE, MH)
    iso0.to_csv(d / 'iso.csv', index=False)
    mp = pytest.MonkeyPatch()
    mp.setattr(EXT, 'get_parsec', lambda la, mh, av=0.0, *a, **k: dict(iso=iso0 if av < 5e-4 else api.LAW.redden(iso0, av, 'gaiaEDR3', 'cmd'), raw=b'', params={}, info=dict(source='cmd', service='mock', ssl_verified=True)))
    c, m, H = TestClient(api.app), 'members_latest.csv', {'X-Session-Id': 'e' * 32}

    def post(e, **b):
        r = c.post('/api' + e, json=b, headers=H)
        assert r.status_code == 200, (e, r.text)
        return r.json()
    with open(d / 'SYN_1_raw.csv', 'rb') as f:
        assert c.post('/api/upload-raw', files={'file': ('SYN_1_raw.csv', f)}, headers=H).status_code == 200
    w = dict(gmm=post('/run-gmm', filename='SYN_1_raw.csv', distance_lit=DIST, half_width=HALF_WIDTH), cmd=post('/compute-cmd', members_filename=m, age=AGE, metallicity=MH, ebv_mode='fixed', ebv=EBV),
             imf=post('/compute-imf', filename=m, log_age=AGE)['imf'], binaries=post('/compute-binaries', filename=m), vel=post('/compute-velocities', filename=m), dyn=post('/compute-dynamics', filename=m, orbit=False),
             fit=post('/fit-isochrone-likelihood', filename=m))
    st = api._SESSIONS['e' * 32]['s']
    w['members'], w['stars'] = st['members'].copy(), st['analysis']['df'].copy()
    mp.undo()
    (d / 'codes').mkdir()
    for f in FILES:                                                                       # only the files themselves are copied
        shutil.copy(os.path.join(BS.OUT, f), d / 'codes' / f)
    o, env = d / 'out', {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}

    def alone(step, *a):
        r = subprocess.run([sys.executable, '-I', '-c', RUNNER, str(d / 'codes' / f'{step}.py'), *map(str, a), '--out', str(o)], capture_output=True, text=True, cwd=d, env=env)
        assert r.returncode == 0, (step, r.stderr[-800:])
        return r.stdout
    s, nofig = o / 'SYN_1_stars.csv', ('--formats', 'none')
    w['text'] = {k: alone(k, *a) for k, a in (
        ('gaia_file', [d / 'SYN_1_raw.csv']), ('membership', [d / 'SYN_1_raw.csv', '--distance', DIST, '--half-width', HALF_WIDTH, *nofig]), ('extinction', [o / 'SYN_1_members.csv', '--ebv', EBV]),
        ('isochrone_cmd', [o / 'SYN_1_members.csv', '--age', AGE, '--mh', MH, '--ebv', EBV, '--isochrone', d / 'iso.csv', '--formats', 'pdf', 'eps']), ('isochrone_fit', [s]), ('mass_function', [s, '--journal', 'apj']),
        ('binaries_total_mass', [s]), ('kinematics', [s, *nofig]), ('dynamics', [s, '--no-orbit', *nofig]))}
    w['alone'], w['dir'] = alone, d
    return w, o


def _summary(o, step):
    t = pd.read_csv(o / f'SYN_1_{step}_summary.csv', dtype=dict(value=str))
    return dict(zip(t['quantity'], t['value']))


def _same(a, b):
    assert float(a) == pytest.approx(float(b), rel=TOL, abs=1e-9)


def test_membership_and_masses_equal_the_web_app(both):
    w, o = both
    m, s, x = pd.read_csv(o / 'SYN_1_members.csv'), pd.read_csv(o / 'SYN_1_stars.csv'), _summary(o, 'membership')
    assert set(m['Source']) == set(w['members']['Source']) and len(m) == int(x['members']) > 100
    assert np.allclose(m['PMemb'], w['members']['PMemb'], atol=1e-9)
    assert list(s['Star_Type']) == list(w['stars']['Star_Type']) and np.allclose(s['MC_Mass'], w['stars']['MC_Mass']) and np.allclose(s['M_G_corr'], w['stars']['M_G_corr'])
    e = _summary(o, 'extinction')
    _same(e['A_V'], w['cmd']['meta']['A_V_mean']); _same(e['DM'], w['cmd']['meta']['DM'])
    assert np.allclose(pd.read_csv(o / 'SYN_1_extinction.csv')['A_G'], w['stars']['A_G'])


def test_fit_mass_function_and_total_mass_equal_the_web_app(both):
    w, o = both
    f, g, b = _summary(o, 'isochrone_fit'), _summary(o, 'mass_function'), _summary(o, 'binaries')
    _same(f['A_V'], w['fit']['A_V']); _same(f['DM'], w['fit']['DM']); _same(f['BIC'], w['fit']['bic'])
    _same(g['Gamma'], w['imf']['slope']); _same(g['Gamma_err'], w['imf']['slope_err']); _same(g['log M limit'], w['imf']['meta']['fit_min_logm'])
    assert ('measured' in w['text']['mass_function']) == (w['imf']['meta']['fit_min_source'] == 'measured')
    _same(b['M_T'], w['binaries']['mass']['M_T']); assert int(b['binaries']) == w['binaries']['n_binary']


def test_motions_and_dynamics_equal_the_web_app(both):
    w, o = both
    k, d, msr = _summary(o, 'kinematics'), _summary(o, 'dynamics'), pd.read_csv(o / 'SYN_1_mass_segregation.csv')
    _same(k['sigma_1D'], w['vel']['sigma_1d_kms']); _same(k['v_out'], w['vel']['v_out_kms']); _same(k['cluster radial velocity'], w['vel']['rv_cluster_kms'])
    assert np.allclose(msr['Lambda'], [r['Lambda'] for r in w['dyn']['msr']])
    _same(d['tidal radius'], w['dyn']['r_t_pc']); _same(d['relaxation time'], w['dyn']['relaxation']['t_relax_myr'])


def test_results_appear_in_the_terminal_and_figures_in_the_folder(both):
    w, o = both
    assert 'members' in w['text']['membership'] and 'Gamma' in w['text']['mass_function'] and 'M_T' in w['text']['binaries_total_mass'] and 'sigma_1D' in w['text']['kinematics']
    for f in ('SYN_1_cmd_isochrone.pdf', 'SYN_1_cmd_isochrone.eps', 'SYN_1_mass_function.pdf'):
        assert (o / f).stat().st_size > 3000
    for f in o.glob('*.csv'):
        assert not pd.read_csv(f, nrows=2).columns.str.startswith('Unnamed').any(), f


def test_one_file_with_an_own_table(both):
    """The mass function of a plain list of masses, without any other step; a wrong input gives one readable line."""
    w, _ = both
    d, rng = w['dir'], np.random.default_rng(1)
    u = rng.uniform(size=400)
    pd.DataFrame({'mass': (0.5 ** -1.35 + u * (8 ** -1.35 - 0.5 ** -1.35)) ** (1 / -1.35)}).to_csv(d / 'my_masses.csv', index=False)     # Salpeter between 0.5 and 8 Msun
    w['alone']('mass_function', d / 'my_masses.csv', '--min-mass', 0.5, '--formats', 'none')
    t = pd.read_csv(d / 'out' / 'my_masses_mass_function_summary.csv', dtype=dict(value=str)).set_index('quantity')['value']
    assert abs(float(t['Gamma']) + 1.35) < 3 * float(t['Gamma_err'])
    r = subprocess.run([sys.executable, '-I', '-c', RUNNER, str(d / 'codes' / 'mass_function.py'), str(d / 'iso.csv'), '--mass-column', 'nothing'], capture_output=True, text=True, cwd=d)
    assert r.returncode and r.stderr.startswith('ERROR: no mass column') and 'Traceback' not in r.stderr
    r = subprocess.run([sys.executable, '-I', '-c', "import sys; sys.modules['requests'] = None; " + RUNNER, str(d / 'codes' / 'isochrone_cmd.py'), str(d / 'out' / 'SYN_1_members.csv'), '--age', '7.65', '--ebv', '0.1'],
                       capture_output=True, text=True, cwd=d, timeout=25)
    assert r.returncode and 'Install the packages named at the top' in r.stderr and 'Traceback' not in r.stderr          # missing package: said at once, no retries
    w['alone']('journal_figure', d / 'out' / 'SYN_1_stars.csv', '--x', 'bp_rp_corr', '--y', 'M_G_corr', '--flip-y', '--group', 'Star_Type', '--journal', 'apj')
    assert (d / 'out' / 'SYN_1_M_G_corr_vs_bp_rp_corr.pdf').is_file()


def test_settings_at_the_top_replace_the_options(both):
    """File name, age and E(B-V) written into RUN SETTINGS: the file then runs without any option."""
    w, o = both
    t = _read(os.path.join(BS.OUT, 'isochrone_cmd.py'))
    top = t[t.index('RUN SETTINGS (change these)'):t.index(': METHOD SETTINGS')]
    for k, v in (('INPUT_FILE', str(o / 'SYN_1_members.csv')), ('LOG_AGE', AGE), ('METALLICITY', MH), ('E_BV', EBV), ('ISOCHRONE_FILE', str(w['dir'] / 'iso.csv')), ('OUT_FOLDER', str(w['dir'] / 'out2')), ('FIGURE_FORMATS', ('tiff',))):
        assert len(re.findall(rf'^{k} = ', top, re.M)) == 1, k                             # every value the user needs stands in the first block
        t = re.sub(rf'^{k} = .*$', lambda m: f'{k} = {v!r}', t, count=1, flags=re.M)
    f = w['dir'] / 'mine.py'
    f.write_text(t, encoding='utf-8')
    r = subprocess.run([sys.executable, '-I', '-c', RUNNER, str(f)], capture_output=True, text=True, cwd=w['dir'])
    assert r.returncode == 0, r.stderr
    a, b = pd.read_csv(w['dir'] / 'out2' / 'SYN_1_stars.csv'), pd.read_csv(o / 'SYN_1_stars.csv')
    assert np.allclose(a['MC_Mass'], b['MC_Mass']) and (w['dir'] / 'out2' / 'SYN_1_cmd_isochrone.tiff').is_file()


def test_usable_from_python_too(both):
    w, _ = both
    code = "import sys; sys.modules['starnest'] = None; sys.path.insert(0, 'codes'); from mass_function import run, star_masses; import pandas as pd\n" \
           "r = run(star_masses(pd.read_csv('my_masses.csv'))[0], 0.5); print(round(r.meta['fit_gamma'], 2))"
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=w['dir'], env={k: v for k, v in os.environ.items() if k != 'PYTHONPATH'})
    assert r.returncode == 0 and -1.7 < float(r.stdout) < -1.0, r.stderr


def _load(name):
    """A single file as a Python module (no import of the package)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f'alone_{name}', os.path.join(BS.OUT, f'{name}.py'))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m                                                            # dataclasses look their module up
    spec.loader.exec_module(m)
    return m


def test_dust_values_from_irsa_in_the_single_file(monkeypatch):
    """The upload to IRSA (a local stand-in here) works in the single file as in the package."""
    from fake_irsa import FakeIrsa
    from test_irsa_table import _members
    X, f = _load('extinction'), FakeIrsa()
    try:
        f.attach(monkeypatch.setattr, X)
        d, m = X.run(_members(), 'irsa')
        f.attach(monkeypatch.setattr, EXT)
        d0, m0 = EXT.apply_extinction(_members(), mode='irsa_table', photsys='gaiaEDR3')
    finally:
        f.close()
    assert len(f.uploads) == 2 and m['mode'] == 'irsa_table' and m['irsa_fallback'] is None
    _same(m['E_BV_mean'], m0['E_BV_mean']); assert np.allclose(d['A_G'], d0['A_G'])


def test_isochrone_download_in_the_single_file(monkeypatch):
    """Form request to CMD, reply page, table: the same path as in the package, with a stand-in for the server."""
    X, sent = _load('isochrone_cmd'), []

    class Rep:
        status_code = 200

        def __init__(self, text, content=b''):
            self.text, self.content = text, content

    def server(method, url, **kw):
        if method == 'POST':
            sent.append(kw.get('data') or kw.get('params'))
            return Rep('<html><a href="../tmp/output123456.dat">output123456.dat</a></html>'), True
        p = sent[-1]
        t = BG._as_cmd_text(BG.mock_isochrone(float(p['isoc_lagelow']), float(p['isoc_metlow']), float(p['extinction_av'])))
        return Rep('', b'# Photometric system: Gaia EDR3 (Vegamags)\n' + t), True
    monkeypatch.setattr(X, '_http', server)
    monkeypatch.setattr(X, 'PARSEC_SOURCE', 'cmd')
    monkeypatch.setattr(X, 'CMD_MIN_INTERVAL_S', 0.0)
    d = gaia_like(60, 0)
    r = X.run(d, AGE, MH, ebv=EBV)
    assert len(sent) == 2 and [float(p['extinction_av']) for p in sent] == [0.0, round(r['meta']['A_V_mean'], 3)]     # dust-free table for the masses, table with dust for the plot
    assert r['meta']['isochrone_source'].startswith('CMD') and r['raw'] and len(r['line']) > 50 and (r['stars']['MC_Mass'] > 0).all()
