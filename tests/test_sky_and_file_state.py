"""Geometry on a wide or high field, direction of the cluster orbit, and results of one file that must not leak into another.
TERMINOLOGY: common motion = every star has the same velocity in space, so nothing expands or rotates inside the cluster; line of sight = direction from the Sun to the cluster;
replaced file = a new file uploaded under a name that is already in use.
WORKFLOW: 1) stars with one space velocity on a wide field -> residual motion 0 after the correction; 2) orbit direction against the line of sight, with centred positions;
3) two files in one session; 4) a file replaced by another one of the same name."""
# ===================== GLOBAL CONFIGURATION =====================
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AGE, MH, EBV, DIST, HALF_WIDTH = 7.65, 0.05, 0.15, 340.0, 150.0
VELOCITY = (-25.0, 12.0, 30.0)                      # km/s: east, north, away from the Sun (at the cluster centre)
MEMBERS = 'members_latest.csv'
# =================================================================
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from starnest import api
from starnest import build_grid as BG
from starnest import dynamics as D
from starnest import extinction_isochrone as EXT
from starnest import gmm as G
from starnest import kinematics as K
from test_methods import gaia_like


def _axes(ra, dec):
    """Unit vectors (east, north, away) at every position, one row per star."""
    a, d = np.radians(ra), np.radians(dec)
    z = np.zeros_like(a)
    return (np.stack([-np.sin(a), np.cos(a), z], -1), np.stack([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)], -1),
            np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], -1))


def _ring(ra0, dec0, radius, n=12):
    """Stars on a circle of `radius` deg around (ra0, dec0) plus the centre itself (exact spherical offsets)."""
    t = 2 * np.pi * np.arange(n) / n
    e, no, r = (x[0] for x in _axes(np.array([ra0]), np.array([dec0])))
    s = np.radians(radius)
    v = np.cos(s) * r + np.sin(s) * (np.sin(t)[:, None] * e + np.cos(t)[:, None] * no)
    v = np.vstack([r, v])
    return np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360, np.degrees(np.arcsin(v[:, 2]))


@pytest.mark.parametrize('dec0,radius', [(26.0, 9.0), (-69.8, 1.5), (85.0, 2.0)])
def test_offsets_are_right_on_a_wide_or_high_field(dec0, radius):
    """Melotte 111 is 9 deg wide; near a pole a degree of right ascension is short. d(RA) cos(dec0) was 2 % off for Melotte 111 and 11 % at declination 85."""
    ra, dec = _ring(140.0, dec0, radius)
    tx, ty = K.tangent_offsets(ra, dec)
    e, n, away = _axes(ra, dec)
    ce, cn, _ = _axes(np.array([np.median(ra)]), np.array([np.median(dec)]))
    assert tx == pytest.approx(away @ ce[0], abs=1e-12) and ty == pytest.approx(away @ cn[0], abs=1e-12)


@pytest.mark.parametrize('dec0,radius', [(26.0, 9.0), (-69.8, 1.5), (60.0, 5.0)])
def test_common_motion_leaves_no_residual_on_a_wide_field(dec0, radius):
    ra, dec = _ring(185.0, dec0, radius)
    e0, n0, r0 = (x[0] for x in _axes(ra[:1], dec[:1]))
    V = VELOCITY[0] * e0 + VELOCITY[1] * n0 + VELOCITY[2] * r0
    e, n, _ = _axes(ra, dec)
    plx = 1000.0 / np.linspace(84, 90, len(ra))
    c_ra, c_de, _, _ = K.perspective_correction(ra, dec, e @ V * plx / K.PM_TO_KMS, n @ V * plx / K.PM_TO_KMS, plx, VELOCITY[2])
    v = np.column_stack([c_ra, c_de]) * (K.PM_TO_KMS / plx)[:, None]
    assert np.abs(v - v[0]).max() < 0.02                              # km/s; the first-order formula left up to 0.4 km/s here


def test_orbit_check_uses_the_direction_from_the_sun():
    """The positions arrive centred on the cluster, so the line of sight cannot be read from them (it came out as a random direction)."""
    pytest.importorskip('galpy')
    rng = np.random.default_rng(1)
    ra, dec, plx = 130 + rng.normal(0, 1, 60), -58 + rng.normal(0, .5, 60), 1000 / (340 + rng.normal(0, 4, 60))
    out = {c: D.orbit_tail_check(130., -58., 1000 / 340, -8.7, 2.7, 15., K.kin3d(ra, dec, plx, np.full(60, .02), centre=c)['P']) for c in (True, False)}
    los = K.ICRS_TO_GAL @ _axes(np.array([130.]), np.array([-58.]))[2][0]
    true = np.degrees(np.arccos(abs(los @ out[True]['orbit_tangent'])))
    for o in out.values():
        assert o['los_angle_deg'] == pytest.approx(true, abs=0.5)
    assert out[True]['angle_deg'] == pytest.approx(out[False]['angle_deg'])


def test_orbit_starts_at_the_present_position():
    """galpy attaches the starting point to the first time value: integrated from -50 to +50 Myr in one go, 'today' was 10 kpc away and the direction 82 deg off."""
    pytest.importorskip('galpy')
    d = 340.0
    o = D.orbit_tail_check(130., -58., 1000 / d, -8.7, 2.7, 15., np.random.default_rng(0).normal(size=(30, 3)))
    mid = len(o['t_myr']) // 2
    here = K.ICRS_TO_GAL @ _axes(np.array([130.]), np.array([-58.]))[2][0] * d
    assert o['t_myr'][mid] == 0 and np.linalg.norm(o['orbit_path_pc'][mid] - here) < 1.0             # pc
    k, a, e = K.PM_TO_KMS / (1000 / d), *(x[0] for x in _axes(np.array([130.]), np.array([-58.]))[:2])
    v = K.ICRS_TO_GAL @ (-8.7 * k * a + 2.7 * k * e + 15. * here_icrs()) + np.array([11.1, 12.24 + D.V0_KMS, 7.25])      # space velocity + motion of the Sun (Schoenrich et al. 2010)
    assert np.degrees(np.arccos(v @ o['orbit_tangent'] / np.linalg.norm(v))) < 1.0


def here_icrs():
    return _axes(np.array([130.]), np.array([-58.]))[2][0]


@pytest.fixture(scope='module')
def web():
    """(post, upload, raw table): web routes with a stand-in isochrone; every test uses its own session."""
    iso0 = BG.mock_isochrone(AGE, MH)
    mp = pytest.MonkeyPatch()
    mp.setattr(EXT, 'get_parsec', lambda la, mh, av=0.0, *a, **k: dict(iso=iso0 if av < 5e-4 else api.LAW.redden(iso0, av, 'gaiaEDR3', 'cmd'), raw=b'', params={}, info=dict(source='cmd', service='mock', ssl_verified=True)))
    np.random.seed(0)
    raw = gaia_like(160, 400)
    raw['BPmag'], raw['RPmag'] = raw['Gmag'] + 0.3 * (raw['Gmag'] - 9) / 2, raw['Gmag'] - 0.3 * (raw['Gmag'] - 9) / 2
    raw['BP-RP'] = raw['BPmag'] - raw['RPmag']
    c = TestClient(api.app)

    def post(sid, e, code=200, **b):
        r = c.post('/api' + e, json=b, headers={'X-Session-Id': sid * 8})
        assert r.status_code == code, (e, r.text[:300])
        return r.json()

    def upload(sid, name, df):
        r = c.post('/api/upload-raw', files={'file': (name, df.to_csv(index=False).encode())}, headers={'X-Session-Id': sid * 8})
        assert r.status_code == 200, r.text
        return c.get('/api/session', params=dict(filename=name), headers={'X-Session-Id': sid * 8}).json()
    yield post, upload, raw
    mp.undo()


def _cluster(post, upload, sid, raw):
    upload(sid, 'A.csv', raw)
    post(sid, '/run-gmm', filename='A.csv', distance_lit=DIST, half_width=HALF_WIDTH)
    post(sid, '/compute-cmd', members_filename=MEMBERS, age=AGE, metallicity=MH, ebv_mode='fixed', ebv=EBV)
    return post(sid, '/compute-binaries', filename=MEMBERS, n_mc=5, n_synth=2000)['mass']['M_T']


def test_mass_and_dispersion_of_one_file_are_not_used_for_another(web):
    post, upload, raw = web
    m_t = _cluster(post, upload, 'a', raw)
    assert post('a', '/compute-velocities', filename=MEMBERS, n_boot=20)['mass_msun'] == pytest.approx(m_t)          # same file: used
    assert post('a', '/compute-dynamics', filename=MEMBERS, n_random=5, orbit=False)['mass_msun'] == pytest.approx(m_t)
    other = raw[:40].copy()
    other['pmRA'] += np.random.default_rng(3).normal(0, 1.5, 40)
    upload('a', 'B.csv', other); upload('b', 'B.csv', other)
    here, alone = (post(s, '/compute-dynamics', filename='B.csv', n_random=5, orbit=False) for s in 'ab')
    assert here['mass_msun'] == pytest.approx(alone['mass_msun']) and here['mass_source'] == alone['mass_source']
    assert here['relaxation']['t_relax_myr'] == pytest.approx(alone['relaxation']['t_relax_myr'])
    assert 'age_myr' not in here['relaxation']                                                      # the age belongs to the other file too
    assert post('a', '/compute-velocities', filename='B.csv', n_boot=20).get('mass_msun') is None


def test_typed_mass_also_sets_the_number_of_stars(web):
    post, upload, raw = web
    _cluster(post, upload, 'c', raw)
    a, b = (post('c', '/compute-dynamics', filename=MEMBERS, n_random=5, orbit=False, mass=m, sigma_1d=0.5)['relaxation']['n_stars'] for m in (300.0, 900.0))
    assert b == pytest.approx(3 * a, rel=0.05)


def test_replaced_file_drops_the_old_results(web):
    post, upload, raw = web
    upload('d', 'C.csv', raw[:120])
    post('d', '/compute-cmd', members_filename='C.csv', age=AGE, metallicity=MH, ebv_mode='fixed', ebv=EBV)
    assert post('d', '/compute-kinematics', filename='C.csv')['meta']['n_in'] == 120
    upload('d', 'C.csv', raw[:120])                                                                 # the same content again: nothing is lost
    assert api._SESSIONS['d' * 8]['s']['analysis'] is not None
    upload('d', 'C.csv', raw[:50])
    assert post('d', '/compute-kinematics', filename='C.csv')['meta']['n_in'] == 50


def test_refresh_does_not_bring_back_the_run_of_a_replaced_file(web):
    post, upload, raw = web
    upload('e', 'A.csv', raw)
    post('e', '/run-gmm', filename='A.csv', distance_lit=DIST, half_width=HALF_WIDTH)
    assert upload('e', 'A.csv', raw)['run'] is not None
    assert upload('e', 'A.csv', raw[:300])['run'] is None


def test_isochrone_of_another_distance_is_refused(web):
    """Binary masses need the isochrone of the same cluster: a file at twice the distance has another distance modulus."""
    post, upload, raw = web
    _cluster(post, upload, 'f', raw)
    near, far = raw[:60].copy(), raw[:60].copy()
    far['Plx'] = far['Plx'] / 2
    upload('f', 'near.csv', near); upload('f', 'far.csv', far)
    post('f', '/compute-binaries', filename='near.csv', n_mc=3, n_synth=1000)
    assert 'pc' in post('f', '/compute-binaries', 400, filename='far.csv', n_mc=3, n_synth=1000)['detail']


def test_mass_function_heading_follows_the_isochrone_age(web):
    post, upload, raw = web
    _cluster(post, upload, 'g', raw)
    assert post('g', '/compute-imf', filename=MEMBERS, fit_min_logM=-0.5)['imf']['mf_kind'] == 'Present-Day Mass Function'         # log age 7.65 > 7.5


class _Vizier:
    """Stand-in for astroquery: remembers the name asked for and returns the two tables of the catalogue in an awkward order."""
    asked = []

    def __init__(self, **k): pass

    def query_constraints(self, catalog, Name):
        from astropy.table import Table
        _Vizier.asked.append(Name)
        if Name != 'UPK 545':
            return []
        return [Table(dict(Name=[Name], GaiaDR3=[1], pmRA=[99.], pmDE=[99.], Plx=[99.])), Table(dict(Name=[Name], pmRA=[-8.417], pmDE=[2.531], Plx=[2.953], dist50=[334.0]))]


def test_catalogue_lookup_reads_the_cluster_table(monkeypatch):
    """The catalogue also has a table of member stars with the same column names; file-style names (UPK_545) must be found too."""
    pytest.importorskip('astroquery')
    import astroquery.vizier as AV
    monkeypatch.setattr(AV, 'Vizier', _Vizier)
    for name in ('UPK 545', 'UPK_545', ' UPK  545 '):
        out = G.hunt_reffert_prefill(name)
        assert out['distance_pc'] == 334.0 and out['pmRA'] == -8.417 and not out['missing']
    with pytest.raises(RuntimeError, match='another name'):
        G.hunt_reffert_prefill('UBC 171')


@pytest.mark.parametrize('column,route', [('RA_ICRS', '/compute-dynamics'), ('e_pmRA', '/compute-velocities'), ('pmRA', '/compute-kinematics'), ('Plx', '/compute-velocities'), ('BPmag', '/compute-binaries'), ('Gmag', '/compute-imf')])
def test_own_file_without_a_column_gets_a_message_not_a_server_error(web, column, route):
    post, upload, raw = web
    upload('h', 'own.csv', raw[:100].drop(columns=[column]))
    assert column in post('h', route, 400, filename='own.csv')['detail']


def test_own_file_without_proper_motion_errors_still_gives_mass_segregation(web):
    post, upload, raw = web
    upload('i', 'own.csv', raw[:100].drop(columns=['e_pmRA']))
    r = post('i', '/compute-dynamics', filename='own.csv', n_random=5)
    assert r['msr'][0]['Lambda'] > 0 and any('e_pmRA' in n for n in r['notes'])


def test_plain_list_of_masses_is_enough_for_the_mass_function(web):
    post, upload, _ = web
    m = (np.random.default_rng(5).random(400) * (0.5 ** -1.35 - 5 ** -1.35) + 5 ** -1.35) ** (-1 / 1.35)          # Salpeter between 0.5 and 5 Msun
    upload('j', 'masses.csv', pd.DataFrame({'Mass': m}))
    fit = post('j', '/compute-imf', filename='masses.csv', fit_min_logM=float(np.log10(0.5)))['imf']
    assert abs(fit['slope'] + 1.35) < 3 * fit['slope_err']


def test_all_stars_at_one_position_is_no_crash():
    assert D.mass_segregation_ratio(np.zeros((30, 2)), np.arange(30.0), (5,))['Lambda'].isna().all()


def test_batch_run_gives_the_dynamics_of_the_web_page(web, tmp_path):
    """The batch runner used to hand the total mass over as if the user had typed it, which changes the number of stars behind the relaxation time."""
    import json

    from starnest import cli
    post, upload, raw = web
    raw.to_csv(tmp_path / 'A.csv', index=False)
    (tmp_path / 'c.yaml').write_text(f'''
steps: [gmm, cmd, binaries, velocities, dynamics]
clusters:
  - name: A
    csv: A.csv
    gmm: {{distance_lit: {DIST}, half_width: {HALF_WIDTH}}}
    cmd: {{age: {AGE}, metallicity: {MH}, ebv_mode: fixed, ebv: {EBV}}}
    binaries: {{n_mc: 5, n_synth: 2000}}
    velocities: {{n_boot: 20}}
    dynamics: {{n_random: 5, orbit: false}}
''')
    cli.run(str(tmp_path / 'c.yaml'), str(tmp_path / 'out'))
    batch = json.loads((tmp_path / 'out' / 'A' / 'result.json').read_text())['scalars']['dynamics']
    _cluster(post, upload, 'k', raw)
    post('k', '/compute-velocities', filename=MEMBERS, n_boot=20)
    page = post('k', '/compute-dynamics', filename=MEMBERS, n_random=5, orbit=False)
    assert batch['mass_source'] == page['mass_source'] == 'binaries.M_T' and batch['mass_msun'] == pytest.approx(page['mass_msun'])


def test_zero_point_of_the_membership_step_reaches_the_isochrone(web):
    """Two boxes for one quantity: -0.017 mas typed for the membership alone left the isochrone 8 % too far at 4.8 kpc."""
    post, upload, raw = web
    upload('l', 'A.csv', raw)
    post('l', '/run-gmm', filename='A.csv', distance_lit=DIST, half_width=HALF_WIDTH, plx_zp=-0.05)
    kw = dict(members_filename=MEMBERS, age=AGE, metallicity=MH, ebv_mode='fixed', ebv=EBV)
    linked, own = post('l', '/compute-cmd', **kw)['meta'], post('l', '/compute-cmd', plx_zp=0.0, **kw)['meta']
    assert linked['plx_zp'] == -0.05 and own['plx_zp'] == 0.0
    assert 1000 / linked['d_pc'] - 1000 / own['d_pc'] == pytest.approx(0.05)
    with open(os.path.join(ROOT, 'assets', 'js', 'app.js'), encoding='utf-8') as f:
        js = f.read()
    assert "if (Number.isFinite(zpUsed) && !isoZpTyped) document.getElementById('input-iso-plxzp').value = zpUsed;" in js


def test_zero_point_passes_from_one_single_code_to_the_next(tmp_path):
    from starnest.steps import extinction as S
    m = gaia_like(60, 0)
    m['BPmag'], m['RPmag'] = m['Gmag'] + 0.4, m['Gmag'] - 0.4
    m.to_csv(tmp_path / 'X_members.csv', index=False)
    pd.DataFrame(dict(quantity=['plx_zp'], value=['-0.05'])).to_csv(tmp_path / 'X_membership_summary.csv', index=False)
    S.main([str(tmp_path / 'X_members.csv'), '--ebv', '0.1', '--out', str(tmp_path)])
    t = pd.read_csv(tmp_path / 'X_extinction_summary.csv').set_index('quantity')['value']
    assert float(t['plx_zp']) == -0.05


CENTRES = {'Melotte 111': (186.014, 25.652), 'NGC 2910': (142.643, -52.913), 'Haffner 14': (116.182, -28.384), 'Ruprecht 147': (289.087, -16.333), 'UBC 52': (64.728, 52.344), 'UBC 7': (106.786, -37.729),
           'UPK 545': (130.809, -58.629)}                       # Cantat-Gaudin et al. 2020, A&A 640, A1


def test_marked_cluster_centres(tmp_path):
    """Haffner 14 was 0.005 deg off by a typing error, and the UBC 7 position was 1.3 deg away from the cluster; file names with an underscore were not recognised, UBC 77 was taken for UBC 7."""
    import json
    import shutil
    import subprocess
    if not shutil.which('node'):
        pytest.skip('needs node')
    with open(os.path.join(ROOT, 'assets', 'js', 'app.js'), encoding='utf-8') as f:
        js = f.read()
    a = js.index('const CLUSTER_CENTERS')
    names = [n + '.csv' for n in CENTRES] + [n.replace(' ', '_') + '_DR4_raw.csv' for n in CENTRES] + ['UBC77.csv', 'UBC_701.csv', 'UBC 526.csv', 'stars.csv']
    (tmp_path / 't.js').write_text(js[a:js.index('\n', js.index('function catalogueCentre', a))] + f'\nconsole.log(JSON.stringify({json.dumps(names)}.map(catalogueCentre)));')
    out = json.loads(subprocess.run(['node', str(tmp_path / 't.js')], capture_output=True, text=True, check=True).stdout)
    assert [tuple(x) for x in out[:14]] == list(CENTRES.values()) * 2 and out[14:] == [None] * 4
