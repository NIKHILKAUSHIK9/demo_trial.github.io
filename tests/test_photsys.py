"""CMD 3.9 and the Gaia DR4 passbands: the isochrone must be requested in the photometric system of the stars.
TERMINOLOGY: photsys = photometric system key (gaiaEDR3 for DR3 stars, gaiaDR4 for DR4 stars); echo = the system name CMD writes into its own file.
tests/data/cmd39_gaiaDR4_excerpt.dat = header + 4 rows of a real CMD 3.9 answer (29 Dec 2026), trimmed.
WORKFLOW: 1) form values; 2) automatic choice; 3) real DR4 table is parsed; 4) wrong system refused; 5) cache / grid keep the systems apart; 6) API end to end;
7) app.js carries the same table."""
import io
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
import numpy as np
import pytest
from fastapi.testclient import TestClient
import starnest.api as main
import starnest.build_grid as BG
import starnest.extinction_isochrone as E
import starnest.parsec_grid as PG
from test_methods import gaia_like, toy_iso

DR4_FILE = open(os.path.join(ROOT, 'tests', 'data', 'cmd39_gaiaDR4_excerpt.dat'), 'rb').read()
APP_JS = open(os.path.join(ROOT, 'assets', 'js', 'app.js'), encoding='utf-8').read()


def test_form_values_match_the_cmd39_form():
    p3, p4 = E.build_cmd_params(8.0, 0.0), E.build_cmd_params(8.0, 0.0, photsys='gaiaDR4')
    assert p3['photsys_file'] == 'YBC_tab_mag_odfnew/tab_mag_gaiaEDR3.dat'
    assert p4['photsys_file'] == 'tab_mag_odfnew/tab_mag_gaiaDR4.dat'              # no YBC_ prefix: with it CMD answers with an empty page
    assert p3['cmd_version'] == p4['cmd_version'] == '3.9' and E.CMD_URL.endswith('/cmd_3.9')
    with pytest.raises(ValueError, match='photsys'):
        E.build_cmd_params(8.0, 0.0, photsys='gaiaDR2')


@pytest.mark.parametrize('requested, release, cols, key, warned', [
    ('auto', 'DR3', [], 'gaiaEDR3', False), (None, 'DR4', [], 'gaiaDR4', False), ('auto', None, [], 'gaiaEDR3', False),
    ('auto', 'DR3', ['Plx', 'tentative_parallax_bias'], 'gaiaDR4', False),              # StarNest's own DR4 member CSV, uploaded again
    ('auto', 'DR4', ['Gmag_raw'], 'gaiaEDR3', False),                                    # DR4 magnitudes shifted to the DR3 scale
    ('gaiaEDR3', 'DR4', [], 'gaiaEDR3', True), ('gaiaDR4', 'DR3', [], 'gaiaDR4', True), ('gaiaDR4', 'DR4', [], 'gaiaDR4', False)])
def test_resolve_photsys(requested, release, cols, key, warned):
    k, why, warn = E.resolve_photsys(requested, release, cols)
    assert k == key and why and bool(warn) == warned


def test_real_dr4_table_is_parsed_and_echo_checked():
    iso = E.select_iso_columns(E.parse_parsec(DR4_FILE))
    assert len(iso) == 4 and iso['Gmag'].iloc[0] == 13.677 and iso['G_BPmag'].iloc[0] == 16.458 and iso['label'].tolist() == [0, 0, 1, 3]
    E.check_photsys_echo(DR4_FILE, 'gaiaDR4')
    with pytest.raises(E.CMDRequestError, match='Gaia EDR3'):
        E.check_photsys_echo(DR4_FILE, 'gaiaEDR3')


def test_cache_keeps_the_two_systems_apart(monkeypatch):
    asked = []

    def fake(la, mh, av, url=None, photsys=None):
        asked.append(photsys)
        t = toy_iso()
        t['logAge'], t['MH'] = la, mh
        t['Gmag'] += 0.01 * (photsys == 'gaiaDR4')
        head = f"# Photometric system: {E.PHOTSYSTEMS[photsys]['echo']} (x)\n# " + ' '.join(t.columns) + '\n'
        return (head + t.to_csv(sep=' ', index=False, header=False)).encode(), E.build_cmd_params(la, mh, av, photsys), dict(source_url='mock')
    monkeypatch.setattr(E, 'fetch_parsec_raw', fake)
    monkeypatch.setattr(E, 'PARSEC_SOURCE', 'cmd')
    monkeypatch.setattr(E, '_PARSEC_CACHE', {})
    a, b = E.get_parsec(8.0, 0.0), E.get_parsec(8.0, 0.0, photsys='gaiaDR4')
    E.get_parsec(8.0, 0.0, photsys='gaiaDR4')
    assert asked == ['gaiaEDR3', 'gaiaDR4']
    assert np.allclose(b['iso']['Gmag'] - a['iso']['Gmag'], 0.01, atol=2e-6)
    assert b'Gaia DR4 photometry' in b['raw'] and b'Gaia EDR3 = Gaia DR3' in a['raw']


def test_grid_of_one_system_never_serves_the_other(monkeypatch, tmp_path):
    p = str(tmp_path / 'g.parquet')
    monkeypatch.setattr(PG, 'GRID_PATH', p)
    monkeypatch.setattr(PG, 'ALLOW_MOCK', True)
    BG.build(BG.MockFetcher(), p, str(tmp_path / 'c'), check=False, age_lo=8.0, age_hi=8.1, mh_lo=0.0, mh_hi=0.1)
    co = dict(AG_AV=1, ABP_AV=1, ARP_AV=1)
    assert PG.get_parsec_from_grid(8.0, 0.0, 0.0, co)['info']['photsys'] == 'gaiaEDR3'
    with pytest.raises(PG.GridUnavailable, match='not found'):
        PG.get_parsec_from_grid(8.0, 0.0, 0.0, co, photsys='gaiaDR4')
    with pytest.raises(PG.GridUnavailable, match='requested gaiaDR4'):                      # an EDR3 grid renamed to the DR4 path
        PG.get_parsec_from_grid(8.0, 0.0, 0.0, co, path=p, photsys='gaiaDR4')


def test_api_uses_dr4_passbands_for_a_dr4_file(monkeypatch):
    asked = []

    def fake(la, mh, av=0.0, cache_only=False, cmd_url=None, photsys=None):
        asked.append(photsys)
        t = toy_iso(); t['Gmag'] += E.AG_AV * av; t['G_BPmag'] += E.ABP_AV * av; t['G_RPmag'] += E.ARP_AV * av
        return dict(iso=t, raw=b'#mock', params={}, info={}, key=None)
    monkeypatch.setattr(E, 'get_parsec', fake)
    from starnest.gaia_release import ARCHIVE_TO_INTERNAL
    d = gaia_like(180, 500)
    dr4 = d.rename(columns={v: k for k, v in ARCHIVE_TO_INTERNAL.items()})
    dr4['Nper' if 'Nper' in dr4 else 'visibility_periods_used'] = 30
    dr4['tentative_parallax_bias'] = 0.0
    for name, table, want in (('dr3.csv', d, 'gaiaEDR3'), ('dr4.csv', dr4, 'gaiaDR4')):
        c = TestClient(main.app, headers={'X-Session-Id': 'photsys-' + name})
        up = c.post('/api/upload-raw', files={'file': (name, io.BytesIO(table.to_csv(index=False).encode()), 'text/csv')})
        assert up.status_code == 200 and up.json()['release'] == name[:3].upper(), up.text
        assert c.post('/api/run-gmm', json=dict(filename=name, distance_lit=340.0, half_width=150.0)).status_code == 200
        body = dict(members_filename=main.MEMBERS_NAME, age=8.2, metallicity=0.0, ebv_mode='fixed', ebv=0.1)
        asked.clear()
        meta = c.post('/api/compute-cmd', json=body).json()['meta']
        assert set(asked) == {want} and meta['photsys'] == meta['workflow']['parsec']['photsys'] == want and 'passbands' not in meta['note']
        other = 'gaiaDR4' if want == 'gaiaEDR3' else 'gaiaEDR3'
        meta = c.post('/api/compute-cmd', json=dict(body, photsys=other)).json()['meta']
        assert meta['photsys'] == other and 'WARNING' in meta['note']
        assert c.post('/api/compute-cmd', json=dict(body, photsys='gaiaDR2')).status_code == 400


def test_browser_engine_has_the_same_table():
    from starnest.gaia_release import DR4_ONLY
    for k, v in E.PHOTSYSTEMS.items():
        assert re.search(rf"{k}: \{{ file: '{re.escape(v['file'])}', echo: '{v['echo']}'", APP_JS)
    m = re.search(r'DR4_ONLY: (\[.*?\])', APP_JS)
    assert tuple(json.loads(m[1].replace("'", '"'))) == tuple(DR4_ONLY)
    assert f"CMD_URL: '{E.CMD_URL}'" in APP_JS and "body: new URLSearchParams(params)" in APP_JS
