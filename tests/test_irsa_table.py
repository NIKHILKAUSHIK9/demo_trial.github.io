"""E(B-V) mode 'irsa_table': member table -> IRSA upload form -> one E(B-V) per star -> average, which the user can change."""
import io
import os
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fake_irsa import FakeIrsa, sfd, table_text  # noqa: E402
from test_methods import gaia_like, toy_iso  # noqa: E402

from starnest import api as main  # noqa: E402
from starnest import ext_law as LAW  # noqa: E402
from starnest import extinction_isochrone as E  # noqa: E402
from starnest.gaia_release import ARCHIVE_TO_INTERNAL  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'irsa_dust_table.tbl')


@pytest.fixture
def irsa(monkeypatch):
    f = FakeIrsa(); f.attach(monkeypatch.setattr, E)
    monkeypatch.setattr(E, '_irsa_ebv_value', lambda ra, dec: (_ for _ in ()).throw(RuntimeError('centre service must not be called')))
    yield f
    f.close()


def _members(n=12):
    r = np.random.default_rng(4)
    return pd.DataFrame(dict(RA_ICRS=289.0 + r.normal(0, .5, n), DE_ICRS=-16.0 + r.normal(0, .5, n), Plx=3.3, e_Plx=0.03, Gmag=np.linspace(9, 17, n),
                             BPmag=np.linspace(9.3, 18, n), RPmag=np.linspace(8.5, 16, n)))


def test_real_reply_is_read(monkeypatch):
    """Table text returned by IRSA itself on 2026-12-29 for six Ruprecht 147 stars (Gaia DR4 positions)."""
    text = open(DATA, encoding='utf-8').read()
    ra, dec = np.array([289.20732, 289.54814, 288.46135, 289.52235, 289.50704, 288.88677]), np.array([-16.64951, -16.48739, -15.37169, -16.77899, -15.83230, -16.34427])

    class R:
        def __init__(self, t): self.text = t
        def raise_for_status(self): pass
    page = '<a href="https://irsa.ipac.caltech.edu:443/workspace/TMP_ESvBuF_2732310/DUST/TBL_UPLOAD/extinction.tbl">Download table</a>'
    calls = []
    monkeypatch.setattr(E, '_http', lambda m, u, **k: (calls.append((m, u)) or R(page if m == 'POST' else text), True))
    t = E._irsa_table_upload(ra, dec)
    assert calls == [('POST', 'https://irsa.ipac.caltech.edu/cgi-bin/bgTools/nph-bgExec'),
                     ('GET', 'https://irsa.ipac.caltech.edu/workspace/TMP_ESvBuF_2732310/DUST/TBL_UPLOAD/extinction.tbl')]
    assert list(t.columns) == list(E.IRSA_TABLE_KEYS) and t['mean_E_B_V_SFD'].tolist() == [0.1042, 0.1171, 0.1568, 0.1094, 0.1474, 0.1248]
    np.testing.assert_allclose(t['mean_E_B_V_SandF'] / t['mean_E_B_V_SFD'], 0.86, atol=0.002)             # two calibrations of one map


def test_result_link_must_stay_on_irsa():
    with pytest.raises(E.CMDRequestError):
        E._irsa_table_link('<a href="https://example.com/x/extinction.tbl">')


def test_average_of_the_stars_is_used_and_columns_are_added(irsa):
    m = _members()
    d, meta = E.apply_extinction(m, 'irsa_table')
    want = sfd(m['RA_ICRS'].round(5), m['DE_ICRS'].round(5))
    np.testing.assert_allclose(d['mean_E_B_V_SFD'], want, atol=6e-5)
    assert meta['E_BV_mean'] == pytest.approx(want.mean(), abs=1e-4) and d['E_BV'].nunique() == 1 and meta['E_BV_map'] == meta['E_BV_mean']
    assert meta['E_BV_map_min'] < meta['E_BV_map_max'] and meta['E_BV_map_n'] == len(m) and meta['dust_corrected'] is False
    assert irsa.fields == E.IRSA_TABLE_FORM and len(irsa.uploads) == 1 and irsa.polls == 1               # one upload, one look at the status page
    E.apply_extinction(m, 'irsa_table', cache_only=True)                                                  # same stars again: no request
    E.apply_extinction(pd.concat([m, _members(13).iloc[12:]]), 'irsa_table')
    assert len(irsa.uploads) == 2 and set(irsa.cookies) == {None}                                         # no shared IRSA session


def test_edited_value_replaces_the_average_but_the_average_is_kept(irsa):
    m = _members()
    d, meta = E.apply_extinction(m, 'irsa_table', ebv_override=0.05, distance_corr=True)
    assert set(d['E_BV']) == {0.05} and meta['E_BV_edited'] and meta['dust_corrected'] is False
    assert meta['E_BV_map'] == pytest.approx(d['mean_E_B_V_SFD'].mean(), abs=1e-6)


def test_dust_scaling_is_optional(irsa):
    a, b = E.apply_extinction(_members(), 'irsa_table')[1], E.apply_extinction(_members(), 'irsa_table', distance_corr=True)[1]
    assert E.DUST_DISTANCE_CORR is False and a['dust_factor'] == 1 and b['E_BV_mean'] == pytest.approx(a['E_BV_mean'] * b['dust_factor']) == pytest.approx(a['E_BV_scaled'])


def test_stars_without_position_do_not_break_the_upload(irsa):
    m = _members(); m.loc[3, 'RA_ICRS'] = np.nan
    t, info = E.irsa_star_table(m)
    assert t.loc[3].isna().all() and t.drop(3).notna().all().all() and len(irsa.uploads[0]) == 11 and info['n_failed'] == 1


@pytest.mark.parametrize('kw', [dict(refuse=True), dict(mangle=lambda p: p[::-1]), dict(mangle=lambda p: p[:-1])])
def test_wrong_reply_falls_back_to_the_centre_value(monkeypatch, kw):
    f = FakeIrsa(**kw); f.attach(monkeypatch.setattr, E)
    monkeypatch.setattr(E, '_irsa_ebv_value', lambda ra, dec: 0.33)
    d, meta = E.apply_extinction(_members(), 'irsa_table')
    f.close()
    assert meta['E_BV_mean'] == pytest.approx(0.33) and 'upload failed' in meta['irsa_fallback'] and 'mean_E_B_V_SFD' not in d
    assert E.apply_extinction(_members(), 'irsa_table', cache_only=True)[1]['E_BV_mean'] == pytest.approx(0.33)      # later refreshes keep working


@pytest.mark.parametrize('release', ['DR3', 'DR4'])
def test_app_flow_for_both_releases(irsa, monkeypatch, release):
    """raw CSV -> GMM -> member table to IRSA -> average -> curve -> edited value -> CSV with the new columns."""
    got = {}

    def parsec(la, mh, av=0.0, cache_only=False, cmd_url=None, photsys=None):
        if cache_only and (round(av, 3), photsys) not in got:
            raise E.NetworkNotAllowed('x')
        got[(round(av, 3), photsys)] = 1
        return dict(iso=LAW.redden(toy_iso(), av, photsys, 'cmd'), raw=b'#x', params={}, info={}, key=None)
    monkeypatch.setattr(E, 'get_parsec', parsec)
    raw = gaia_like(150, 400)
    raw['RA_ICRS'] += 289.0 - raw['RA_ICRS'].median(); raw['DE_ICRS'] += -16.0 - raw['DE_ICRS'].median()
    if release == 'DR4':
        raw = raw.rename(columns={v: k for k, v in ARCHIVE_TO_INTERNAL.items()}); raw['visibility_periods_used'] = 30; raw['tentative_parallax_bias'] = 0.0
    main._SESSIONS.clear(); c = TestClient(main.app)
    assert c.post('/api/upload-raw', files={'file': ('x.csv', io.BytesIO(raw.to_csv(index=False).encode()), 'text/csv')}).json()['release'] == release
    assert c.post('/api/run-gmm', json=dict(filename='x.csv', distance_lit=325.0, half_width=150.0)).status_code == 200
    body = dict(members_filename=main.MEMBERS_NAME, age=8.2, metallicity=0.0, ebv=0.15, allow_network=False)
    assert c.get('/api/download-irsa').status_code == 404
    first = c.post('/api/compute-cmd', json=body).json()['meta']                                         # automatic refresh: nothing is sent
    assert first['workflow']['irsa']['state'] == 'pending' and not irsa.uploads
    m = c.post('/api/compute-cmd', json={**body, 'allow_network': True}).json()['meta']
    ir = m['workflow']['irsa']
    assert ir['mode'] == 'irsa_table' and ir['source'] == 'upload' and ir['n'] == m['n_in'] == len(irsa.uploads[0]) and ir['average'] == pytest.approx(m['E_BV_mean'])
    assert m['photsys'] == ('gaiaDR4' if release == 'DR4' else 'gaiaEDR3') and m['A_V_sent'] == pytest.approx(E.AV_PER_EBV * ir['average'], abs=6e-4)
    r = c.post('/api/compute-cmd', json={**body, 'ebv_override': 0.06}).json()                           # user moves the slider: curve redrawn, no request
    assert r['meta']['A_V_sent'] == pytest.approx(E.AV_PER_EBV * 0.06, abs=6e-4) and r['isochrone']['source'] == 'parsec' and len(irsa.uploads) == 1
    assert r['meta']['workflow']['irsa']['edited'] and r['meta']['workflow']['irsa']['average'] == pytest.approx(ir['average'])
    assert r['meta']['workflow']['parsec']['source'] == 'local_law' and r['meta']['dust_warning'] is None
    fit = c.post('/api/fit-isochrone-likelihood', json=dict(filename=main.MEMBERS_NAME, dust_source='sfd')).json()
    assert fit['av_prior'] is None and fit['av_max'] == pytest.approx(E.AV_PER_EBV * ir['average'], abs=1e-6)       # a value tuned by eye is not used as evidence
    csv = pd.read_csv(io.BytesIO(c.get('/api/download-irsa').content))
    assert len(csv) == ir['n'] and set(E.IRSA_TABLE_KEYS) <= set(csv.columns) and csv['mean_E_B_V_SFD'].mean() == pytest.approx(ir['average'], abs=1e-6)
    c.post('/api/upload-raw', files={'file': ('again.csv', io.BytesIO(csv.to_csv(index=False).encode()), 'text/csv')})      # the CSV can be loaded again without IRSA
    monkeypatch.setattr(E, '_IRSA_STARS', {})
    again = c.post('/api/compute-cmd', json={**body, 'members_filename': 'again.csv'}).json()['meta']['workflow']['irsa']
    assert again['source'] == 'file' and again['average'] == pytest.approx(ir['average'], abs=1e-6) and len(irsa.uploads) == 1


def test_page_has_the_controls():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    html = open(os.path.join(root, 'index.html'), encoding='utf-8').read()
    assert '<option value="irsa_table" selected>' in html and 'id="input-dust-corr" checked' not in html
    for i in ('input-ebv-slider', 'btn-ebv-average', 'ebv-source-note', 'btn-download-irsa-csv'):
        assert html.count(f'id="{i}"') == 1


def test_fake_table_has_the_real_layout():
    real = [x for x in open(DATA, encoding='utf-8').read().split('\n') if x.startswith('|')][0]
    assert [x for x in table_text([(289.0, -16.0)]).split('\n') if x.startswith('|')][0] == real
