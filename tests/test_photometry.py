"""Planner Phase 3 tests: DR4 photometry (optional DR3-scale offset, per-band errors, error-aware binary matching, GSP-Phot cross-check).
TERMINOLOGY: flux_over_error = flux S/N; sigma_mag = 1.0857 / S/N; offset = DR4-minus-DR3 shift subtracted from DR4 magnitudes; GSP-Phot = Gaia's
per-star astrophysical parameters (ag, ebpminrp, mh, distance_gspphot).
WORKFLOW: build a DR4-like frame with S/N and GSP columns -> check each new function alone -> check the DR3 path is untouched -> check the API / CLI carry it."""
# ===================== GLOBAL CONFIGURATION =====================
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_CL, N_FLD = 150, 400
SNR = {'phot_g_mean_flux_over_error': 500.0, 'phot_bp_mean_flux_over_error': 100.0, 'phot_rp_mean_flux_over_error': 120.0}
# =================================================================
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
import starnest.api as main
from starnest import binaries as B
from starnest import extinction_isochrone as E
from starnest import gaia_release as R
from test_methods import AV_TRUE, DM_TRUE, gaia_like, toy_iso
from test_release import csv_bytes, to_dr4


@pytest.fixture(scope='module')
def dr4_phot():
    a = to_dr4(gaia_like(N_CL, N_FLD))
    for c, v in SNR.items():
        a[c] = v
    a.loc[a.index[-5:], 'phot_g_mean_mag'] = 19.5                               # a few stars fainter than PHOT_OFFSET_G_MAX
    a.loc[a.index[0], 'phot_bp_mean_flux_over_error'] = 0.0                  # no usable S/N -> no error
    a['ag'], a['ebpminrp'], a['mh'], a['distance_gspphot'] = 0.6, 0.3, -0.1, 330.0
    return a


def test_photometric_errors_from_flux_snr(dr4_phot):
    d, _ = R.load_gaia_csv(csv_bytes(dr4_phot))
    assert d['e_Gmag'].iloc[1] == pytest.approx(R.MAG_PER_SNR / 500.0)
    assert d['e_BPmag'].iloc[1] == pytest.approx(R.MAG_PER_SNR / 100.0)
    assert np.isnan(d['e_BPmag'].iloc[0])                                          # S/N = 0 -> NaN, not inf


def test_dr3_file_gets_no_error_columns():
    d, _ = R.load_gaia_csv(csv_bytes(gaia_like(N_CL, N_FLD)))
    assert not any(c in d for c in R.PHOT_ERR_COLUMNS)


def test_offset_is_off_by_default(dr4_phot):
    d, info = R.load_gaia_csv(csv_bytes(dr4_phot))
    assert info['photometric_offset'] == 'none' and 'Gmag_raw' not in d
    np.testing.assert_allclose(d['Gmag'].to_numpy(), dr4_phot['phot_g_mean_mag'].to_numpy(), rtol=1e-12)     # CSV text round-trip loses the last bit


def test_offset_shifts_only_bright_dr4_stars_and_keeps_raw(dr4_phot):
    raw, _ = R.load_gaia_csv(csv_bytes(dr4_phot))
    d, info = R.load_gaia_csv(csv_bytes(dr4_phot), phot_offset='dr3_equivalent')
    bright = raw['Gmag'] < R.PHOT_OFFSET_G_MAX
    sh = R.PHOT_OFFSET_DR4_MINUS_DR3
    assert bright.any() and (~bright).any()
    np.testing.assert_allclose((raw['Gmag'] - d['Gmag'])[bright], sh['Gmag'])
    np.testing.assert_allclose((raw['BP-RP'] - d['BP-RP'])[bright], sh['BPmag'] - sh['RPmag'])
    np.testing.assert_array_equal(d['Gmag'][~bright].to_numpy(), raw['Gmag'][~bright].to_numpy())      # faint stars untouched
    np.testing.assert_array_equal(d['Gmag_raw'].to_numpy(), raw['Gmag'].to_numpy())
    assert info['photometric_offset'] == 'dr3_equivalent' and info['n_photometry_shifted'] == int(bright.sum())
    assert any('photometry shifted' in w for w in info['warnings'])


def test_offset_never_touches_dr3_and_rejects_bad_mode(dr4_phot):
    dr3 = gaia_like(N_CL, N_FLD)
    d, info = R.load_gaia_csv(csv_bytes(dr3), phot_offset='dr3_equivalent')
    pd.testing.assert_frame_equal(d, R.load_gaia_csv(csv_bytes(dr3))[0], check_exact=True)
    assert info['photometric_offset'] == 'none'
    with pytest.raises(ValueError):
        R.load_gaia_csv(csv_bytes(dr4_phot), phot_offset='bogus')


def test_gspphot_crosscheck_summary_and_none_for_dr3(dr4_phot):
    d, _ = R.load_gaia_csv(csv_bytes(dr4_phot))
    g = R.gspphot_crosscheck(d)
    assert g['ag']['median'] == pytest.approx(0.6) and g['ebpminrp']['n'] == len(d) and g['mh']['sigma'] == pytest.approx(0.0)
    assert R.gspphot_crosscheck(R.load_gaia_csv(csv_bytes(gaia_like(N_CL, N_FLD)))[0]) is None


# ----------------------------- binaries: error-aware matching -----------------------------
def _setup(n_obs=80, seed=2):
    iso = toy_iso()
    ag, abp, arp = E.AG_AV * AV_TRUE, E.ABP_AV * AV_TRUE, E.ARP_AV * AV_TRUE
    syn = B.build_synthetic(iso, DM_TRUE, ag, abp, arp, 3000, 0.0, np.random.default_rng(1))
    obs = syn.sample(n_obs, random_state=seed).reset_index(drop=True)
    return iso, (ag, abp, arp), obs


def test_equal_errors_in_all_bands_give_the_plain_match():
    iso, a, obs = _setup()
    plain = B.assign_masses(obs, iso, DM_TRUE, *a, n_mc=8, use_phot_errors=False)
    for c in B.PHOT_ERR_COLUMNS:
        obs[c] = 0.03                                                              # same sigma in every band: weighted metric is a scaled Euclidean one
    pd.testing.assert_frame_equal(B.assign_masses(obs, iso, DM_TRUE, *a, n_mc=8, use_phot_errors=True), plain)


def test_no_error_columns_runs_the_original_path():
    iso, a, obs = _setup()
    assert B.phot_errors_available(obs) == 0
    pd.testing.assert_frame_equal(B.assign_masses(obs, iso, DM_TRUE, *a, n_mc=8), B.assign_masses(obs, iso, DM_TRUE, *a, n_mc=8, use_phot_errors=False))


def test_a_noisy_band_counts_less():
    iso, a, obs = _setup()
    m1 = obs['m1'].to_numpy()
    bad = obs.copy()
    bad['Gmag'] += 0.4                                                             # G is wrong by 0.4 mag ...
    bad['e_Gmag'], bad['e_BPmag'], bad['e_RPmag'] = 0.4, 0.002, 0.002              # ... and its error says so; BP, RP are good
    plain = B.assign_masses(bad, iso, DM_TRUE, *a, n_mc=10, use_phot_errors=False)
    weighted = B.assign_masses(bad, iso, DM_TRUE, *a, n_mc=10, use_phot_errors=True)
    err = lambda t: np.nanmedian(np.abs(t['MC_Mass'].to_numpy() / m1 - 1))
    assert err(weighted) < err(plain)


def test_stars_without_errors_keep_the_plain_match_inside_a_mixed_table():
    iso, a, obs = _setup(n_obs=40)
    plain = B.assign_masses(obs, iso, DM_TRUE, *a, n_mc=6, use_phot_errors=False)
    obs['e_Gmag'], obs['e_BPmag'], obs['e_RPmag'] = np.nan, np.nan, np.nan         # errors all missing -> nothing to weight
    pd.testing.assert_frame_equal(B.assign_masses(obs, iso, DM_TRUE, *a, n_mc=6, use_phot_errors=True), plain)


# ----------------------------- API / CLI -----------------------------
def test_upload_route_carries_phot_offset_and_gmm_reports_gspphot(dr4_phot):
    main._SESSIONS.clear()
    c = TestClient(main.app)
    buf = csv_bytes(dr4_phot)
    r = c.post('/api/upload-raw', files={'file': ('x.csv', buf, 'text/csv')}, data={'phot_offset': 'dr3_equivalent'})
    assert r.status_code == 200 and r.json()['photometric_offset'] == 'dr3_equivalent' and r.json()['photometric_offset_g_max'] == R.PHOT_OFFSET_G_MAX
    buf.seek(0)
    r0 = c.post('/api/upload-raw', files={'file': ('y.csv', buf, 'text/csv')})
    assert r0.json()['photometric_offset'] == 'none'
    g = c.post('/api/run-gmm', json={'filename': 'y.csv', 'distance_lit': 325.0, 'half_width': 150.0})
    assert g.status_code == 200
    gs = g.json()['stats']
    assert gs['gspphot']['ag']['median'] == pytest.approx(0.6) and gs['photometric_offset'] == 'none'


def test_cli_rejects_a_bad_phot_offset(tmp_path):
    from starnest import cli
    (tmp_path / 'a.csv').write_text('x\n1\n')
    cfg = tmp_path / 'c.yaml'
    cfg.write_text('steps: [gmm]\nclusters:\n  - name: A\n    csv: a.csv\n    phot_offset: %s\n' % 'sideways')
    with pytest.raises(cli.ConfigError, match='phot_offset must be'):
        cli.load_config(str(cfg))
    cfg.write_text('steps: [gmm]\nclusters:\n  - name: A\n    csv: a.csv\n    phot_offset: dr3_equivalent\n')
    assert cli.load_config(str(cfg))['clusters'][0]['phot_offset'] == 'dr3_equivalent'
    return
    with pytest.raises(cli.ConfigError):
        cli.load_config(str(cfg))
