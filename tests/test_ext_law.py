"""Colour-dependent extinction, dust in front of the cluster, branch-aware masses, helium-flash gap, local completeness.
CMD_* tables: extinction (A_G, A_BP, A_RP) that CMD 3.9 itself applied to PARSEC v1.2S isochrones, read on 2026-12-29 (reddened minus A_V = 0 table, same Mini)."""
import json
import os
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from starnest import binaries as BIN
from starnest import ext_law as LAW
from starnest import extinction_isochrone as EXT
from starnest import gmm as GMM
from starnest import imf as IMF

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# (BP-RP)_0, A_G, A_BP, A_RP
CMD_E1 = [[-0.214, 0.993, 1.155, 0.667], [-0.045, 0.969, 1.135, 0.661], [0.399, 0.906, 1.093, 0.651], [0.937, 0.833, 1.039, 0.642], [1.307, 0.788, 1.0, 0.634],
          [1.56, 0.763, 0.989, 0.625], [2.243, 0.699, 0.963, 0.599], [3.847, 0.612, 0.969, 0.555]]
CMD_E2 = [[-0.214, 1.918, 2.269, 1.32], [0.399, 1.754, 2.151, 1.288], [0.937, 1.619, 2.049, 1.27], [1.56, 1.489, 1.957, 1.236], [2.243, 1.371, 1.909, 1.186], [3.847, 1.207, 1.916, 1.1]]
CMD_E03 = [[0.628, 0.267, 0.324, 0.195], [1.127, 0.246, 0.309, 0.193], [1.735, 0.226, 0.294, 0.186], [2.489, 0.206, 0.292, 0.178], [3.665, 0.183, 0.289, 0.166]]     # logAge 9.4, [M/H] 0.1
CMD_D1 = [[-0.211, 0.991, 1.154, 0.665], [0.399, 0.908, 1.094, 0.649], [0.938, 0.837, 1.04, 0.639], [1.563, 0.764, 0.982, 0.622], [2.252, 0.699, 0.963, 0.595], [3.864, 0.602, 0.968, 0.55]]


@pytest.mark.parametrize('table, av, ps', [(CMD_E1, 1.0, 'gaiaEDR3'), (CMD_E2, 2.0, 'gaiaEDR3'), (CMD_E03, 0.3, 'gaiaEDR3'), (CMD_D1, 1.0, 'gaiaDR4')])
def test_law_reproduces_cmd(table, av, ps):
    t = np.array(table)
    k = np.array(LAW.ratios(t[:, 0], av, ps, 'cmd')).T * av
    assert np.abs(k - t[:, 1:]).max() < 0.02 * max(av, 1)
    old = np.array([LAW.FIXED[b] for b in ('G', 'BP', 'RP')]) * av
    assert np.abs(old - t[:, 1:]).max() > 0.09 * av                       # the constants the app used before are far outside that


def test_intrinsic_colour_round_trip_and_fixed_law():
    c0 = np.linspace(-0.3, 3.6, 40)
    for av in (0.0, 0.3, 1.0, 3.0):
        _, kb, kr = LAW.ratios(c0, av, 'gaiaEDR3', 'cmd')
        assert np.allclose(LAW.intrinsic_colour(c0 + (kb - kr) * av, av, 'gaiaEDR3', 'cmd'), c0, atol=2e-3)
    kg, kb, kr = LAW.ratios(c0, 1.0, 'gaiaEDR3', 'fixed')
    assert np.allclose(kg, 0.789) and np.allclose(kb, 1.002) and np.allclose(kr, 0.589)


def _iso(logage=8.5):
    """Toy isochrone in order of mass: MS up to 2 Msun, giants, helium flash jump from the tip to the clump."""
    m = np.linspace(0.2, 2.0, 60)
    g = 12.0 - 11.0 * (m - 0.2) / 1.8
    ms = pd.DataFrame(dict(Mass=m, Mini=m, Gmag=g, c=3.5 - 3.4 * (m - 0.2) / 1.8, label=1))
    rgb = pd.DataFrame(dict(Mass=2.01, Mini=np.linspace(2.0001, 2.002, 20), Gmag=np.linspace(3.0, -2.0, 20), c=np.linspace(1.0, 2.0, 20), label=3))
    clump = pd.DataFrame(dict(Mass=2.05, Mini=np.linspace(2.003, 2.004, 5), Gmag=np.linspace(0.5, 0.4, 5), c=np.linspace(1.1, 1.15, 5), label=4))
    t = pd.concat([ms, rgb, clump], ignore_index=True)
    t['G_BPmag'], t['G_RPmag'] = t['Gmag'] + 0.55 * t['c'], t['Gmag'] - 0.45 * t['c']
    return t.drop(columns='c').assign(logAge=logage)


def test_stars_and_isochrone_get_the_same_extinction():
    """A star lying on the isochrone must still lie on it after the app has reddened / de-reddened it (this failed with constant ratios)."""
    iso = _iso(); av = 1.2
    red = LAW.redden(iso, av, 'gaiaEDR3', 'cmd')
    c_obs = (red['G_BPmag'] - red['G_RPmag']).to_numpy()
    dev = {}
    for law in ('cmd', 'fixed'):
        k = LAW.ratios(LAW.intrinsic_colour(c_obs, av, 'gaiaEDR3', law), av, 'gaiaEDR3', law)
        dev[law] = np.abs(red['Gmag'].to_numpy() - k[0] * av - iso['Gmag'].to_numpy()).max()
    assert dev['cmd'] < 0.01 and dev['fixed'] > 0.15


def _members(n=40, dec=20.0):
    r = np.random.default_rng(1)
    return pd.DataFrame(dict(RA_ICRS=192.86 + r.normal(0, .1, n), DE_ICRS=dec + r.normal(0, .1, n), Plx=5.0, e_Plx=0.02, Gmag=np.linspace(8, 18, n),
                             BPmag=np.linspace(8.2, 19.5, n), RPmag=np.linspace(7.7, 16.8, n)))


def test_dust_factor():
    assert EXT.dust_factor(1e6, 90) == pytest.approx(1.0) and EXT.dust_factor(125, 90) == pytest.approx(1 - np.exp(-1))
    assert EXT.dust_factor(300, -30) == EXT.dust_factor(300, 30) and EXT.dust_factor(0, 45) == 0


def test_map_value_is_scaled_and_typed_value_is_not(monkeypatch):
    d, meta = EXT.apply_extinction(_members(), 'fixed', 0.2)
    assert meta['dust_factor'] == 1.0 and meta['dust_corrected'] is False
    assert d['E_BV'].to_numpy() == pytest.approx(0.2) and meta['E_BV_map'] == pytest.approx(0.2)
    assert d['A_G'].iloc[0] > d['A_G'].iloc[-1]                          # the blue star is dimmed more than the red one
    _, info = EXT.get_ebv_info(_members(), 'fixed', 0.4)
    monkeypatch.setattr(EXT, 'get_ebv_info', lambda df, *a, **k: (np.full(len(df), 0.4), {**info, 'mode': 'center'}))
    d, meta = EXT.apply_extinction(_members(dec=60.0), 'center', distance_corr=True)         # 200 pc, b = 57 deg
    f = EXT.dust_factor(meta['d_pc'], meta['gal_b_deg'])
    assert meta['dust_corrected'] and 0.5 < f < 0.9 and d['E_BV'].mean() == pytest.approx(0.4 * f) and meta['E_BV_map'] == pytest.approx(0.4)
    _, total = EXT.apply_extinction(_members(dec=60.0), 'center')        # default: the map value as it is
    assert total['E_BV_mean'] == pytest.approx(0.4) and total['dust_factor'] == 1.0


def test_photometry_flags():
    d = _members(4)
    d['BPmag'] = [15.0, 20.0, 20.5, 15.0]; d['RPmag'] = d['BPmag'] - 1.0; d['Gmag'] = d['BPmag'] - 0.4
    clean = 1.162004 + 0.011464 + 0.049255 - 0.005879                    # C at BP-RP = 1 for an uncontaminated star
    d['phot_bp_rp_excess_factor'] = [clean, clean, clean, clean + 0.5]
    assert list(EXT.photometry_ok(d, 'gaiaEDR3')) == [True, True, False, False]
    assert list(EXT.photometry_ok(d, 'gaiaDR4')) == [True, True, False, True]        # the C* polynomials are calibrated for EDR3 / DR3 only


def test_masses_follow_the_branch():
    iso = _iso()
    m, lab, off = EXT.isochrone_masses([1.6, 1.6, 30.0], [0.35, 1.25, 1.0], iso)
    assert lab[0] == 1 and m[0] < 2.005                                    # turn-off star
    assert lab[1] == 3 and m[1] == pytest.approx(2.01)                   # giant with the same M_G
    assert np.isnan(m[2]) and lab[2] == -1 and abs(off[1]) < 0.05
    no_colour = EXT.isochrone_masses([1.6], [np.nan], iso)
    assert no_colour[1][0] == 1


def test_helium_flash_gap_is_not_drawn_nor_counted():
    iso = _iso()
    t = EXT.iso_for_plot(iso)
    assert t['Gmag'].isna().sum() == 1 and len(t) == len(iso) + 1
    ic, im = (t['G_BPmag'] - t['G_RPmag']).to_numpy(), t['Gmag'].to_numpy()
    mid = EXT.fit_quality(np.array([1.62]), np.array([-1.2]), ic, im)     # on the straight line tip -> clump, on no real branch
    joined = EXT.fit_quality(np.array([1.62]), np.array([-1.2]), ic[np.isfinite(ic)], im[np.isfinite(im)])
    assert mid['median'] > joined['median']


def test_mass_limit_uses_first_crossing_from_the_massive_end():
    ms = pd.DataFrame(dict(Mass=[0.3, 0.5, 1.0, 2.0, 3.0], Gmag=[9.0, 7.0, 5.0, 6.0, 1.0], label=1))      # hook: 1 Msun brighter than 2 Msun
    r = IMF.g_limit_to_mass(5.5, 0.0, 0.0, ms)
    assert 2.0 < r['m_min'] < 3.0                                        # above it every star is complete; sorting by G would mix 0.3-2 Msun


def test_completeness_local_check(monkeypatch):
    """100 stars per bin, all kept down to G = 15; the G = 15-16 bin keeps 20 %. Cumulative fraction there is 0.89, so the old rule took it as complete."""
    g = np.concatenate([np.full(100, c + 0.25) for c in np.arange(9, 15, 0.5)] + [np.full(170, 15.25)])
    keep = np.concatenate([np.ones(1200, bool), np.arange(170) < 34])
    raw, cln = pd.DataFrame(dict(Gmag=g)), pd.DataFrame(dict(Gmag=g[keep]))
    kw = dict(bins=(9.0, 16.0, 0.5), frac=0.88, mode='cumulative', norm='absolute')
    lim = {}
    for on in (True, False):
        monkeypatch.setattr(GMM, 'LOCAL_CHECK', on)
        lim[on] = GMM.completeness_curve(raw, cln, **kw)['g_lim']
    assert lim[True] <= 15.0 < lim[False]


def test_bayestar_factor_matches_the_sfd_coefficient():
    assert EXT.BAYESTAR_TO_EBV * EXT.AV_PER_EBV == pytest.approx(0.996 * 2.742, rel=1e-6)
    assert EXT.BAYESTAR_TO_EBV * EXT.AV_PER_EBV == pytest.approx(0.884 * 3.1, rel=0.01)       # same A_V by either documented route


def test_dust_ceiling_penalises_only_above(monkeypatch):
    iso = _iso(); ms = iso[iso['label'] == 1]
    syn = BIN.build_synthetic(LAW.redden(ms, 0.6), 7.0, 0, 0, 0, 150, 0.3, np.random.default_rng(0), m_range=(0.6, 1.9))
    kw = dict(dust_source='free', dm_prior_sigma=0.05)
    free = EXT.fit_isochrone_likelihood(syn, iso, 7.0, None, **kw)
    high = EXT.fit_isochrone_likelihood(syn, iso, 7.0, None, av_max=3.0, **kw)
    low = EXT.fit_isochrone_likelihood(syn, iso, 7.0, None, av_max=0.1, **kw)
    assert free['A_V'] == pytest.approx(0.6, abs=0.05) and high['A_V'] == pytest.approx(free['A_V'], abs=0.02) and low['A_V'] < free['A_V']


def test_browser_engine_has_the_same_law():
    js = open(os.path.join(ROOT, 'assets', 'js', 'app.js'), encoding='utf-8').read()
    for ps, bands in LAW.COEF.items():
        for b, co in bands.items():
            assert f"{b}: [{', '.join(repr(x) for x in co)}]" in js, (ps, b)
    assert f'DUST_SCALE_HEIGHT_PC = {EXT.DUST_SCALE_HEIGHT_PC:.1f}' in js and not re.search(r'STARNEST_A(G|BP|RP)_AV', js)


@pytest.mark.skipif(shutil.which('node') is None, reason='node not installed')
def test_browser_functions_give_python_numbers():
    js = open(os.path.join(ROOT, 'assets', 'js', 'app.js'), encoding='utf-8').read()
    a, b = js.index('const EXT_LAW = {'), js.index('function raMedian(')
    run = "const window = {};\n" + js[a:b] + """
      console.log(JSON.stringify({k: [-0.3, 0.8, 3.0].map(c => extRatios(c, 1.3, 'gaiaDR4')), s: extForStar(1.9, 0.9, 'gaiaEDR3'), f: dustFactor(325, 83.6, 22.0)}));"""
    out = json.loads(subprocess.run(['node', '-e', run], capture_output=True, text=True, check=True).stdout)
    assert np.allclose(np.array(out['k']), np.array(LAW.ratios(np.array([-0.3, 0.8, 3.0]), 1.3, 'gaiaDR4', 'cmd')).T, atol=1e-9)
    k = np.ravel(LAW.ratios(LAW.intrinsic_colour(np.array([1.9]), 0.9, 'gaiaEDR3', 'cmd'), 0.9, 'gaiaEDR3', 'cmd')) * 0.9
    assert np.allclose([out['s']['ag'], out['s']['abp'], out['s']['arp']], k, atol=1e-4)
    assert out['f'] == pytest.approx(EXT.dust_factor(325, float(EXT.galactic_b_deg(83.6, 22.0))), abs=1e-4)
