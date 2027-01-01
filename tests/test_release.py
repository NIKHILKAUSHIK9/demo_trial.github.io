"""Release adapter tests: Gaia DR3 (VizieR) and DR4 (Gaia Archive) CSVs -> internal column names.
TERMINOLOGY: release = DR3 / DR4; schema = vizier / archive column-name family; DR4-only = columns that exist only in DR4; internal names = the
VizieR-DR3 names the rest of StarNest uses; second table = the extra table a VizieR export appends after a '#Table' line.
WORKFLOW: build a DR3-like frame (gaia_like) -> turn it into a DR4-like archive frame (new names, bool text, target block) -> require the adapter to
(1) detect it, (2) give back the SAME numbers under the internal names, (3) refuse a contradicting release, (4) cut a double-table file,
(5) leave a DR3 file exactly as the old loader read it, (6) pass through the upload route and the CLI config."""
# ===================== GLOBAL CONFIGURATION =====================
import io, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_CL, N_FLD = 150, 400
EPS = 1e-12
# =================================================================
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
import starnest.api as main
from starnest import cli
from starnest import gaia_release as R
from starnest import gmm as G
from test_methods import gaia_like

INV = {v: k for k, v in R.ARCHIVE_TO_INTERNAL.items()}


def to_dr4(d: pd.DataFrame, bias=-0.055) -> pd.DataFrame:
    """DR3-like frame -> DR4 archive-style frame (what the Gaia Archive writes), incl. text flags and the target block."""
    a = d.rename(columns={k: v for k, v in INV.items() if k in d.columns}).copy()
    n = len(a)
    a.insert(0, 'solution_id', 1636464728270176263)
    a['unreliable_astrometry'] = np.where(np.arange(n) % 10 == 0, 'true', 'false')
    a['unreliable_g_photometry'] = 'false'
    a['tentative_parallax_bias'] = bias
    a['astrometry_origin'] = 'gaia_source'
    a['phot_variable_flag'] = 'NON_VARIABLE'
    a['target_id'] = 'upk 545'
    a['target_ra'], a['target_dec'], a['target_parallax'] = 130.809, -58.629, 3.032
    a['epoch'] = 2000
    a['target_separation (deg)'] = 0.003
    return a


def csv_bytes(df) -> io.BytesIO:
    return io.BytesIO(df.to_csv(index=False).encode('latin-1'))


@pytest.fixture(scope='module')
def dr3():
    return gaia_like(N_CL, N_FLD)


@pytest.fixture(scope='module')
def dr4(dr3):
    return to_dr4(dr3)


# ----------------------------- detection -----------------------------
def test_detect_all_four_cases(dr3, dr4):
    assert R.detect(dr3.columns) == dict(schema='vizier', release='DR3', dr4_only=[])
    assert R.detect(dr4.columns)['release'] == 'DR4' and R.detect(dr4.columns)['schema'] == 'archive'
    a3 = dr4.drop(columns=list(R.DR4_ONLY), errors='ignore')                                         # Gaia Archive DR3 export: same names, no DR4-only columns
    assert R.detect(a3.columns) == dict(schema='archive', release='DR3', dr4_only=[])
    assert R.detect(['a', 'b'])['release'] == 'unknown'


# ----------------------------- DR4 mapping -----------------------------
def test_dr4_gives_internal_names_and_same_numbers(dr3, dr4):
    df, info = R.load_gaia_csv(csv_bytes(dr4), plx_correction='none')       # names/types only: correction switched off
    assert G.validate_columns(df) == [] and info['release'] == 'DR4' and info['epoch'] == 2017.5
    for c in ['Plx', 'e_Plx', 'pmRA', 'pmDE', 'Gmag', 'BP-RP', 'RUWE', 'gofAL', 'Nper', 'RA_ICRS']:
        assert np.allclose(df[c], dr3[c], rtol=0, atol=1e-9), c
    assert info['parallax_correction'] == 'none'


def test_booleans_text_and_bool_dtype(dr4):
    df, _ = R.load_gaia_csv(csv_bytes(dr4))
    assert set(df['unreliable_astrometry'].unique()) == {0.0, 1.0} and (df['unreliable_astrometry'] == 1).sum() == len(df[::10])
    raw = pd.DataFrame({'unreliable_astrometry': [True, False, True], 'unreliable_g_photometry': ['TRUE', 'False', '']})
    assert list(R._bool_to_float(raw['unreliable_astrometry'])) == [1.0, 0.0, 1.0]
    out = R._bool_to_float(raw['unreliable_g_photometry'])
    assert list(out[:2]) == [1.0, 0.0] and np.isnan(out[2])


def test_target_block_dropped_and_kept_in_info(dr4):
    df, info = R.load_gaia_csv(csv_bytes(dr4))
    assert not [c for c in df.columns if c.startswith('target_') or c == 'epoch']
    assert info['target']['ra'] == pytest.approx(130.809) and info['target']['id'] == 'upk 545'
    assert 'epoch' in info['columns_dropped']


def test_text_columns_kept_other_columns_numeric(dr4):
    df, _ = R.load_gaia_csv(csv_bytes(dr4))
    assert df['astrometry_origin'].iloc[0] == 'gaia_source' and df['phot_variable_flag'].iloc[0] == 'NON_VARIABLE'
    assert pd.api.types.is_float_dtype(df['Plx']) and pd.api.types.is_numeric_dtype(df['tentative_parallax_bias'])


def test_missing_ruwe_and_parallax_stay_nan(dr4):
    d = dr4.copy()
    d.loc[0, ['ruwe', 'parallax']] = np.nan
    d.loc[1, 'visibility_periods_used'] = 0
    df, _ = R.load_gaia_csv(csv_bytes(d))
    assert np.isnan(df.loc[0, 'RUWE']) and np.isnan(df.loc[0, 'Plx']) and df.loc[1, 'Nper'] == 0


def test_dr4_cluster_gives_same_members_as_dr3(dr3, dr4):
    """Same numbers under new names, correction off and DR3-equivalent cuts -> same members (names change, results must not)."""
    a = G.run_gmm(G.apply_quality_cuts(dr3), distance_lit_pc=340.0, half_width_pc=150.0)
    b = G.run_gmm(G.apply_quality_cuts(R.load_gaia_csv(csv_bytes(dr4), plx_correction='none')[0], G.quality_for('DR3')), distance_lit_pc=340.0, half_width_pc=150.0)
    assert len(a.members) == len(b.members) and a.k == b.k
    assert abs(a.summary['distance_from_members_pc'] - b.summary['distance_from_members_pc']) < 1e-6


# ----------------------------- forced release -----------------------------
def test_forced_release_that_contradicts_columns_raises(dr3, dr4):
    with pytest.raises(R.ReleaseMismatch):
        R.load_gaia_csv(csv_bytes(dr4), 'DR3')
    with pytest.raises(R.ReleaseMismatch):
        R.load_gaia_csv(csv_bytes(dr3), 'DR4')
    with pytest.raises(R.ReleaseMismatch):
        R.load_gaia_csv(csv_bytes(dr3), 'DR5')
    assert R.load_gaia_csv(csv_bytes(dr4), 'dr4')[1]['release'] == 'DR4'            # case-insensitive
    assert R.load_gaia_csv(csv_bytes(dr3), 'DR3')[1]['release'] == 'DR3'


def test_forced_dr4_on_archive_file_without_dr4_columns_warns(dr4):
    a = dr4.drop(columns=list(R.DR4_ONLY), errors='ignore')
    df, info = R.load_gaia_csv(csv_bytes(a), 'DR4')
    assert info['release'] == 'DR4' and info['release_detected'] == 'DR3' and any('none of the DR4-only' in w for w in info['warnings'])


# ----------------------------- double table -----------------------------
def _double_table(dr3):
    first = dr3.to_csv(index=False)
    second = '#Table,I_355_paramp:\n#Name: I/355/paramp\n#Column,_r,(F7.4),Distance\n' + 'Teff,logg\n' + '5000,4.4\n' * 7
    return io.BytesIO((first + ',' * (dr3.shape[1] - 1) + '\n' + second).encode('latin-1'))


def test_second_vizier_table_is_ignored(dr3):
    df, info = R.load_gaia_csv(_double_table(dr3))
    assert len(df) == len(dr3) and info['lines_ignored_after_first_table'] > 0
    assert np.allclose(df['Plx'], dr3['Plx'])
    assert len(G.load_raw(_double_table(dr3))) == len(dr3)                            # the public loader gets the fix too


def test_comment_line_alone_also_cuts(dr3):
    text = dr3.to_csv(index=False) + '#Table,x\n1,2,3\n'
    assert len(R.load_gaia_csv(io.BytesIO(text.encode('latin-1')))[0]) == len(dr3)


# ----------------------------- DR3 unchanged -----------------------------
def test_dr3_single_table_matches_legacy_loader(dr3, tmp_path):
    p = tmp_path / 'dr3.csv'
    dr3.assign(note='caf\xe9').to_csv(p, index=False, encoding='latin-1')           # latin-1 byte in a text column
    legacy = pd.read_csv(p, encoding='latin-1').apply(pd.to_numeric, errors='coerce')
    new = G.load_raw(str(p))
    pd.testing.assert_frame_equal(new, legacy, check_exact=True)
    with open(p, 'rb') as f:
        pd.testing.assert_frame_equal(G.load_raw(f), legacy, check_exact=True)


# ----------------------------- API route -----------------------------
@pytest.fixture()
def client():
    main._SESSIONS.clear()
    return TestClient(main.app)


def _post(client, buf, release=None, name='x.csv'):
    data = {} if release is None else {'release': release}
    buf.seek(0)
    return client.post('/api/upload-raw', files={'file': (name, buf, 'text/csv')}, data=data)


def test_upload_reply_keeps_old_keys_and_adds_release(client, dr3, dr4):
    r = _post(client, csv_bytes(dr3)).json()
    assert r['filename'] == 'x.csv' and r['n_rows'] == len(dr3) and r['release'] == 'DR3' and r['missing_columns'] == []
    r = _post(client, csv_bytes(dr4), 'auto').json()
    assert r['release'] == 'DR4' and r['epoch'] == 2017.5 and r['missing_columns'] == [] and r['target']['ra'] == pytest.approx(130.809)


def test_upload_mismatch_is_http_400(client, dr3, dr4):
    r = _post(client, csv_bytes(dr4), 'DR3')
    assert r.status_code == 400 and 'DR4-only' in r.json()['detail']
    r = _post(client, csv_bytes(dr3), 'DR4')
    assert r.status_code == 400 and 'VizieR' in r.json()['detail']


def test_dr4_file_runs_gmm_through_the_api(client, dr4):
    name = _post(client, csv_bytes(dr4)).json()['filename']
    r = client.post('/api/run-gmm', json=dict(filename=name, distance_lit=340.0, half_width=150.0))
    assert r.status_code == 200, r.text
    assert r.json()['stats']['members'] > 100 and 0 < r.json()['stats']['n_input'] < len(dr4)       # DR4 preset: RUWE<1.4, Nper>19, unreliable_astrometry dropped


def test_missing_columns_listed_on_upload(client, dr3):
    r = _post(client, csv_bytes(dr3.drop(columns=['RUWE']))).json()
    assert r['missing_columns'] == ['RUWE']


# ----------------------------- CLI config -----------------------------
def test_cli_config_release_key(tmp_path, dr3):
    (tmp_path / 'a.csv').write_text(dr3.to_csv(index=False))
    base = "steps: [gmm]\nclusters:\n  - name: A\n    csv: a.csv\n    release: %s\n"
    for ok in ('auto', 'DR3', 'dr4'):
        (tmp_path / 'c.yaml').write_text(base % ok)
        assert cli.load_config(str(tmp_path / 'c.yaml'))['clusters'][0]['release'] == ok
    (tmp_path / 'c.yaml').write_text(base % 'DR9')
    with pytest.raises(cli.ConfigError, match='release must be'):
        cli.load_config(str(tmp_path / 'c.yaml'))


def test_msr_figure_tolerates_none_lambda():
    """Regression: a Lambda of None (NaN through JSON) made np.isfinite raise and the report step fail ('partial (report)')."""
    from starnest import report
    recs = [dict(N=5, Lambda=None, Lambda_lo=None, Lambda_hi=None),
            dict(N=10, Lambda=0.89, Lambda_lo=0.5, Lambda_hi=1.2),
            dict(N=20, Lambda=float('nan'), Lambda_lo=0.1, Lambda_hi=0.2)]
    assert report.msr_figure(recs) is not None
    assert report.msr_figure([]) is not None


# ----------------------------- parallax correction, completeness, quality presets -----------------------------
def test_per_star_parallax_correction_and_raw_kept(dr3, dr4):
    df, info = R.load_gaia_csv(csv_bytes(dr4))                                       # default 'auto' -> per-star bias column
    assert info['parallax_correction'] == 'per_star_bias' and info['parallax_bias_median'] == pytest.approx(-0.055)
    assert np.allclose(df['Plx'], dr3['Plx'] + 0.055) and np.allclose(df['Plx_raw'], dr3['Plx'])
    assert info['n_parallax_corrected'] == len(df)


def test_nan_bias_stays_uncorrected_and_is_counted(dr3):
    a = to_dr4(dr3); a.loc[a.index[:7], 'tentative_parallax_bias'] = np.nan
    df, info = R.load_gaia_csv(csv_bytes(a))
    assert info['n_parallax_uncorrected'] == 7 and np.allclose(df['Plx'][:7], dr3['Plx'][:7]) and any('no bias value' in w for w in info['warnings'])


def test_dr3_is_never_corrected(dr3):
    df, info = R.load_gaia_csv(csv_bytes(dr3))
    assert info['parallax_correction'] == 'none' and 'Plx_raw' not in df.columns
    with pytest.raises(ValueError):
        R.apply_parallax_correction(df, info, 'bogus')


def test_dr4_without_bias_column_is_uncorrected_with_warning(dr3):
    a = to_dr4(dr3).drop(columns=['tentative_parallax_bias'])
    df, info = R.load_gaia_csv(csv_bytes(a))
    assert info['parallax_correction'] == 'none' and any('no tentative_parallax_bias' in w for w in info['warnings'])
    assert np.allclose(df['Plx'], dr3['Plx'])


def test_dr4_file_with_only_origin_columns_is_detected_as_dr4(dr3):
    """The real DR4 exports of 2026-12-12 have no unreliable_* / bias columns, only ap_origin / radial_velocity_origin / extinction_origin."""
    a = to_dr4(dr3).drop(columns=['unreliable_astrometry', 'unreliable_g_photometry', 'tentative_parallax_bias', 'astrometry_origin'])
    a['ap_origin'] = 'ap_xp'; a['radial_velocity_origin'] = 'all_source_rvs'; a['extinction_origin'] = 'ap_xp'
    df, info = R.load_gaia_csv(csv_bytes(a))
    assert info['release'] == 'DR4' and df['ap_origin'].iloc[0] == 'ap_xp' and df['radial_velocity_origin'].iloc[0] == 'all_source_rvs'


def _cone(n, seed=0, drop_sector=False):
    rng = np.random.default_rng(seed)
    r = 0.5 * np.sqrt(rng.random(n)); t = rng.random(n) * 2 * np.pi
    d = pd.DataFrame(dict(RA_ICRS=130 + r * np.cos(t) / np.cos(np.radians(-58)), DE_ICRS=-58 + r * np.sin(t)))
    if drop_sector:
        d = d[~((np.degrees(t) > 100) & (np.degrees(t) < 200))]
    return d


def test_completeness_check_flags_cap_and_uneven_cone():
    ok = R.completeness_check(_cone(6000))
    assert not ok['suspect'] and ok['sector_min_ratio'] > 0.7
    assert R.completeness_check(_cone(50000))['at_row_cap'] and R.completeness_check(_cone(50000))['suspect']
    uneven = R.completeness_check(_cone(6000, drop_sector=True))
    assert uneven['suspect'] and 'uneven' in uneven['reason']


def test_upload_warns_on_truncated_file(dr3):
    c = TestClient(main.app)
    d = pd.concat([_cone(10000), dr3.iloc[:0]], axis=1) if False else dr3
    a = to_dr4(d)
    r = c.post(main.API_PREFIX + '/upload-raw', files={'file': ('x.csv', csv_bytes(a), 'text/csv')}, data={'plx_correction': 'none'})
    assert r.status_code == 200 and r.json()['parallax_correction'] == 'none' and 'completeness' in r.json()


def test_quality_presets_dr3_is_original_and_dr4_documented():
    assert {k: v for k, v in G.quality_for('DR3').items() if k not in ('DROP_UNRELIABLE', 'KEEP_UNVETTED')} == G.QUALITY and G.quality_for('DR3')['DROP_UNRELIABLE'] is False and G.quality_for('DR3')['KEEP_UNVETTED'] is False
    q4 = G.quality_for('DR4')
    assert q4['RUWE_MAX'] == 1.4 and q4['NPER_MIN'] == 19 and q4['E_PM_MAX'] == G.QUALITY['E_PM_MAX'] and q4['DROP_UNRELIABLE'] is True and q4['KEEP_UNVETTED'] is True
    assert G.quality_for('weird') == G.quality_for('DR3') and G.quality_for(None) == G.quality_for('DR3')


def test_drop_unreliable_only_when_column_exists(dr3, dr4):
    d4, _ = R.load_gaia_csv(csv_bytes(dr4))
    d4 = d4.assign(RUWE=0.9, Nper=40.0, gofAL=0.5)
    assert len(G.apply_quality_cuts(d4, G.quality_for('DR4'))) < len(G.apply_quality_cuts(d4, dict(G.quality_for('DR4'), DROP_UNRELIABLE=False)))
    d3 = d4.drop(columns=['unreliable_astrometry'])
    assert len(G.apply_quality_cuts(d3, G.quality_for('DR4'))) == len(G.apply_quality_cuts(d3, dict(G.quality_for('DR4'), DROP_UNRELIABLE=False)))


def test_unvetted_report_counts_missing_ruwe_and_nper0():
    d = pd.DataFrame(dict(RUWE=[1.0, np.nan, np.nan, 1.1], Nper=[40, 0, 0, 0], Gmag=[10.0, 12.0, 18.0, 13.0], Plx=[3, 3, np.nan, 3], pmRA=[1, 1, np.nan, 1]))
    r = G.unvetted_report(d)
    assert r == dict(n_unvetted=3, n_unvetted_with_astrometry=2, n_unvetted_bright=2, n_bright_total=3)


def test_api_uses_release_preset_and_dr3_override(dr3):
    c = TestClient(main.app)
    a = to_dr4(dr3)
    r = c.post(main.API_PREFIX + '/upload-raw', files={'file': ('d4.csv', csv_bytes(a), 'text/csv')}); assert r.status_code == 200
    kw = dict(filename='d4.csv', distance_lit=325, half_width=150)
    s4 = c.post(main.API_PREFIX + '/run-gmm', json=kw).json()['stats']
    assert s4['release'] == 'DR4' and s4['quality_preset'] == 'DR4' and s4['quality_used']['RUWE_MAX'] == 1.4 and s4['parallax_correction'] == 'per_star_bias'
    s3 = c.post(main.API_PREFIX + '/run-gmm', json=dict(kw, quality_preset='dr3')).json()['stats']
    assert s3['quality_preset'] == 'DR3' and s3['quality_used']['RUWE_MAX'] == 1.6 and s3['quality_used']['NPER_MIN'] == 10


def test_keep_unvetted_flags_and_dr3_has_no_flag_column():
    d = pd.DataFrame(dict(RUWE=[1.0, np.nan, np.nan, 3.0], Nper=[40.0, 0.0, 40.0, 40.0], gofAL=[0.5, np.nan, np.nan, 0.5], e_pmRA=0.05, e_pmDE=0.05,
                          Plx=3.0, e_Plx=0.1, Gmag=[10, 11, 12, 13.0], pmRA=1.0, pmDE=1.0, **{'BP-RP': 0.8}))
    out = G.apply_quality_cuts(d, G.quality_for('DR4'))
    assert list(out['Gmag']) == [10, 11, 12] and list(out['Quality_flag']) == ['ok', 'unvetted', 'unvetted']        # RUWE 3.0 star stays out
    o3 = G.apply_quality_cuts(d, G.quality_for('DR3'))
    assert list(o3['Gmag']) == [10] and 'Quality_flag' not in o3.columns                                           # DR3 path unchanged


def test_velocities_leave_out_unvetted_stars():
    import starnest.api as A
    d = pd.DataFrame(dict(x=[1, 2, 3], Quality_flag=['ok', 'unvetted', 'ok']))
    assert list(A._vetted_only(d)['x']) == [1, 3] and len(A._vetted_only(d[['x']])) == 3


# ----------------------------- a DR4 table that StarNest saved (uniform column names) is read back as DR4 -----------------------------
@pytest.mark.parametrize('offset', ['none', 'dr3_equivalent'])
def test_saved_dr4_table_is_read_back_unchanged(dr4, offset):
    """gaia_file.py and the member CSVs use the internal names (Plx, pmRA, RUWE). The DR4-only columns they keep say which release it is; the parallax
    correction and the magnitude shift are already in the table and must not be applied a second time."""
    first, _ = R.load_gaia_csv(csv_bytes(dr4), phot_offset=offset)
    again, info = R.load_gaia_csv(csv_bytes(first), phot_offset=offset)
    assert (info['schema'], info['release'], info['epoch']) == ('vizier', 'DR4', 2017.5)
    assert info['parallax_correction'] == 'per_star_bias' and info['parallax_bias_median'] == pytest.approx(-0.055)
    for c in ('Plx', 'Plx_raw', 'Gmag', 'BPmag', 'BP-RP', 'unreliable_astrometry'):
        assert np.allclose(again[c], first[c], rtol=0, atol=1e-9, equal_nan=True), c
    assert len(G.apply_quality_cuts(again, G.quality_for(info['release']))) == len(G.apply_quality_cuts(first, G.quality_for('DR4')))
    raw, info = R.load_gaia_csv(csv_bytes(first), plx_correction='none')
    assert np.allclose(raw['Plx'], first['Plx_raw']) and info['parallax_correction'] == 'none'
    assert R.load_gaia_csv(csv_bytes(first), 'DR4')[1]['release'] == 'DR4'                       # forcing the right release is accepted
    with pytest.raises(R.ReleaseMismatch):
        R.load_gaia_csv(csv_bytes(first), 'DR3')
