"""Phase 4 (kinematics systematics): PM floor, PM error inflation, epoch label.
TERMINOLOGY: pm_floor = correlated systematic PM uncertainty (mas/yr), reported on the cluster MEAN velocity (sys_mean_kms); sigma_1d_floor_indep_kms =
worst-case refit that treats the floor as an independent per-star error (a bound that can only lower sigma); pm_err_inflation = factor on e_pm.
WORKFLOW: same member table, vary one option, require the documented effect and that nothing else moves."""
# ===================== GLOBAL CONFIGURATION =====================
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLOOR = 0.05                                  # mas/yr, large enough to show an effect on the synthetic table
# =================================================================
sys.path.insert(0, ROOT)
import numpy as np
import pytest
from pydantic import ValidationError
from starnest import kinematics as K
from starnest import schemas as S
from test_methods import vel_table, api  # noqa: F401  (api = fixture)


def run(**kw):
    return K.compute_velocities(vel_table(), plx_mode='cluster', n_boot=40, **kw)


def test_defaults_leave_results_unchanged():
    a, b = run(), run(pm_floor=0.0, pm_err_inflation=1.0)
    assert a['sigma_1d_kms'] == pytest.approx(b['sigma_1d_kms'], rel=1e-12)
    assert a['sys_mean_kms'] == 0.0 and np.isnan(a['sigma_1d_floor_indep_kms']) and a['pm_floor_mas_yr'] == 0.0


def test_floor_is_reported_on_the_mean_and_does_not_move_sigma_or_v_out():
    a, f = run(), run(pm_floor=FLOOR)
    assert f['sys_mean_kms'] == pytest.approx(K.PM_TO_KMS * FLOOR / f['plx_cluster_mas'])
    assert f['sigma_1d_kms'] == pytest.approx(a['sigma_1d_kms'], rel=1e-12)       # correlated floor: sigma unchanged
    assert f['v_out_kms'] == pytest.approx(a['v_out_kms'], rel=1e-12)
    assert f['sigma_1d_floor_indep_kms'] <= f['sigma_1d_kms'] + 1e-9               # independent-error bound can only lower sigma


def test_inflation_scales_errors_and_cannot_raise_sigma():
    a, i = run(), run(pm_err_inflation=3.0)
    assert i['median_meas_err_kms'] == pytest.approx(3.0 * a['median_meas_err_kms'], rel=0.05)   # e_plx part is unscaled and tiny here
    assert i['sigma_1d_kms'] <= a['sigma_1d_kms'] + 1e-9


def test_epoch_label_passes_through():
    assert run(epoch=2017.5)['epoch'] == 2017.5 and run()['epoch'] is None


def test_request_schema_bounds():
    S.VelocitiesReq(filename='x', pm_floor=0.03, pm_err_inflation=1.5)
    for bad in (dict(pm_floor=-0.1), dict(pm_err_inflation=0.5)):
        with pytest.raises(ValidationError):
            S.VelocitiesReq(filename='x', **bad)


def test_route_carries_floor_and_epoch(api):  # noqa: F811
    c, main = api
    fn = main.MEMBERS_NAME
    c.post('/api/compute-cmd', json=dict(members_filename=fn, age=8.2, metallicity=0.0, ebv_mode='fixed', ebv=0.13))
    v = c.post('/api/compute-velocities', json=dict(filename=fn, n_boot=20, pm_floor=0.03, pm_err_inflation=1.2))
    assert v.status_code == 200, v.text
    j = v.json()
    assert j['pm_floor_mas_yr'] == 0.03 and j['pm_err_inflation'] == 1.2 and j['sys_mean_kms'] > 0 and j['epoch'] in (None, 2016.0, 2017.5)


def test_epoch_table():
    """The adapter's epoch table (the CLI run checks the end-to-end path on real DR4 data)."""
    from starnest import gaia_release as R
    assert R.EPOCH['DR4'] == 2017.5 and R.EPOCH['DR3'] == 2016.0


# ----------------------------- Phase 4 completion: sourced DR4 floor, RUWE inflation option -----------------------------
def test_dr4_epoch_takes_the_sourced_floor_and_dr3_stays_off():
    d4, d3, off = run(epoch=2017.5), run(epoch=2016.0), run(epoch=2017.5, pm_floor=0.0)
    assert d4['pm_floor_mas_yr'] == K.PM_FLOOR_BY_EPOCH[2017.5] == 0.0041
    assert d4['sys_mean_kms'] == pytest.approx(K.PM_TO_KMS * 0.0041 / d4['plx_cluster_mas'])
    assert d3['pm_floor_mas_yr'] == 0.0 and d3['sys_mean_kms'] == 0.0                    # DR3 path unchanged
    assert off['pm_floor_mas_yr'] == 0.0                                                  # an explicit 0 still switches it off
    assert d4['sigma_1d_kms'] == pytest.approx(run()['sigma_1d_kms'], rel=1e-12) and d4['v_out_kms'] == pytest.approx(run()['v_out_kms'], rel=1e-12)


def test_ruwe_inflation_scales_errors_per_star_and_is_off_by_default():
    t = vel_table()
    t['RUWE'] = np.where(np.arange(len(t)) % 2 == 0, 2.0, 0.9)                            # RUWE < 1 must not shrink the error
    a = K.compute_velocities(t, plx_mode='cluster', n_boot=30)
    b = K.compute_velocities(t, plx_mode='cluster', n_boot=30, pm_err_inflation_ruwe=True)
    assert a['pm_err_inflation_ruwe'] is False and b['pm_err_inflation_ruwe'] is True
    assert b['median_meas_err_kms'] > a['median_meas_err_kms'] and b['sigma_1d_kms'] <= a['sigma_1d_kms'] + 1e-9
    t2 = t.drop(columns=['RUWE'])                                                         # no RUWE column: silently identical
    assert K.compute_velocities(t2, plx_mode='cluster', n_boot=30, pm_err_inflation_ruwe=True)['sigma_1d_kms'] == pytest.approx(a['sigma_1d_kms'], rel=1e-12)


def test_inflation_band_is_the_sourced_range():
    assert K.PM_ERR_INFLATION_BAND == (1.05, 1.3)
