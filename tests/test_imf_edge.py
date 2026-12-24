"""IMF edge fit: the MLE slope must not peg at an artificial bound (v1.0.0 pegged Haffner 14 at alpha = 0.5, Gamma = +0.500 +- 1e-16).
TERMINOLOGY: alpha = index of dN/dM ~ M^-alpha, Gamma = 1 - alpha; bound = edge of the search interval; Fisher sigma = asymptotic error 1/sqrt(n I1).
WORKFLOW: draw masses from a truncated power law with a known alpha, fit, require recovery within 3 sigma, no flag, a real error, and (for samples whose
optimum was interior under the old bounds) a result identical to the old bounds."""
# ===================== GLOBAL CONFIGURATION =====================
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LO, HI, N_STARS, N_BOOT_T, SEED = 0.2, 3.0, 150, 300, 3
OLD_BOUNDS = (0.5, 4.5)                       # the v1.0.0 search interval
# =================================================================
sys.path.insert(0, ROOT)
import numpy as np
import pytest
from starnest import imf as I


def draw(alpha, n=N_STARS, seed=SEED):
    rng = np.random.default_rng(seed)
    b = 1.0 - alpha
    return (LO ** b + rng.random(n) * (HI ** b - LO ** b)) ** (1.0 / b)


@pytest.mark.parametrize('alpha_true', [-0.5, 0.0])               # samples whose optimum lies below the old lower bound 0.5
def test_flat_samples_no_longer_peg(alpha_true):
    m = draw(alpha_true)
    old = I.mle_slope(m, LO, HI, bounds=OLD_BOUNDS, n_boot=N_BOOT_T)
    assert old['at_bound'] and old['err_degenerate'] and old['gamma_err'] < 1e-6        # the failure being fixed
    new = I.mle_slope(m, LO, HI, n_boot=N_BOOT_T)
    assert not new['at_bound'] and not new['err_degenerate'] and new['gamma_err'] > 0.01
    assert abs(new['alpha'] - alpha_true) < 3 * new['gamma_err']


def test_interior_samples_unchanged():
    m = draw(2.35)
    new, old = I.mle_slope(m, LO, HI, n_boot=N_BOOT_T), I.mle_slope(m, LO, HI, bounds=OLD_BOUNDS, n_boot=N_BOOT_T)
    assert new['alpha'] == pytest.approx(old['alpha'], abs=1e-6) and new['gamma_err'] == pytest.approx(old['gamma_err'], abs=1e-6)


def test_fisher_matches_bootstrap():
    r = I.mle_slope(draw(1.5, n=400), LO, HI, n_boot=500)
    assert r['gamma_err_fisher'] == pytest.approx(r['gamma_err'], rel=0.3)


def test_default_bounds_are_wide():
    assert I.ALPHA_BOUNDS[0] <= -5 and I.ALPHA_BOUNDS[1] >= 10


def test_borderline_flat_sample_recovered():
    """alpha_true = 0.3 drawn with this seed fits at alpha > 0.5 (interior under the old bounds too): the wide bounds must give the same answer."""
    m = draw(0.3)
    new, old = I.mle_slope(m, LO, HI, n_boot=N_BOOT_T), I.mle_slope(m, LO, HI, bounds=OLD_BOUNDS, n_boot=N_BOOT_T)
    assert not new['at_bound'] and abs(new['alpha'] - 0.3) < 3 * new['gamma_err']
    if not old['at_bound']:
        assert new['alpha'] == pytest.approx(old['alpha'], abs=1e-6)


# ---- lower-edge diagnostic: a truncation limit far below the data must be flagged, a matched one must not ----
def _salpeter_window(lo_obs, hi_obs, n, seed=SEED):
    rng = np.random.default_rng(seed)
    b = 1.0 - 2.35
    u = rng.random(n)
    return (lo_obs ** b + u * (hi_obs ** b - lo_obs ** b)) ** (1.0 / b)


def test_loose_lower_limit_is_flagged():
    m = _salpeter_window(1.4, 2.3, 181)
    loose, tight = I.mle_slope(m, 0.2, n_boot=50), I.mle_slope(m, 1.4, n_boot=50)
    assert loose['lower_edge_loose'] and loose['lower_edge_p'] < 1e-6
    assert not tight['lower_edge_loose']
    assert I.lower_edge_warning(loose, 'default') and 'far below' in I.lower_edge_warning(loose, 'default')


def test_matched_limit_not_flagged_across_seeds():
    hits = sum(I.mle_slope(_salpeter_window(0.2, 3.0, 150, seed=s), 0.2, n_boot=20)['lower_edge_loose'] for s in range(40))
    assert hits <= 2        # nominal false-positive rate 1 % (0.4 expected of 40)


def test_warning_for_non_measured_source():
    ok = I.mle_slope(_salpeter_window(0.2, 3.0, 150), 0.2, n_boot=20)
    assert I.lower_edge_warning(ok, 'measured') is None
    assert "'default'" in I.lower_edge_warning(ok, 'default')
