"""
kinematics.py -- Stage 4: 3-D cluster map + proper-motion (residual) vectors (no UI code).

TERMINOLOGY
  Plx / e_Plx       : Gaia parallax and its error (mas). Distance d = 1000 / Plx (pc).
  sigma_d           : per-star distance error d*e_Plx/Plx. It is purely radial (sky positions are exact to ~mas), so a round
                      cluster is smeared into a "needle" along the line of sight.
  precision mode    : keep only stars with e_Plx/Plx <= KIN3D_MAX_FRAC (drops the stars that smear the map).
  shrink mode       : empirical-Bayes parallax: each parallax is pulled toward the weighted cluster parallax plx_c; the prior
                      width is tau = plx_c^2 * KIN3D_DEPTH_PC / 1000 (mas), weights are 1/e_Plx^2 (data) and 1/tau^2 (prior).
  raw mode          : d = 1000/Plx for every star (no filter, no shrinkage).
  Frame             : 'galactic' rotates ICRS (x, y, z) into Galactic axes (ICRS_TO_GAL); 'icrs' keeps equatorial axes.
  Centre            : subtract the median position so the cluster sits at the origin.
  Residual PM vector: (pmRA - median pmRA, pmDE - median pmDE), normalised to unit length for the 2-D arrow map
                      (direction only; magnitudes are the columns res_pmRA / res_pmDE in the CSV output).
  Elongation        : sqrt(largest / mean-of-other-two eigenvalues) of the 3-D position covariance; ~1 = round.
  implied_depth_pc  : sqrt(observed radial variance - variance expected from parallax errors alone) = true line-of-sight depth.

WORKFLOW
  member table -> drop rows without RA/Dec/Plx/pmRA/pmDE or Plx <= 0 -> unwrap RA across 0/360 -> residual PM vectors ->
  kin3d: (precision cut | shrinkage | raw) -> d = 1000/Plx -> (x, y, z) -> optional Galactic rotation -> shape diagnostics ->
  optional centring -> compute_kinematics() dict (the web app serialises it) / save_kinematics() CSVs
"""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd

# ===================== GLOBAL CONFIGURATION =====================
KIN3D_MODE = 'precision'        # 'precision' | 'shrink' | 'raw'
KIN3D_MAX_FRAC = 0.05           # precision mode: keep e_Plx/Plx <= this
KIN3D_DEPTH_PC = 5.0            # shrink mode: assumed cluster depth (pc) that sets the prior width tau
KIN3D_FRAME = 'galactic'        # 'galactic' | 'icrs'
KIN3D_CENTRE = True             # subtract the median position
RA_COLUMNS = ('RA_ICRS', 'RAJ2000', '_RAJ2000', 'ra', 'RA')               # first one found is used
DEC_COLUMNS = ('DE_ICRS', 'DEJ2000', '_DEJ2000', 'dec', 'DEC')
EPLX_COLUMNS = ('e_Plx', 'e_plx', 'parallax_error', 'plx_error')
STAR_TYPE_COLORS = {'Main Sequence': '#00FFFF', 'Pre-Main Sequence': '#BA8E23',
                    'White Dwarf': '#000000', 'Red Giant / Supergiant': '#FF0000'}
MIN_STARS_3D = 3                # minimum stars that must pass the distance filter
# --- velocities and dispersion (compute_velocities) ---
PM_TO_KMS = 4.74047             # km/s per (mas/yr * kpc) i.e. v = 4.74047 * mu[mas/yr] / plx[mas]
G_PC_KMS2_MSUN = 4.30091e-3     # gravitational constant in pc (km/s)^2 / Msun
VEL_PLX_MODE = 'star'           # 'star': v_i = k mu_i / plx_i (adds each star's parallax noise, as specified) | 'cluster': every star at the cluster parallax
EPSI_MAX = 1.0                  # keep astrometric_excess_noise (column 'epsi') < this (mas); skipped when the column is absent
EPSI_COLUMNS = ('epsi', 'astrometric_excess_noise')
RV_COLUMNS = ('RV', 'radial_velocity', 'RVDR3')       # Gaia RV (km/s) used for the perspective-expansion correction
MIN_RV_STARS = 3                # need at least this many RVs to trust the cluster radial velocity
PERSPECTIVE_CORRECTION = True
PERSPECTIVE_N_ITER = 4          # passes of the perspective correction (the velocity at the centre is a median of the corrected stars)
N_BOOT_KIN = 500                # bootstrap resamples for median v_out / v_az and for sigma_1D
KIN_BOOT_SEED = 42
PM_FLOOR_MAS_YR = 0.0           # default floor for a file whose epoch has no entry below (DR3: 0 = off; the DR3 value ~0.023 was never sourced, so it is not applied)
PM_FLOOR_BY_EPOCH = {2017.5: 0.0041}   # Gaia DR4 (epoch J2017.5): RMS of the DR4 quasar proper-motion systematics at >1 deg smoothing = 4.1 uas/yr (Hernandez+2026,
                                       # arXiv 2612.03167, Sect. 7.5 / Table 12; 3.2 at >10 deg, 3.5 at >5 deg). Cluster scales (< 1 deg) are NOT tabulated there
                                       # (angular covariance: its Appendix E, not read), so this is the sourced scale nearest to a cluster, not a cluster-scale value.
PM_ERR_INFLATION_BAND = (1.05, 1.3)    # DR4 formal uncertainties 'generally underestimated by a moderate factor, usually 1.05 to 1.3' (arXiv 2612.03167, Sect. 7.4);
                                       # larger for large astrometric_gof_al. Range for a sensitivity test with pm_err_inflation; never applied by itself.
PM_ERR_INFLATION = 1.0          # multiplies the catalogue e_pmRA / e_pmDE; 1 = as published. DR4 validation text: uncertainties can be underestimated by up to ~4x (calibrate with RUWE)
MIN_STARS_DISP = 8              # fewer stars than this -> no dispersion fit
DELTA_BIC_MIN = 10.0            # outlier mixture accepted only if BIC(single) - BIC(mixture) exceeds this
ETA_VIRIAL = 10.0               # sigma_vir^2 = G M / (eta r_hm) with the PROJECTED half-mass radius; eta ~ 10 for a Plummer-like cluster (Spitzer 1987; Fleck et al. 2006).
                                # With the 3-D radius (about 4/3 of the projected one) the same formula needs eta ~ 7.5
OUT_DIR = './starnest_output'     # only used by save_* helpers
# =================================================================

# Rotation matrix ICRS -> Galactic (Hipparcos/Gaia definition; ESA 1997, Hipparcos Catalogue Vol. 1, Eq. 1.5.11)
ICRS_TO_GAL = np.array([[-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
                        [0.4941094278755837, -0.4448296299600112, 0.7469822444972189],
                        [-0.8676661490190047, -0.1980763734312015, 0.4559837761750669]])


def require_columns(df: pd.DataFrame, cols) -> None:
    """ValueError that names every missing column (the web app shows the text)."""
    miss = [c for c in cols if c not in df]
    if miss:
        raise ValueError(f'Missing columns for this step: {miss}')


def kin3d(ra, dec, plx, eplx, mode=KIN3D_MODE, max_frac=KIN3D_MAX_FRAC, depth_pc=KIN3D_DEPTH_PC, frame=KIN3D_FRAME, centre=KIN3D_CENTRE):
    """3-D cluster map. sigma_d = d*e_Plx/Plx is purely radial (sky position is exact to ~mas) -> a round cluster becomes a needle
    along the line of sight. precision: keep e_Plx/Plx <= max_frac | shrink: empirical-Bayes parallax toward the cluster value
    (tau = plx_c^2*depth/1000) | raw: 1000/Plx for all. Mirrors kin3dCompute() in index.html."""
    n = len(ra)
    has_err = bool(np.isfinite(eplx).any() and (eplx > 0).any())
    ok_err = np.isfinite(eplx) & (eplx > 0)
    keep, plx_use, note = np.ones(n, bool), plx.copy(), ''
    if mode == 'precision':
        if not has_err:
            note = 'No e_Plx column in this file: precision cut skipped (raw 1/Plx).'
        else:
            keep = ok_err & (eplx / plx <= max_frac)
    elif mode == 'shrink':
        if not has_err:
            note = 'No e_Plx column in this file: shrinkage skipped (raw 1/Plx).'
        else:
            w = np.where(ok_err, 1.0 / np.where(ok_err, eplx, 1.0) ** 2, 0.0)
            pc = np.sum(w * plx) / w.sum()
            wt = 1.0 / (pc ** 2 * depth_pc / 1000.0) ** 2
            plx_use = np.where(ok_err, (plx * w + pc * wt) / (w + wt), plx)
    if keep.sum() < MIN_STARS_3D:
        raise ValueError(f'3D map: only {int(keep.sum())} stars pass the distance filter (mode {mode}). Loosen it or use another mode.')
    d = 1000.0 / plx_use[keep]
    a, b = np.radians(ra[keep]), np.radians(dec[keep])
    P = np.c_[d * np.cos(b) * np.cos(a), d * np.cos(b) * np.sin(a), d * np.sin(b)]
    if frame == 'galactic':
        P = P @ ICRS_TO_GAL.T
    med = np.median(P, axis=0)
    diag = None
    if len(P) >= 4:
        w_, v_ = np.linalg.eigh(np.cov((P - med).T, bias=True))
        los = med / np.linalg.norm(med)
        rest = max((w_[0] + w_[1]) / 2, 1e-12)
        diag = dict(major_sd_pc=math.sqrt(w_[2]), minor_sd_pc=math.sqrt(rest), elongation=math.sqrt(w_[2] / rest),
                    angle_to_los_deg=math.degrees(math.acos(min(1.0, abs(float(v_[:, 2] @ los))))))
        # Observed radial spread vs the spread parallax errors alone would produce (sigma_d = d*e_Plx/Plx, per star, RMS)
        C = np.cov(P.T, bias=True)
        rad = math.sqrt(max(float(los @ C @ los), 0.0))
        diag['radial_sd_pc'] = rad
        diag['transverse_sd_pc'] = math.sqrt(max((float(np.trace(C)) - rad ** 2) / 2, 0.0))
        if mode != 'shrink' and has_err:
            e_ok = ok_err[keep]
            if e_ok.any():
                sd_d = d[e_ok] * eplx[keep][e_ok] / plx_use[keep][e_ok]
                diag['expected_err_sd_pc'] = float(np.sqrt(np.mean(sd_d ** 2)))
                diag['implied_depth_pc'] = math.sqrt(max(rad ** 2 - diag['expected_err_sd_pc'] ** 2, 0.0))
    if centre:
        P = P - med
    return dict(keep=keep, P=P, d=d, frac=(eplx[keep] / plx[keep]),
                meta=dict(mode=mode, frame=frame, centred=bool(centre), max_frac=max_frac, depth_pc=depth_pc, n_used=int(keep.sum()),
                          n_dropped=int(n - keep.sum()), median_d_pc=float(np.median(d)), note=note, diag=diag))


def compute_kinematics(base: pd.DataFrame, mode=KIN3D_MODE, max_frac=KIN3D_MAX_FRAC, depth_pc=KIN3D_DEPTH_PC,
                       frame=KIN3D_FRAME, centre=KIN3D_CENTRE) -> dict:
    """Member table (needs RA, Dec, Plx, pmRA, pmDE; optional e_Plx, Star_Type) -> dict with 'meta', 'positions_3d', 'meta3d',
    'vectors_2d' (the structure the web app plots). Raises ValueError when the table cannot be used."""
    ra_k = next((k for k in RA_COLUMNS if k in base), None)
    de_k = next((k for k in DEC_COLUMNS if k in base), None)
    if ra_k is None or de_k is None:
        raise ValueError('No RA/Dec columns in the file.')
    require_columns(base, ('Plx', 'pmRA', 'pmDE'))
    d = base.dropna(subset=[ra_k, de_k, 'Plx', 'pmRA', 'pmDE'])
    d = d[d['Plx'] > 0]
    if d.empty:
        raise ValueError('No stars with valid RA/Dec, parallax and proper motion for the kinematics plots.')
    ra = d[ra_k].to_numpy(float)
    if ra.max() - ra.min() > 180:                       # cluster straddles RA = 0/360
        ra = np.where(ra < 180, ra + 360, ra)
    dec = d[de_k].to_numpy(float)
    eplx_k = next((k for k in EPLX_COLUMNS if k in d), None)
    eplx = d[eplx_k].to_numpy(float) if eplx_k else np.full(len(d), np.nan)
    res_ra, res_de = d['pmRA'].to_numpy(float) - np.median(d['pmRA']), d['pmDE'].to_numpy(float) - np.median(d['pmDE'])
    vn = np.hypot(res_ra, res_de)
    vn = np.where(vn < 1e-8, 1.0, vn)
    st = d['Star_Type'].tolist() if 'Star_Type' in d else ['Main Sequence'] * len(d)
    k3 = kin3d(ra, dec, d['Plx'].to_numpy(float), eplx, mode=mode, max_frac=max_frac, depth_pc=depth_pc, frame=frame, centre=centre)
    st3 = [st[i] for i in np.flatnonzero(k3['keep'])]
    col = lambda types: [STAR_TYPE_COLORS.get(t, 'gray') for t in types]
    return dict(
        meta=dict(n_in=len(base), n_used=len(d), n_dropped=len(base) - len(d)),
        positions_3d=dict(x=k3['P'][:, 0], y=k3['P'][:, 1], z=k3['P'][:, 2], d=k3['d'], frac=k3['frac'], color=col(st3), star_type=st3),
        meta3d=k3['meta'],
        vectors_2d=dict(ra=ra, dec=dec, u=res_ra / vn, v=res_de / vn, color=col(st), star_type=st,
                        center_ra=float(np.median(ra)), center_dec=float(np.median(dec)),
                        res_pmra=res_ra, res_pmde=res_de))


def sky_axes(ra, dec):
    """Unit vectors (east, north, away from the Sun) in ICRS axes at every position (deg); three arrays (n, 3)."""
    a, d = np.radians(np.atleast_1d(np.asarray(ra, float))), np.radians(np.atleast_1d(np.asarray(dec, float)))
    sa, ca, sd, cd = np.sin(a), np.cos(a), np.sin(d), np.cos(d)
    return np.stack([-sa, ca, np.zeros_like(a)], -1), np.stack([-sd * ca, -sd * sa, cd], -1), np.stack([cd * ca, cd * sa, sd], -1)


def tangent_offsets(ra, dec):
    """Offsets (radians) of each star from the cluster centre (median RA, Dec) on the plane of the sky: theta_x east, theta_y north.
    Exact projection of the star direction on that plane. The shortcut d(RA) cos(dec0) is 2 % wrong 9 deg from the centre of Melotte 111 and 11 % wrong 2 deg from a
    centre at declination 85; half a degree from a centre at middle declinations both agree to 0.2 %."""
    ra0, dec0 = np.median(ra), np.median(dec)
    da, d, d0 = np.radians(ra - ra0), np.radians(dec), np.radians(dec0)
    return np.cos(d) * np.sin(da), np.sin(d - d0) + 2.0 * np.cos(d) * np.sin(d0) * np.sin(da / 2.0) ** 2      # = sin d cos d0 - cos d sin d0 cos(da), without loss of digits


def perspective_correction(ra, dec, pmra, pmde, plx, rv_cluster):
    """Remove the apparent expansion / contraction that a cluster's radial motion imprints on its proper motions.
    TERMINOLOGY: rv_cluster = mean radial velocity (km/s, + = receding); theta = angular offset from the centre (rad); plx = parallax (mas).
    A star at offset theta from the centre direction moving with the common space velocity V has mu = (V_t - v_r*theta)/d, so the
    cluster looks like it is shrinking (v_r > 0) or expanding (v_r < 0) even if nothing moves internally. Delta_mu = -(v_r*plx/k)*theta.
    The second effect is geometric: the local (east, north) axes rotate with position and the cluster's tangential velocity (va, vd) leaks
    between components, scaled by tan(dec0). It needs no RV, so it is applied even when rv_cluster is not finite (radial term then 0).
    Both are computed without the small-angle approximation (first-order formulas: van Leeuwen 2009, A&A 497, 209), which left up to 0.4 km/s at the edge of Melotte 111.
    WORKFLOW: 1) (va, vd) = median k mu / plx, rv -> one space velocity V at the centre; 2) project V on the east / north axes of every star;
    3) Delta_mu = (plx/k) (projected - (va, vd)); 4) corrected mu = mu - Delta_mu; repeat with the corrected medians (PERSPECTIVE_N_ITER).
    Returns (pmra_corr, pmde_corr, delta_pmra, delta_pmde)."""
    rv = rv_cluster if np.isfinite(rv_cluster) else 0.0
    (e0, n0, r0), (e, n, _) = sky_axes(np.median(ra), np.median(dec)), sky_axes(ra, dec)
    d_x = d_y = np.zeros(len(plx))
    for _ in range(PERSPECTIVE_N_ITER):
        va, vd = np.median(PM_TO_KMS * (pmra - d_x) / plx), np.median(PM_TO_KMS * (pmde - d_y) / plx)
        space = va * e0[0] + vd * n0[0] + rv * r0[0]
        d_x, d_y = (plx / PM_TO_KMS) * (e @ space - va), (plx / PM_TO_KMS) * (n @ space - vd)
    return pmra - d_x, pmde - d_y, d_x, d_y


def decompose_out_az(tx, ty, vx, vy):
    """Split residual velocities into the component pointing away from the centre (v_out) and the counter-clockwise tangential one (v_az).
    TERMINOLOGY: r_hat = offset direction, phi_hat = r_hat rotated +90 deg; v_out = v . r_hat (expansion > 0), v_az = v . phi_hat (rotation).
    WORKFLOW: 1) unit vectors from the offsets (stars at the exact centre get 0); 2) dot products."""
    r = np.hypot(tx, ty)
    r = np.where(r < 1e-12, np.inf, r)
    rx, ry = tx / r, ty / r
    return vx * rx + vy * ry, -vx * ry + vy * rx


def _boot_median(x, n_boot, rng):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    return float(np.median(x)), float(np.std(np.median(x[idx], axis=1), ddof=1))


def _nll_disp(theta, V, C, mixture):
    """Negative log-likelihood of 2-D velocities with per-star covariance (Walker et al. 2006, extended to 2-D, isotropic intrinsic sigma).
    params: mu_x, mu_y, ln sigma [, logit f_out, ln sigma_out]. Each star: N2(v - mu; sigma^2 I + C_i); the outlier component is a broad
    N2 with sigma_out^2 I + C_i around the same mean."""
    mx, my, ls = theta[0], theta[1], theta[2]
    dv = V - np.array([mx, my])

    def lnN(sig2):
        a, b, c = C[:, 0, 0] + sig2, C[:, 0, 1], C[:, 1, 1] + sig2
        det = a * c - b * b
        q = (c * dv[:, 0] ** 2 - 2 * b * dv[:, 0] * dv[:, 1] + a * dv[:, 1] ** 2) / det
        return -0.5 * q - 0.5 * np.log(det) - np.log(2 * np.pi)
    ll = lnN(np.exp(2 * ls))
    if mixture:
        f = 1.0 / (1.0 + np.exp(-theta[3]))
        ll = np.logaddexp(np.log1p(-f) + ll, np.log(f) + lnN(np.exp(2 * theta[4])))
    return -float(np.sum(ll))


def fit_dispersion(V, C, mixture: bool = False, x0_sigma: float | None = None) -> dict:
    """Maximum-likelihood mean velocity and intrinsic 1-D dispersion.
    TERMINOLOGY: V = (n,2) velocities (km/s); C = (n,2,2) per-star measurement covariance; sigma = intrinsic 1-D dispersion (the same
    along both axes); mixture adds a broad outlier population (fraction f, width sigma_out).
    WORKFLOW: 1) start from the measured scatter; 2) Nelder-Mead on the NLL; 3) report mean, sigma, (f, sigma_out), NLL and BIC."""
    from scipy.optimize import minimize
    n = len(V)
    s0 = x0_sigma if x0_sigma is not None else max(0.05, float(np.sqrt(max(np.var(V, axis=0).mean() - np.mean(C[:, [0, 1], [0, 1]]), 0.01))))
    x0 = [float(np.median(V[:, 0])), float(np.median(V[:, 1])), np.log(s0)] + ([-2.0, np.log(5 * s0 + 1.0)] if mixture else [])
    r = minimize(_nll_disp, x0, args=(V, C, mixture), method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-8, maxiter=4000))
    k = len(x0)
    out = dict(mu_x=float(r.x[0]), mu_y=float(r.x[1]), sigma=float(np.exp(r.x[2])), nll=float(r.fun), n_par=k,
               bic=float(2 * r.fun + k * np.log(n)), converged=bool(r.success))
    if mixture:
        f_out, s_out = float(1.0 / (1.0 + np.exp(-r.x[3]))), float(np.exp(r.x[4]))
        if s_out < out['sigma']:                                   # labels swapped: 'sigma' must be the narrow (cluster) component
            out['sigma'], s_out, f_out = s_out, out['sigma'], 1.0 - f_out
        out.update(f_out=f_out, sigma_out=s_out)
    return out


def virial_sigma(mass_msun: float, r_hm_pc: float, eta: float = ETA_VIRIAL) -> float:
    """Virial 1-D velocity dispersion sigma = sqrt(G M / (eta r_hm)).
    TERMINOLOGY: M = cluster mass (Msun, e.g. M_T from binaries.cluster_mass); r_hm = projected half-mass radius (pc), as half_number_radius_pc returns it; eta ~ 10 (structure factor, configurable).
    Comparing it with the measured sigma_1D tells whether the cluster is bound (measured ~ virial) or expanding / supervirial (measured >> virial)."""
    if mass_msun <= 0 or r_hm_pc <= 0 or eta <= 0:
        raise ValueError('mass, r_hm and eta must be positive.')
    return float(np.sqrt(G_PC_KMS2_MSUN * mass_msun / (eta * r_hm_pc)))


def half_number_radius_pc(ra, dec, d_pc) -> float:
    """Projected half-number radius (pc): median angular distance from the centre x distance. A proxy for r_hm when masses are not weighted
    (3-D r_hm ~ 4/3 x projected for a spherical cluster; the caller decides)."""
    tx, ty = tangent_offsets(ra, dec)
    return float(np.median(np.hypot(tx, ty)) * d_pc)


def compute_velocities(base: pd.DataFrame, eta: float = ETA_VIRIAL, plx_mode: str = VEL_PLX_MODE, epsi_max: float | None = EPSI_MAX,
                       perspective: bool = PERSPECTIVE_CORRECTION, mass_msun: float | None = None, n_boot: int = N_BOOT_KIN,
                       seed: int = KIN_BOOT_SEED, pm_floor: float | None = None, pm_err_inflation: float = PM_ERR_INFLATION,
                       epoch: float | None = None, pm_err_inflation_ruwe: bool = False) -> dict:
    """Tangential velocities, outward / azimuthal motion and the intrinsic velocity dispersion of a member table.
    TERMINOLOGY: v = k mu / plx (km/s); v_out / v_az = residual velocity along / around the direction from the cluster centre; sigma_1D =
    intrinsic 1-D dispersion by maximum likelihood with each star's own error covariance; mixture = broad outlier component accepted when it
    lowers BIC by > DELTA_BIC_MIN (binaries and non-members inflate sigma if forced into one Gaussian).
    WORKFLOW: 1) drop rows lacking astrometry; apply epsi < epsi_max when the column exists; 2) cluster RV from Gaia RVs -> perspective
    correction of the PMs (skipped and reported when fewer than MIN_RV_STARS RVs); 3) v = k mu / plx (star or cluster parallax);
    4) per-star 2x2 velocity covariance from e_pm and e_plx; 5) median v_out and v_az of the residual velocities with bootstrap errors;
    6) ML fit with one Gaussian and with the outlier mixture, choose by delta-BIC; 7) sigma error by bootstrap of the chosen model;
    8) optional virial sigma if mass_msun is given.
    SYSTEMATICS (pm_floor, mas/yr; pm_err_inflation; pm_err_inflation_ruwe): pm_floor=None takes PM_FLOOR_BY_EPOCH[epoch] (DR4: 0.0041; otherwise 0). The inflation
    multiplies each star's PM error before step 4; pm_err_inflation_ruwe=True additionally multiplies by max(1, RUWE) per star (a convention, RUWE being a normalised
    residual; NOT a published DR4 prescription; off by default). The floor is a spatially
    CORRELATED systematic (constant over a cluster-sized patch), so it does not enter sigma_1D or v_out (both are measured relative to the cluster
    mean); it is reported as an uncertainty on the cluster MEAN velocity (sys_mean_kms) and, as a worst case, sigma_1d_floor_indep_kms refits sigma with
    the floor added in quadrature to every star as if it were independent (this can only lower sigma: a bound, not an estimate)."""
    need = ['RA_ICRS', 'DE_ICRS', 'Plx', 'pmRA', 'pmDE', 'e_pmRA', 'e_pmDE', 'e_Plx']
    require_columns(base, need)
    d0 = base.dropna(subset=need)
    d0 = d0[d0['Plx'] > 0]
    notes = []
    epsi_k = next((k for k in EPSI_COLUMNS if k in d0), None)
    if epsi_max is not None and epsi_k is not None:
        d0 = d0[d0[epsi_k] < epsi_max]
    elif epsi_max is not None:
        notes.append('no astrometric_excess_noise (epsi) column: EPSI_MAX cut skipped')
    if len(d0) < MIN_STARS_DISP:
        raise ValueError(f'Only {len(d0)} usable stars; need >= {MIN_STARS_DISP} for a velocity dispersion.')
    ra, dec = d0['RA_ICRS'].to_numpy(float), d0['DE_ICRS'].to_numpy(float)
    if ra.max() - ra.min() > 180:
        ra = np.where(ra < 180, ra + 360, ra)
    plx, e_plx = d0['Plx'].to_numpy(float), d0['e_Plx'].to_numpy(float)
    pmra, pmde = d0['pmRA'].to_numpy(float), d0['pmDE'].to_numpy(float)
    infl = np.full(len(d0), float(pm_err_inflation))
    if pm_err_inflation_ruwe and 'RUWE' in d0:
        infl = infl * np.maximum(1.0, np.nan_to_num(d0['RUWE'].to_numpy(float), nan=1.0))   # per-star: errors scale with RUWE where RUWE > 1
    e_ra, e_de = d0['e_pmRA'].to_numpy(float) * infl, d0['e_pmDE'].to_numpy(float) * infl

    rv_k = next((k for k in RV_COLUMNS if k in d0), None)
    rv_c, n_rv = float('nan'), 0
    if perspective and rv_k is not None:
        rv = d0[rv_k].to_numpy(float)
        ok = np.isfinite(rv)
        n_rv = int(ok.sum())
        if n_rv >= MIN_RV_STARS:
            rv_c = float(np.median(rv[ok]))                       # median: a few binaries with wild RVs must not drive the correction
        else:
            notes.append(f'only {n_rv} Gaia RVs (< {MIN_RV_STARS}): perspective correction skipped for the radial term (projection term applied)')
    elif perspective:
        notes.append('no RV column: perspective correction skipped for the radial term (projection term applied)')
    if perspective:
        pmra, pmde, _, _ = perspective_correction(ra, dec, pmra, pmde, plx, rv_c)

    plx_c = float(np.median(plx))
    plx_use = plx if plx_mode == 'star' else np.full_like(plx, plx_c)
    vx, vy = PM_TO_KMS * pmra / plx_use, PM_TO_KMS * pmde / plx_use
    C = np.zeros((len(d0), 2, 2))
    kk = PM_TO_KMS / plx_use
    C[:, 0, 0], C[:, 1, 1] = (kk * e_ra) ** 2, (kk * e_de) ** 2
    if plx_mode == 'star':                                        # parallax error moves both components together -> off-diagonal covariance
        C[:, 0, 0] += (vx / plx_use * e_plx) ** 2
        C[:, 1, 1] += (vy / plx_use * e_plx) ** 2
        C[:, 0, 1] = C[:, 1, 0] = vx * vy / plx_use ** 2 * e_plx ** 2
    V = np.column_stack([vx, vy])

    rng = np.random.default_rng(seed)
    tx, ty = tangent_offsets(ra, dec)
    res_x, res_y = vx - np.median(vx), vy - np.median(vy)
    v_out, v_az = decompose_out_az(tx, ty, res_x, res_y)
    m_out, e_out = _boot_median(v_out, n_boot, rng)
    m_az, e_az = _boot_median(v_az, n_boot, rng)

    f1 = fit_dispersion(V, C, mixture=False)
    f2 = fit_dispersion(V, C, mixture=True)
    use_mix = (f1['bic'] - f2['bic']) > DELTA_BIC_MIN and f2['converged']
    best, key = (f2, True) if use_mix else (f1, False)
    idx = rng.integers(0, len(V), size=(max(50, n_boot // 5), len(V)))
    boots = []
    for i in idx:                                                 # bootstrap the chosen model (fewer draws: each is an optimisation)
        try:
            boots.append(fit_dispersion(V[i], C[i], mixture=key, x0_sigma=best['sigma'])['sigma'])
        except Exception:
            continue
    sig_err = float(np.std(boots, ddof=1)) if len(boots) > 5 else float('nan')
    floor = float(PM_FLOOR_BY_EPOCH.get(epoch, PM_FLOOR_MAS_YR) if pm_floor is None else pm_floor)
    sys_mean = float(PM_TO_KMS * floor / plx_c) if floor > 0 else 0.0
    sig_floor = float('nan')
    if floor > 0:                                                 # worst case: floor treated as an independent per-star error
        Cf = C.copy()
        Cf[:, 0, 0] += (kk * floor) ** 2
        Cf[:, 1, 1] += (kk * floor) ** 2
        try:
            sig_floor = float(fit_dispersion(V, Cf, mixture=key, x0_sigma=best['sigma'])['sigma'])
        except Exception:
            notes.append('sigma refit with the floor did not converge')
    out = dict(n=len(d0), epoch=epoch, pm_floor_mas_yr=floor, pm_err_inflation=float(pm_err_inflation), pm_err_inflation_ruwe=bool(pm_err_inflation_ruwe), sys_mean_kms=sys_mean,
               sigma_1d_floor_indep_kms=sig_floor, rv_cluster_kms=rv_c, n_rv=n_rv, plx_mode=plx_mode, plx_cluster_mas=plx_c, notes=notes,
               v_out_kms=m_out, v_out_err=e_out, v_az_kms=m_az, v_az_err=e_az,
               sigma_1d_kms=best['sigma'], sigma_1d_err=sig_err, mixture_used=bool(use_mix), delta_bic=float(f1['bic'] - f2['bic']),
               single=f1, mixture=f2, mean_vx_kms=best['mu_x'], mean_vy_kms=best['mu_y'],
               median_meas_err_kms=float(np.median(np.sqrt(0.5 * (C[:, 0, 0] + C[:, 1, 1])))))
    if mass_msun:
        r_hn = half_number_radius_pc(ra, dec, 1000.0 / plx_c)
        out.update(r_hn_pc=r_hn, sigma_vir_kms=virial_sigma(mass_msun, r_hn, eta), mass_msun=float(mass_msun), eta=eta)
    return out


def save_kinematics(res: dict, tag: str, out_dir: str = OUT_DIR) -> dict:
    """Write the 3-D positions and 2-D residual vectors as CSV (index=False)."""
    os.makedirs(out_dir, exist_ok=True)
    p3, v2 = res['positions_3d'], res['vectors_2d']
    f3 = os.path.join(out_dir, f'{tag}_kinematics_3d.csv')
    pd.DataFrame({'x_pc': p3['x'], 'y_pc': p3['y'], 'z_pc': p3['z'], 'd_pc': p3['d'], 'eplx_over_plx': p3['frac'],
                  'Star_Type': p3['star_type']}).to_csv(f3, index=False)
    f2 = os.path.join(out_dir, f'{tag}_kinematics_pm_vectors.csv')
    pd.DataFrame({'RA': v2['ra'], 'Dec': v2['dec'], 'res_pmRA': v2['res_pmra'], 'res_pmDE': v2['res_pmde'],
                  'u_unit': v2['u'], 'v_unit': v2['v'], 'Star_Type': v2['star_type']}).to_csv(f2, index=False)
    return {'positions_3d': f3, 'pm_vectors': f2}
