"""Phase 6 preparation: put DR3 and DR4 of every cluster on the SAME circle of sky, resolve half-widths, write the CLI config.

TERMINOLOGY
  cone            = circle on the sky (centre RA/Dec, radius) that an archive query returned. Two releases are comparable only on the same cone.
  common circle   = the largest circle contained in BOTH cones. Two circles (radii r1, r2, centres separated by d, all in arcmin):
                    d + r2 <= r1 -> circle 2 is inside circle 1 -> common = circle 2 (and vice versa);
                    d >= r1 + r2 -> no overlap -> error;  otherwise radius (r1 + r2 - d) / 2, centre on the line between the centres.
  clip            = keep only the rows inside the common circle (columns untouched, index=False).
  frozen rule     = CMD-independent half-width rule fixed before any CMD result (identical to halfwidth_rule.py):
                    window = median(Plx) +/- max(K_SIGMA * 1.4826 * MAD, K_ERR_FLOOR * median e_Plx) over pass-1 members; half_width = farthest
                    window edge from the literature distance, rounded up to ROUND_PC.
  pass 1          = GMM-only run with an almost-open distance window, used only to get members for the frozen rule.
WORKFLOW (stages; run in this order, or --stage all)
  clip       1) read every dr3_csv / dr4_csv; 2) cone = configured or estimated; 3) common circle; 4) write clipped files + clip_report.csv
  pass1      write config.pass1.yaml (DR4, GMM only) for clusters whose half_width is null; run it with the CLI
  halfwidth  apply the frozen rule to the pass-1 members -> halfwidths.resolved.csv
  config     write config.phase6.yaml: runs <Cluster>__DR3 and <Cluster>__DR4, same window / age / [M/H], only the release differs
USAGE  python phase6_kit/phase6_prepare.py --stage all [--table phase6_kit/clusters.phase6.yaml]
"""
# ===================== GLOBAL CONFIGURATION =====================
import argparse
import io
import math
import os
import sys

import numpy as np
import pandas as pd
import yaml

TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'clusters.phase6.yaml')
RA_NAMES, DEC_NAMES = ('ra', 'RA_ICRS'), ('dec', 'DE_ICRS')        # Archive / VizieR names
MIN_ROWS_FOR_CONE = 50                 # fewer rows than this: the cone estimate is meaningless -> error
HULL_ITER = 20000                      # Badoiu-Clarkson iterations on the hull vertices (centre accuracy ~ 1 / sqrt(iterations))
K_SIGMA, K_ERR_FLOOR, ROUND_PC = 3.0, 3.0, 10.0          # frozen half-width rule (do not edit after seeing a CMD result)
MIN_COMMON_FRACTION = 0.5              # warn if the common circle is smaller than this fraction of the smaller cone
PASS1_NAME = '__pass1'
STEPS = ['gmm', 'cmd', 'imf', 'binaries', 'velocities', 'dynamics', 'isofit']
# photsys, ext_law and dust_distance_corr are pinned to the set-up the gate was registered with (EDR3 passbands for BOTH releases, constant extinction
# ratios, total SFD column); the app itself now uses gaiaDR4 for DR4 files, colour-dependent ratios and a distance-scaled SFD value
RUN_DEFAULTS = dict(gmm={'cutoff': 0.5}, cmd={'ebv_mode': 'center', 'allow_network': True, 'iso_extinction': 'reddened', 'photsys': 'gaiaEDR3', 'ext_law': 'fixed', 'dust_distance_corr': False}, imf={'method': 'mle'},
                    binaries={'f_bin': 0.5, 'n_mc': 50}, velocities={'n_boot': 500}, dynamics={'n_random': 100, 'orbit': True}, isofit={'dust_source': 'sfd'})
# ================================================================


# ---------- geometry (sphere; angles in degrees, results in arcmin) ----------
def _unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)


def _radec(v):
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v)
    return float(np.degrees(np.arctan2(v[1], v[0])) % 360.0), float(np.degrees(np.arcsin(np.clip(v[2], -1, 1))))


def sep_arcmin(ra1, dec1, ra2, dec2):
    """Great-circle separation (arcmin); works on arrays. Uses the atan2 form, stable at small angles."""
    a, b = _unit(ra1, dec1), _unit(ra2, dec2)
    cross = np.linalg.norm(np.cross(a, b), axis=-1)
    dot = np.sum(a * b, axis=-1)
    return np.degrees(np.arctan2(cross, dot)) * 60.0


def estimate_cone(ra, dec):
    """Smallest circle (approx.) containing every point: returns (ra0, dec0, radius_arcmin). The radius is the EXACT max distance from the found
    centre, so every row is inside; it can only under-estimate the cone that was queried (the edge may hold no star exactly on the boundary)."""
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    ok = np.isfinite(ra) & np.isfinite(dec)
    ra, dec = ra[ok], dec[ok]
    if len(ra) < MIN_ROWS_FOR_CONE:
        raise ValueError(f'only {len(ra)} usable rows: cannot estimate a cone')
    v = _unit(ra, dec)
    c0 = v.mean(axis=0)
    c0 /= np.linalg.norm(c0)
    e1 = np.cross(c0, [0, 0, 1.0])
    e1 = e1 / np.linalg.norm(e1) if np.linalg.norm(e1) > 1e-9 else np.array([1.0, 0, 0])
    e2 = np.cross(c0, e1)
    P = np.stack([v @ e1, v @ e2], axis=1)                      # orthographic plane (fine up to a few degrees)
    try:
        from scipy.spatial import ConvexHull
        P = P[ConvexHull(P).vertices]
    except Exception:
        pass
    c = P[0].copy()
    for i in range(1, HULL_ITER):                               # Badoiu-Clarkson: step toward the farthest point
        far = P[np.argmax(((P - c) ** 2).sum(axis=1))]
        c += (far - c) / (i + 1)
    centre = c0 * math.sqrt(max(0.0, 1 - c @ c)) + c[0] * e1 + c[1] * e2
    r_a, d_a = _radec(centre)
    return r_a, d_a, float(sep_arcmin(ra, dec, r_a, d_a).max())


def common_circle(c1, c2, safety=1.0):
    """c = (ra, dec, radius_arcmin). Returns dict(ra, dec, radius_arcmin, relation, separation_arcmin). Raises ValueError when no overlap."""
    (ra1, de1, r1), (ra2, de2, r2) = c1, c2
    d = float(sep_arcmin(ra1, de1, ra2, de2))
    if d + r2 <= r1:
        out = dict(ra=ra2, dec=de2, radius_arcmin=r2, relation='second_inside_first')
    elif d + r1 <= r2:
        out = dict(ra=ra1, dec=de1, radius_arcmin=r1, relation='first_inside_second')
    elif d >= r1 + r2:
        raise ValueError(f'cones do not overlap (centres {d:.1f} arcmin apart, radii {r1:.1f} + {r2:.1f})')
    else:
        rc = (r1 + r2 - d) / 2.0
        t = math.radians((r1 - rc) / 60.0)                       # distance of the new centre from c1 along the great circle c1 -> c2
        a, b = _unit(ra1, de1), _unit(ra2, de2)
        w = b - (a @ b) * a
        w /= np.linalg.norm(w)
        ra_c, de_c = _radec(math.cos(t) * a + math.sin(t) * w)
        out = dict(ra=ra_c, dec=de_c, radius_arcmin=rc, relation='lens')
    out['radius_arcmin'] *= safety
    out['separation_arcmin'] = d
    return out


# ---------- the frozen half-width rule ----------
def frozen_halfwidth(plx, e_plx, d_lit_pc, k_sigma=K_SIGMA, k_floor=K_ERR_FLOOR, round_pc=ROUND_PC) -> dict:
    """Identical to halfwidth_rule.py. plx, e_plx in mas (pass-1 members); returns the row dict, half_width in pc."""
    p, e = np.asarray(plx, float), np.asarray(e_plx, float)
    p, e = p[np.isfinite(p)], e[np.isfinite(e)]
    med = float(np.median(p))
    sig = float(1.4826 * np.median(np.abs(p - med)))
    delta = max(k_sigma * sig, k_floor * float(np.median(e)))
    if med - delta <= 0:
        raise ValueError('parallax window reaches zero: pass-1 members are too few or too noisy for the rule')
    d_far, d_near = 1000.0 / (med - delta), 1000.0 / (med + delta)
    hw = float(math.ceil(max(abs(d_far - d_lit_pc), abs(d_near - d_lit_pc)) / round_pc) * round_pc)
    return dict(n_pass1=int(len(p)), plx_median=med, plx_robust_sigma=sig, plx_err_median=float(np.median(e)), delta_plx=delta,
                floor_binding=bool(k_floor * float(np.median(e)) > k_sigma * sig), d_near_pc=d_near, d_far_pc=d_far, distance_lit=float(d_lit_pc), half_width=hw)


# ---------- file helpers ----------
def _gr():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    from starnest import gaia_release as GR
    return GR


def read_raw(path: str) -> pd.DataFrame:
    """Raw CSV as exported (first table only), nothing renamed or coerced: clipping must not change the schema."""
    GR = _gr()
    text, _ = GR.first_table(GR._read_bytes(path))
    return pd.read_csv(io.StringIO(text), low_memory=False)


def radec_columns(df: pd.DataFrame):
    ra = next((c for c in RA_NAMES if c in df.columns), None)
    de = next((c for c in DEC_NAMES if c in df.columns), None)
    if ra is None or de is None:
        raise ValueError(f'no RA/Dec columns among {RA_NAMES} / {DEC_NAMES}')
    return ra, de


def load_table(path: str) -> dict:
    cfg = yaml.safe_load(open(path, encoding='utf-8'))
    d = dict(data_dir='data', out_dir='phase6', dr3_plx_zp_mas=-0.017, pass1_fraction=0.96, clip_safety=0.995)
    d.update(cfg.get('defaults') or {})
    names = [c['name'] for c in cfg['clusters']]
    if len(set(names)) != len(names) or any(' ' in n for n in names):
        raise ValueError('cluster names must be unique and contain no spaces')
    for c in cfg['clusters']:
        for k in ('name', 'dr3_csv', 'dr4_csv', 'distance_lit', 'logAge'):
            if c.get(k) is None:
                raise ValueError(f"cluster {c.get('name')}: '{k}' is required")
        c.setdefault('half_width', None)
        c.setdefault('mh', 0.0)
    cfg['defaults'] = d
    return cfg


# ---------- stages ----------
def stage_clip(cfg: dict, root: str) -> pd.DataFrame:
    D = cfg['defaults']
    out_dir = os.path.join(root, D['out_dir'], 'data_common')
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for c in cfg['clusters']:
        row = dict(cluster=c['name'], status='ok', note='')
        try:
            dfs, cones = {}, {}
            for rel, key in (('DR3', 'dr3_csv'), ('DR4', 'dr4_csv')):
                path = os.path.join(root, D['data_dir'], c[key])
                if not os.path.exists(path):
                    raise FileNotFoundError(path)
                df = read_raw(path)
                ra, de = radec_columns(df)
                comp = _gr().completeness_check(df)
                if comp['at_row_cap'] and not c.get('accept_row_cap'):
                    raise ValueError(f"{rel} file has exactly {comp['n_rows']} rows = a query row cap: the export is truncated (an arbitrary part of the sky). "
                                     'Re-export without a row limit (async archive job), or set accept_row_cap: true if this count is genuine')
                row[f'{rel}_file_suspect'] = comp['suspect']
                if comp['suspect'] and not comp['at_row_cap']:
                    row['note'] += f"{rel}: {comp['reason']}; "
                given = c.get('cone_' + rel.lower())
                if given:
                    cone, how = (float(given['ra']), float(given['dec']), float(given['radius_arcmin'])), 'configured'
                    inside = sep_arcmin(df[ra].to_numpy(float), df[de].to_numpy(float), cone[0], cone[1])
                    if np.nanmax(inside) > cone[2] * 1.001:
                        raise ValueError(f'{rel}: rows lie {np.nanmax(inside):.2f} arcmin from the configured centre, beyond radius {cone[2]} -> wrong cone in the table')
                else:
                    cone, how = estimate_cone(df[ra], df[de]), 'estimated'
                dfs[rel], cones[rel] = (df, ra, de), cone
                row.update({f'{rel}_n_in': len(df), f'{rel}_cone_ra': cone[0], f'{rel}_cone_dec': cone[1], f'{rel}_cone_r_arcmin': cone[2], f'{rel}_cone_source': how})
            cc = common_circle(cones['DR3'], cones['DR4'], D['clip_safety'])
            row.update(common_ra=cc['ra'], common_dec=cc['dec'], common_r_arcmin=cc['radius_arcmin'], centre_sep_arcmin=cc['separation_arcmin'], relation=cc['relation'])
            small = min(cones['DR3'][2], cones['DR4'][2])
            if cc['radius_arcmin'] < MIN_COMMON_FRACTION * small:
                row['note'] += f"common circle only {cc['radius_arcmin'] / small:.0%} of the smaller cone: re-export on identical cones; "
            if 'estimated' in (row['DR3_cone_source'], row['DR4_cone_source']):
                row['note'] += 'cone(s) estimated from the data (give cone_dr3/cone_dr4 for exact clipping); '
            if abs(float(c.get('mh', 0.0))) == 0.0:
                row['note'] += '[M/H]=0.0 assumed: confirm; '
            for rel in ('DR3', 'DR4'):
                df, ra, de = dfs[rel]
                keep = sep_arcmin(df[ra].to_numpy(float), df[de].to_numpy(float), cc['ra'], cc['dec']) <= cc['radius_arcmin']
                df.loc[keep].to_csv(os.path.join(out_dir, f"{c['name']}_{rel}.csv"), index=False)
                row[f'{rel}_n_out'] = int(keep.sum())
            ratio = row['DR4_n_out'] / max(row['DR3_n_out'], 1)
            if not 0.7 < ratio < 1.5:
                row['note'] += f'DR4/DR3 row ratio {ratio:.2f} after clipping (expected ~1: a row cap or a magnitude cut differs); '
        except Exception as e:                                    # one bad cluster must not stop the others
            row.update(status='failed', note=f'{type(e).__name__}: {e}')
        rows.append(row)
    rep = pd.DataFrame(rows)
    rep.to_csv(os.path.join(root, D['out_dir'], 'clip_report.csv'), index=False)
    return rep


def _run_cfg(name, csv, release, c, hw, D, steps, zp=None):
    gmm = dict(distance_lit=c['distance_lit'], half_width=hw)
    cmd = dict(age=c['logAge'], metallicity=c['mh'])
    run = dict(name=name, csv=csv, release=release)
    if release == 'DR3' and zp:
        gmm['plx_zp'] = cmd['plx_zp'] = zp
    run['gmm'], run['cmd'] = gmm, cmd
    return run


def stage_pass1(cfg: dict, root: str) -> str | None:
    D = cfg['defaults']
    runs = []
    for c in cfg['clusters']:
        if c['half_width'] is None and os.path.exists(os.path.join(root, D['out_dir'], 'data_common', f"{c['name']}_DR4.csv")):
            hw = round(D['pass1_fraction'] * c['distance_lit'], 1)
            r = _run_cfg(c['name'] + PASS1_NAME, f"data_common/{c['name']}_DR4.csv", 'DR4', c, hw, D, ['gmm'])
            r['plx_correction'] = 'none'                          # the frozen rule was defined on raw parallax members
            runs.append(r)
    if not runs:
        return None
    path = os.path.join(root, D['out_dir'], 'config.pass1.yaml')
    yaml.safe_dump(dict(output_dir=os.path.abspath(os.path.join(root, D['out_dir'], 'out_pass1')), steps=['gmm'], defaults=dict(gmm={'cutoff': 0.5}), clusters=runs), open(path, 'w'), sort_keys=False)
    return path


def stage_halfwidth(cfg: dict, root: str) -> pd.DataFrame:
    D = cfg['defaults']
    rows = []
    for c in cfg['clusters']:
        if c['half_width'] is None and os.path.exists(os.path.join(root, D['out_dir'], 'out_pass1', c['name'] + PASS1_NAME, 'members.csv')):
            m = pd.read_csv(os.path.join(root, D['out_dir'], 'out_pass1', c['name'] + PASS1_NAME, 'members.csv'))
            rows.append(dict(cluster=c['name'], **frozen_halfwidth(m['Plx'], m['e_Plx'], c['distance_lit'])))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(root, D['out_dir'], 'halfwidths.resolved.csv'), index=False)
    return df


def resolved_halfwidths(cfg: dict, root: str) -> dict:
    p = os.path.join(root, cfg['defaults']['out_dir'], 'halfwidths.resolved.csv')
    return dict(zip(*[pd.read_csv(p)[k] for k in ('cluster', 'half_width')])) if os.path.exists(p) else {}


def stage_config(cfg: dict, root: str) -> str:
    D = cfg['defaults']
    res = resolved_halfwidths(cfg, root)
    runs = []
    for c in cfg['clusters']:
        hw = c['half_width'] if c['half_width'] is not None else res.get(c['name'])
        if hw is None:
            raise SystemExit(f"{c['name']}: half_width is null and no resolved value: run --stage pass1, the CLI on config.pass1.yaml, then --stage halfwidth")
        for rel in ('DR3', 'DR4'):
            runs.append(_run_cfg(f"{c['name']}__{rel}", f"data_common/{c['name']}_{rel}.csv", rel, c, float(hw), D, STEPS, zp=D['dr3_plx_zp_mas']))
    path = os.path.join(root, D['out_dir'], 'config.phase6.yaml')
    yaml.safe_dump(dict(output_dir=os.path.abspath(os.path.join(root, D['out_dir'], 'out')), steps=STEPS, defaults=RUN_DEFAULTS, clusters=runs), open(path, 'w'), sort_keys=False)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--stage', choices=['clip', 'pass1', 'halfwidth', 'config', 'all'], default='all')
    ap.add_argument('--table', default=TABLE)
    ap.add_argument('--root', default=os.getcwd(), help='StarNest root (data_dir and out_dir are relative to it)')
    a = ap.parse_args(argv)
    cfg = load_table(a.table)
    os.makedirs(os.path.join(a.root, cfg['defaults']['out_dir']), exist_ok=True)
    pd.set_option('display.width', 220, 'display.max_columns', 30)
    st = a.stage
    if st in ('clip', 'all'):
        rep = stage_clip(cfg, a.root)
        cols = ['cluster', 'status', 'DR3_n_in', 'DR4_n_in', 'DR3_n_out', 'DR4_n_out', 'common_r_arcmin', 'centre_sep_arcmin', 'note']
        print(rep[[c for c in cols if c in rep]].round(2).to_string(index=False))
        if (rep['status'] == 'failed').any() and st == 'all':
            print('\nsome clusters failed to clip (missing / wrong files): they are left out below; fix and re-run.')
    if st in ('pass1', 'all'):
        p = stage_pass1(cfg, a.root)
        if p:
            print(f'\nhalf_width is null for some clusters. Run:\n  python -m starnest run {p}\n  python phase6_kit/phase6_prepare.py --stage halfwidth\n  python phase6_kit/phase6_prepare.py --stage config')
    if st == 'halfwidth':
        print(stage_halfwidth(cfg, a.root).round(4).to_string(index=False))
    if st == 'config' or (st == 'all' and not any(c['half_width'] is None for c in cfg['clusters'])):
        ok = pd.read_csv(os.path.join(a.root, cfg['defaults']['out_dir'], 'clip_report.csv'))
        bad = set(ok.loc[ok['status'] == 'failed', 'cluster'])
        cfg['clusters'] = [c for c in cfg['clusters'] if c['name'] not in bad]
        print('\nwrote', stage_config(cfg, a.root), '(skipped: %s)' % (sorted(bad) or 'none'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
