"""Proper motion, parallax and distance of a cluster from the catalogue of Hunt & Reffert (2023), as start values for membership.py.

TERMINOLOGY: VizieR = catalogue service of the CDS; J/A+A/673/A114 = the catalogue of 7167 clusters found in Gaia DR3.
WORKFLOW: 1) ask VizieR for the name (internet and the package astroquery needed); 2) print the values.
EXAMPLE: python literature_lookup.py UPK_185

ONE FILE, NOTHING ELSE OF STARNEST NEEDED: copy it, install the packages, run it.
  pip install numpy pandas        # optional: astroquery (E(B-V) from IRSA, literature lookup)
  python literature_lookup.py --help            all options;  in Python or a notebook:  from literature_lookup import run
Settings: RUN SETTINGS (your data) and METHOD SETTINGS (thresholds) below. Made from the package StarNest by tools/build_standalone.py (source: starnest/steps/literature_lookup.py).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

# ===================== GLOBAL CONFIGURATION: RUN SETTINGS (change these) =====================
CLUSTER = ''                        # name as in the catalogue, with _ for a space
OUT_FOLDER = 'starnest_output'
FIGURE_FORMATS = ('pdf',)               # pdf, eps, tiff, png

# ===================== GLOBAL CONFIGURATION: METHOD SETTINGS (same values as the web app) =====================
# --- gmm ---
HR_VIZIER_CATALOG = 'J/A+A/673/A114'   # Hunt & Reffert (2023) cluster catalogue on VizieR (column names are looked up defensively, see hunt_reffert_prefill)
# --- paper_figures ---
JOURNALS = {'mnras': dict(label='MNRAS', single=84.0, double=178.0), 'apj': dict(label='ApJ / AAS', single=85.0, double=180.0)}   # figure widths (mm)
PAPER_JOURNAL, PAPER_WIDTH = 'mnras', 'single'
PAPER_FORMATS = ('pdf', 'eps', 'tiff', 'png')
# ====================================================================================================


# ====================================================================================================
# from starnest/gmm.py
# ====================================================================================================


def hunt_reffert_prefill(name: str, catalog: str = HR_VIZIER_CATALOG, timeout_s: int = 30) -> dict:
    """Look a cluster up in the Hunt & Reffert (2023) catalogue to prefill literature PM / parallax / distance.
    TERMINOLOGY: prefill = values offered to the user as starting inputs (distance_lit, lit_pm, lit_plx), never applied silently.
    WORKFLOW: 1) astroquery Vizier query by cluster name (file-style names such as UPK_545 -> UPK 545, as the catalogue writes them; the name as typed is the
    second try); 2) first row of the table of CLUSTERS (the one with the distance column: the table of member stars has a Name, pmRA, pmDE and Plx too); 3) return a dict
    with pmRA, pmDE, plx, distance_pc. Needs internet + astroquery; raises RuntimeError otherwise. Columns that are not found are listed in 'missing'."""
    try:
        from astroquery.vizier import Vizier
    except ImportError as e:
        raise RuntimeError(f'astroquery is not installed: {e}')
    v = Vizier(columns=['**'], row_limit=5)
    v.TIMEOUT = timeout_s
    dist_cols, tab = ('dist50', 'Dist50', 'Dist', 'distance'), None
    typed = name.strip()
    for n in dict.fromkeys((' '.join(typed.replace('_', ' ').split()), typed)):
        try:
            tabs = v.query_constraints(catalog=catalog, Name=n)
        except Exception as e:                              # network / service errors differ widely between astroquery versions
            raise RuntimeError(f'Hunt & Reffert lookup failed: {e}')
        tab = next((t for t in tabs or [] if len(t) and any(c in t.colnames for c in dist_cols)), None)
        if tab is not None:
            break
    if tab is None:
        raise RuntimeError(f"No cluster '{typed}' in {catalog}. The catalogue lists each cluster under one name only (UBC 171 is there as UPK 185): try another name of this cluster.")
    row, names = tab[0], set(tab.colnames)
    def num(v):                                                    # masked / text cells -> NaN instead of crashing
        try:
            return float(v)
        except (TypeError, ValueError):
            return float('nan')
    pick = lambda *cands: next((num(row[c]) for c in cands if c in names and np.isfinite(num(row[c]))), None)
    out = dict(pmRA=pick('pmRA', 'pmRA_', 'pmra'), pmDE=pick('pmDE', 'pmDE_', 'pmdec'), plx=pick('plx', 'Plx', 'parallax'),
               distance_pc=pick(*dist_cols))
    out['missing'] = [k for k, v_ in out.items() if v_ is None]
    return out


# ====================================================================================================
# from starnest/steps/_terminal.py
# ====================================================================================================


def options(doc: str, input_help: str, default_input: str = '', has_figures: bool = True) -> argparse.ArgumentParser:
    """Options that every step has. A value set in RUN SETTINGS at the top of the file is the default."""
    ap = argparse.ArgumentParser(description=doc.strip().split('\n')[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('input', nargs='?', default=default_input or None, help=input_help)
    ap.add_argument('--name', default=None, help='name of the cluster in the file names (default: from the input file)')
    ap.add_argument('--out', default=OUT_FOLDER, help='output folder')
    if has_figures:
        ap.add_argument('--journal', default=PAPER_JOURNAL, choices=tuple(JOURNALS), help='figure style')
        ap.add_argument('--fig-width', default=PAPER_WIDTH, choices=('single', 'double'), help='figure as wide as one column or the page')
        ap.add_argument('--formats', nargs='*', default=list(FIGURE_FORMATS), choices=PAPER_FORMATS + ('none',), help='figure files; "none" = no figures')
    return ap


def show(title: str, rows: list) -> pd.DataFrame:
    """Print (quantity, value, unit, note) rows as an aligned table; returns them as a DataFrame."""
    t = pd.DataFrame([tuple(r) + ('',) * (4 - len(r)) for r in rows], columns=['quantity', 'value', 'unit', 'note'], dtype=object)

    def text(v):
        if isinstance(v, (bool, np.bool_)):
            return 'yes' if v else 'no'
        if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
            return '-'
        return f'{v:.4g}' if isinstance(v, (float, np.floating)) and abs(v) < 1000 else f'{v:.1f}' if isinstance(v, (float, np.floating)) else str(v)
    vals = [text(v) for v in t['value']]
    a, b = max(len(q) for q in t['quantity']), min(28, max(len(v) for v in vals))
    print('\n' + title + '\n' + '-' * len(title))
    for (q, _, u, n), v in zip(t.itertuples(index=False), vals):
        print(f'  {q:<{a}}  {v:>{b}} {u:<9} {n}'.rstrip())
    return t


def write(df: pd.DataFrame, folder: str, file: str) -> str:
    os.makedirs(folder, exist_ok=True)
    p = os.path.join(folder, file)
    df.to_csv(p, index=False)
    print(f'  saved {p}  ({len(df)} rows)')
    return p


def finish(main):
    """Run main(); a wrong input ends with one readable line, not with a traceback."""
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')             # old Windows terminals cannot print every letter
    try:
        main()
    except ImportError as e:
        sys.exit(f'ERROR: {e}. Install the packages named at the top of this file.')
    except (ValueError, KeyError, RuntimeError, OSError) as e:
        sys.exit(f'ERROR: {e}')


# ====================================================================================================
# this step
# ====================================================================================================


def run(name: str) -> dict:
    return hunt_reffert_prefill(name)


def main(argv=None):
    ap = options(__doc__, 'name of the cluster', CLUSTER, has_figures=False)
    a = ap.parse_args(argv)
    if not a.input:
        ap.error('no cluster name')
    r = run(a.input)
    t = show(f'Hunt & Reffert (2023): {a.input}', [('distance', r['distance_pc'], 'pc'), ('parallax', r['plx'], 'mas'), ('pmRA', r['pmRA'], 'mas/yr'), ('pmDE', r['pmDE'], 'mas/yr'), ('not found', ', '.join(r['missing']) or '-')])
    write(t, a.out, f'{a.name or a.input}_literature.csv')


if __name__ == '__main__':
    finish(main)
