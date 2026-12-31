"""
_terminal.py -- printing, files and options shared by the single-step scripts.
TERMINOLOGY: summary = table with the columns quantity, value, unit, note; it is printed and saved as <name>_<step>_summary.csv, and later steps read it.
WORKFLOW: parse options -> run() -> print the summary -> CSV files (no index column) and figures into the output folder.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

from .. import paper_figures as PF

# ===================== GLOBAL CONFIGURATION =====================
OUT_FOLDER = 'starnest_output'
FIGURE_FORMATS = ('pdf',)               # pdf, eps, tiff, png
# =================================================================


_READ: list = []                        # summaries already named in the terminal


def options(doc: str, input_help: str, default_input: str = '', has_figures: bool = True) -> argparse.ArgumentParser:
    """Options that every step has. A value set in RUN SETTINGS at the top of the file is the default."""
    ap = argparse.ArgumentParser(description=doc.strip().split('\n')[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('input', nargs='?', default=default_input or None, help=input_help)
    ap.add_argument('--name', default=None, help='name of the cluster in the file names (default: from the input file)')
    ap.add_argument('--out', default=OUT_FOLDER, help='output folder')
    if has_figures:
        ap.add_argument('--journal', default=PF.PAPER_JOURNAL, choices=tuple(PF.JOURNALS), help='figure style')
        ap.add_argument('--fig-width', default=PF.PAPER_WIDTH, choices=('single', 'double'), help='figure as wide as one column or the page')
        ap.add_argument('--formats', nargs='*', default=list(FIGURE_FORMATS), choices=PF.PAPER_FORMATS + ('none',), help='figure files; "none" = no figures')
    return ap


def cluster_name(path: str) -> str:
    """UPK_185_DR4_raw.csv, UPK_185_members.csv, ... -> UPK_185"""
    n = re.sub(r'\.[A-Za-z0-9]+$', '', os.path.basename(str(path)))
    return re.sub(r'(_DR\d)?_(raw|gaia|members|extinction|stars|binaries)$', '', n) or 'cluster'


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


def say(*lines):
    for q in lines:
        if q:
            print(f'  NOTE: {q}')


def write(df: pd.DataFrame, folder: str, file: str) -> str:
    os.makedirs(folder, exist_ok=True)
    p = os.path.join(folder, file)
    df.to_csv(p, index=False)
    print(f'  saved {p}  ({len(df)} rows)')
    return p


def write_figures(figs: dict, folder: str, name: str, journal: str, width: str, formats) -> list:
    """figs = {plot: (traces, layout)}; one file per plot and format, ready for the journal."""
    names = {'plot-ra-dec': 'sky', 'plot-vpd': 'proper_motion', 'plot-gmm-plx': 'parallax', 'plot-gmm-cmd-mem': 'cmd_members', 'plot-cmd-iso': 'cmd_isochrone', 'plot-imf': 'mass_function',
             'dyn-msr': 'mass_segregation', 'plot-2d-quiver': 'motion_vectors', 'plot-3d': '3d'}
    out = []
    for kind, (traces, layout) in figs.items():
        if [f for f in formats if f != 'none']:
            out += PF.save(kind, traces, layout, os.path.join(folder, f'{name}_{names.get(kind, kind)}'), journal, width, [f for f in formats if f != 'none'])
    if out:
        print('  figures: ' + ', '.join(os.path.basename(p) for p in out))
    return out


def beside(path: str, name: str, ending: str) -> str | None:
    """File <name>_<ending> of an earlier step in the folder of `path`, or None."""
    p = os.path.join(os.path.dirname(os.path.abspath(path)), f'{name}_{ending}')
    return p if os.path.isfile(p) else None


def earlier(path: str, name: str, *steps) -> dict:
    """{quantity: value} from the summaries of earlier steps that lie beside the input file."""
    out = {}
    for s in steps:
        p = beside(path, name, f'{s}_summary.csv')
        if p:
            t = pd.read_csv(p, dtype=dict(value=str))
            if p not in _READ:
                print(f'  read {p}')
                _READ.append(p)
            for q, v in zip(t['quantity'], t['value']):
                try:
                    out[q] = float(v)
                except (TypeError, ValueError):
                    out[q] = v
    return out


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
