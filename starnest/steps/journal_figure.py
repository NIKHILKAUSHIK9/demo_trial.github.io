"""Plot two columns of any table as a figure ready for MNRAS or ApJ / AJ (right width, 8 pt letters, vector file).

TERMINOLOGY: single / double = as wide as one column / the page (84 or 178 mm for MNRAS, 85 or 180 mm for the AAS journals). Include the file in LaTeX without a width option.
WORKFLOW: 1) read the CSV; 2) one symbol per group (--group); 3) optional line from a second table; 4) save.
EXAMPLE
  python journal_figure.py UPK_185_stars.csv --x bp_rp_corr --y M_G_corr --flip-y --group Star_Type --xlabel "$(G_{BP}-G_{RP})_0$ (mag)" --ylabel "$M_G$ (mag)"
  python journal_figure.py bins.csv --x logM_center --y log_dN --yerr log_err --journal apj --formats pdf eps
"""
from __future__ import annotations

import pandas as pd

from ._terminal import cluster_name, finish, options, write_figures

# ===================== RUN SETTINGS =====================
INPUT_FILE = ''                     # any CSV
X_COLUMN, Y_COLUMN = '', ''
# ========================================================


def run(table, x: str, y: str, group: str | None = None, yerr: str | None = None, line=None, line_name: str = 'Model', mode: str = 'markers', flip_x: bool = False, flip_y: bool = False,
        xlabel: str | None = None, ylabel: str | None = None) -> tuple:
    """Returns (traces, layout) for paper_figures.draw / save. line: DataFrame with the same x and y columns."""
    parts = [(str(g), t) for g, t in table.groupby(group, sort=False)] if group else [(y, table)]
    tr = [dict(x=t[x].to_numpy(float), y=t[y].to_numpy(float), mode=mode, name=g, **({'error_y': dict(array=t[yerr].to_numpy(float))} if yerr else {})) for g, t in parts]
    if line is not None:
        tr.append(dict(x=line[x].to_numpy(float), y=line[y].to_numpy(float), mode='lines', name=line_name))
    return tr, dict(xaxis=dict(title=xlabel or x, autorange='reversed' if flip_x else True), yaxis=dict(title=ylabel or y, autorange='reversed' if flip_y else True))


def main(argv=None):
    ap = options(__doc__, 'CSV', INPUT_FILE)
    ap.add_argument('--x', default=X_COLUMN, help='column for the x axis')
    ap.add_argument('--y', default=Y_COLUMN, help='column for the y axis')
    ap.add_argument('--yerr', default=None, help='column with the errors in y')
    ap.add_argument('--group', default=None, help='column that names the groups')
    ap.add_argument('--line', default=None, help='second CSV with the same two columns, drawn as a line')
    ap.add_argument('--line-name', default='Model', help='name of the line in the legend')
    ap.add_argument('--connect', action='store_true', help='connect the points')
    ap.add_argument('--flip-x', action='store_true', help='x grows to the left')
    ap.add_argument('--flip-y', action='store_true', help='y grows downwards (magnitudes)')
    ap.add_argument('--xlabel', default=None, help='axis title (LaTeX between $ signs is possible)')
    ap.add_argument('--ylabel', default=None, help='axis title')
    a = ap.parse_args(argv)
    if not a.input or not a.x or not a.y:
        ap.error('needs an input file, --x and --y')
    t = pd.read_csv(a.input)
    miss = [c for c in (a.x, a.y, a.yerr, a.group) if c and c not in t]
    if miss:
        raise ValueError(f'columns not in the file: {miss} (it has {list(t.columns)})')
    fig = run(t, a.x, a.y, a.group, a.yerr, pd.read_csv(a.line) if a.line else None, a.line_name, 'lines+markers' if a.connect else 'markers', a.flip_x, a.flip_y, a.xlabel, a.ylabel)
    write_figures({f'{a.y}_vs_{a.x}': fig}, a.out, a.name or cluster_name(a.input), a.journal, a.fig_width, a.formats)


if __name__ == '__main__':
    finish(main)
