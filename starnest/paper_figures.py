"""
paper_figures.py -- every StarNest plot as a figure that MNRAS and the AAS journals (ApJ, AJ) accept: right width, lettering, lines and file format.

TERMINOLOGY
  single / double : figure as wide as one text column / as the whole page. The file already has the printed size, so include it in LaTeX WITHOUT a
                    width option (\\includegraphics{file}); scaling it would change the size of the letters.
  vector          : PDF and EPS store lines and letters, not pixels: sharp at any size. TIFF and PNG are pixels.
  trace           : one data series as the web page describes it (x, y, name, mode, error_y, ...): plot-tools.js sends the traces that are on the screen,
                    the *_traces() functions below build the same thing from the result tables.
WORKFLOW
  1) traces + axis labels; 2) draw(): width of the journal, 8 pt letters, ticks inside on all four sides, no title (it belongs in the caption);
  every group gets its own colour AND its own symbol or line style; 3) the legend goes into an empty corner, else above the plot;
  4) to_bytes() / save(): PDF, EPS, TIFF or PNG.
JOURNAL RULES (read on 31 Dec 2026)
  MNRAS https://academic.oup.com/mnras/pages/general_instructions : EPS preferred, PDF and TIFF accepted; column 84 mm; letters about 8 pt; lines at least 0.3 pt;
        bitmaps 400 dpi or more, TIFF of lines and shades 800 dpi; borders and tick marks on all sides; units as km s^-1; no red with green.
        Page width: 508 pt text width of mnras.cls = 178 mm.
  AAS   https://journals.aas.org/graphics-guide : EPS or PDF preferred, PNG / JPG / TIFF accepted with 300 dpi and at least 1000 pixels; letters at least 6 pt;
        lines at least 0.5 pt; groups must differ in more than colour. Widths from aastex631.cls: text 7.1 in, gap 0.3125 in + 6 pt -> column 85 mm, page 180 mm.
"""
from __future__ import annotations

import io
import os
import re
import threading

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import AutoMinorLocator, LogLocator, MaxNLocator, NullFormatter, ScalarFormatter

# ===================== GLOBAL CONFIGURATION =====================
JOURNALS = {'mnras': dict(label='MNRAS', single=84.0, double=178.0), 'apj': dict(label='ApJ / AAS', single=85.0, double=180.0)}   # figure widths (mm)
PAPER_JOURNAL, PAPER_WIDTH = 'mnras', 'single'
PAPER_FORMATS = ('pdf', 'eps', 'tiff', 'png')
PAPER_DPI = dict(pdf=600, eps=600, tiff=800, png=600)       # pdf / eps: only for the pixels of very large star fields
LABEL_PT, LEGEND_PT = 8.0, 7.0                              # axis labels and tick labels, legend
AXIS_LW, LINE_LW, ERROR_LW = 0.6, 1.0, 0.7                  # pt; AAS asks for at least 0.5
PAPER_STYLE = {'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': LABEL_PT, 'axes.linewidth': AXIS_LW, 'axes.labelsize': LABEL_PT,
               'xtick.labelsize': LABEL_PT, 'ytick.labelsize': LABEL_PT, 'legend.fontsize': LEGEND_PT, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'hatch.linewidth': 0.5}   # 42 = fonts embedded
ASPECT = {'plot-cmd-iso': (1.15, 0.62), 'plot-gmm-cmd-mem': (1.15, 0.62), 'plot-gmm-cmd-nonmem': (1.15, 0.62), 'plot-ra-dec': (0.95, 0.75), 'plot-vpd': (0.95, 0.75),
          'plot-2d-quiver': (0.95, 0.75), 'plot-3d': (0.95, 0.72), 'plot-imf': (1.0, 0.55), 'dyn-orbit-plot': (0.95, 0.75), '': (0.8, 0.5)}    # height / width for (single, double)
RASTER_ABOVE = 20000                                        # more points than this become pixels inside the PDF / EPS (a file of 100 MB helps nobody)
LEGEND_FREE = 0.002                                         # a corner counts as empty when no line and no point lies in it (large star fields: less than this share of the points)
BLUE, VERMILION, PURPLE, ORANGE, GREY, BLACK = '#0072B2', '#D55E00', '#7B3294', '#E69F00', '#9A9A9A', '#000000'    # distinct for colour-blind readers and in grey
# first pattern found in the name of a series -> look. m = symbol, s = size (pt), open = hollow symbol, ls = line style, lw = line width (pt), z = drawing order
SERIES = [
    (r'non-member', dict(c=GREY, m='.', s=1.6, z=1)),
    (r'pre-main', dict(c=VERMILION, m='^', s=3.0, z=4)),
    (r'main sequence', dict(c=BLUE, m='o', s=2.6, z=3)),
    (r'red giant', dict(c=PURPLE, m='s', s=3.2, z=5)),
    (r'white dwarf', dict(c=BLACK, m='D', s=3.0, open=True, z=5)),
    (r'^members?\b', dict(c=BLUE, m='o', s=2.6, z=3)),
    (r'out of range', dict(c='#707070', m='x', s=2.6, z=2)),
    (r'cent(er|re)', dict(c=BLACK, m='*', s=8.0, z=8)),
    (r'^sun$', dict(c=ORANGE, m='o', s=4.5, z=6, edge=BLACK)),
    (r'^incomplete', dict(c='#707070', m='o', s=3.8, open=True, z=5)),
    (r'^complete \(|^complete$', dict(c=BLACK, m='o', s=3.8, z=6)),
    (r'salpeter', dict(c=BLUE, ls='--', z=3)),
    (r'kroupa', dict(c=VERMILION, ls='-.', z=3)),
    (r'chabrier', dict(c=PURPLE, ls=(0, (6, 1.5, 1, 1.5, 1, 1.5)), z=3)),
    (r'empirical fit', dict(c=BLACK, ls='-', lw=1.6, z=4)),
    (r'limit|threshold', dict(c='#606060', ls=':', z=2)),
    (r'retained|completeness', dict(c=BLUE, m='o', s=2.6, ls='-', z=3)),
    (r'parsec|isochrone', dict(c=BLACK, ls='-', z=7)),
    (r'not found by', dict(c='#707070', m='x', s=2.6, z=2)),
    (r'found by', dict(c=BLUE, m='o', s=2.6, z=3)),
    (r'orbit', dict(c=BLACK, ls='-', z=3)),
    (r'lambda', dict(c=BLACK, m='o', s=3.2, ls='-', z=4)),
]
OTHER = [dict(c=BLUE, m='o', s=2.6, ls='-', z=3), dict(c=VERMILION, m='^', s=3.0, ls='--', z=3), dict(c=PURPLE, m='s', s=2.8, ls='-.', z=3), dict(c=BLACK, m='D', s=2.6, ls=':', z=3)]
AXIS_TEXT = {                                               # label on the page -> label in the paper (units with powers, as both journals ask)
    'BP - RP (mag)': r'$G_{\rm BP}-G_{\rm RP}$ (mag)', '(G_BP - G_RP) observed (mag)': r'$G_{\rm BP}-G_{\rm RP}$ (mag)', '(G_BP - G_RP)₀ (mag)': r'$(G_{\rm BP}-G_{\rm RP})_0$ (mag)',
    'G (mag)': r'$G$ (mag)', 'G magnitude': r'$G$ (mag)', 'M_G (mag)': r'$M_G$ (mag)', 'M_G = G - DM (mag, not de-reddened)': r'$G-{\rm DM}$ (mag)',
    'pmRA (mas/yr)': r'$\mu_{\alpha}\cos\delta$ (mas yr$^{-1}$)', 'pmDE (mas/yr)': r'$\mu_{\delta}$ (mas yr$^{-1}$)', 'Probability density': r'Probability density (mas$^{-1}$)',
    'RA (deg)': r'$\alpha$ (deg)', 'DEC (deg)': r'$\delta$ (deg)', 'Dec (deg)': r'$\delta$ (deg)', 'Completeness Fraction': 'Completeness', 'Parallax (mas)': r'$\varpi$ (mas)',
    'log₁₀(M / M☉)': r'$\log_{10}(M/{\rm M}_{\odot})$', 'log₁₀(dN / dlog M)': r'$\log_{10}({\rm d}N/{\rm d}\log M)$'}
AXIS_TEXT.update({'N heaviest stars': 'Number of most massive stars', 'PMemb': 'Membership probability', 'σ(PMemb) over draws': 'Scatter of the membership probability'})
SHORT = ((r'^Complete \(N=(\d+).*', r'Complete ($N=\1$)'), (r'^incomplete \(not fitted\)$', 'Incomplete, not fitted'), (r'^(Completeness (?:limit|threshold)) \(.*', r'\1'),
         (r'^Measured retained fraction.*', 'Retained fraction'), (r'^PARSEC(?: Gaia \w+)? \(logAge = ([\d.]+), (\[M/H\] = [-\d.]+).*', r'PARSEC (log age = \1, \2)'))   # long legend texts of the page; the numbers belong in the caption
HDBSCAN_NAMES = {True: 'found by HDBSCAN', False: 'not found by HDBSCAN'}
# =================================================================

_LOCK = threading.Lock()                                    # matplotlib settings are global: one figure at a time


def _text(s) -> str:
    """Text of the page -> matplotlib text: no HTML, subscripts and Greek letters as mathematics."""
    s = '' if s is None else str(s.get('text', '') if isinstance(s, dict) else s)
    if s in AXIS_TEXT:
        return AXIS_TEXT[s]
    s = re.sub(r'<br\s*/?>', ' ', s)
    for pat, new in SHORT:
        s = re.sub(pat, new, s)
    s = re.sub(r'<sub>(.*?)</sub>', r'$_{\\rm \1}$', s)
    s = re.sub(r'<[^>]+>', '', s).replace('χ²_ν', r'$\chi^2_\nu$').replace('Γ', r'$\Gamma$').replace('Λ', r'$\Lambda$').replace('₀', r'$_0$')
    s = re.sub(r'\bA_V\b', r'$A_V$', re.sub(r'\bG_lim\b', r'$G_{\\rm lim}$', s))
    s = s[:1].upper() + s[1:] if re.match(r'(orbit|found|not found|members?|colour)\b', s) else s
    s = re.sub(r'\s*\[pc\]', ' (pc)', s).replace('Main Sequence', 'Main sequence').replace('Pre-Main sequence', 'Pre-main sequence').replace('Red Giant / Supergiant', 'Red giant / supergiant').replace('White Dwarf', 'White dwarf')
    return re.sub(r'(?<![\w$])-(?=\d)', '\u2212', s)        # a real minus sign


def _look(name: str, k: int) -> dict:
    n = str(name or '').lower()
    return dict(next((v for p, v in SERIES if re.search(p, n)), OTHER[k % len(OTHER)]))


def _num(v) -> np.ndarray:
    return np.array([np.nan if q is None else q for q in (v if v is not None else [])], float)


def _split_by_flag(t: dict) -> list:
    """A series whose points carry a list of colours (HDBSCAN yes / no) -> one series per colour, so that each gets its own symbol."""
    col = (t.get('marker') or {}).get('color')
    if not isinstance(col, (list, tuple)):
        return [t]
    x, y, out = _num(t.get('x')), _num(t.get('y')), []
    for k, c in enumerate(dict.fromkeys(col)):
        m = np.array([q == c for q in col])
        out.append(dict(t, x=x[m], y=y[m], marker={}, name=HDBSCAN_NAMES[str(c).lower() == '#00d4ff'] if len(set(col)) <= 2 else f'group {k + 1}'))
    return sorted(out, key=lambda q: q['name'])


def _arrows(ax, t: dict, st: dict):
    """Proper-motion arrows of the page: 9 values per star (shaft, two wings). Symbol at the star, so the groups differ in more than colour."""
    x, y = _num(t['x']), _num(t['y'])
    ax.plot(x, y, color=st['c'], lw=0.6, zorder=st['z'], solid_capstyle='round')
    ax.plot(x[::9], y[::9], ls='none', marker=st['m'], ms=0.8 * st['s'], color=st['c'], mfc='white' if st.get('open') else st['c'], mew=0.5, zorder=st['z'] + 0.5, label=_text(t.get('name')))


def _histogram(ax, t: dict, k: int):
    b = t.get('xbins') or {}
    v = _num(t.get('x'))
    v = v[np.isfinite(v)]
    edges = np.arange(b['start'], b['end'] + 0.5 * b['size'], b['size']) if b.get('size') else 40
    dens = t.get('histnorm') == 'probability density'
    look = dict(histtype='stepfilled', fc='#D0D0D0', ec='#707070', lw=0.6) if k == 0 else dict(histtype='stepfilled', fc='none', ec=BLUE, hatch='////', lw=LINE_LW)
    ax.hist(v, bins=edges, density=dens, label=_text(t.get('name')), zorder=2 + k, **look)


def _series(ax, t: dict, k: int, three_d: bool = False):
    st = _look(t.get('name'), k)
    mode = str(t.get('mode') or ('lines' if t.get('line') else 'markers'))
    xy = [_num(t.get(c)) for c in (('x', 'y', 'z') if three_d else ('x', 'y'))]
    if not len(xy[0]):
        return
    if 'lines' not in mode:
        st['ls'] = 'none'
    elif st.get('ls') is None:
        st['ls'] = {'dash': '--', 'dot': ':', 'dashdot': '-.'}.get((t.get('line') or {}).get('dash'), '-')
    if 'markers' not in mode:
        st['m'] = ''
    elif not st.get('m'):
        st['m'], st['s'] = 'o', 2.6
    if 'open' in str((t.get('marker') or {}).get('symbol') or ''):
        st['open'] = True
    kw = dict(color=st['c'], ls=st['ls'], lw=st.get('lw', LINE_LW), marker=st['m'], ms=st.get('s', 2.6), mfc='white' if st.get('open') else st['c'],
              mec=st.get('edge', st['c']), mew=0.6 if st.get('open') or st['m'] == 'x' or st.get('edge') else 0.0, label=_text(t.get('name')) or None)
    if st['m'] == '*':
        kw.update(mec='white', mew=0.5)
    if not three_d:
        kw.update(zorder=st['z'], rasterized=len(xy[0]) > RASTER_ABOVE)
    e = t.get('error_y') or {}
    if e.get('array') is not None and not three_d:
        hi = _num(e['array'])
        lo = _num(e['arrayminus']) if e.get('arrayminus') is not None else hi
        for cap in ax.errorbar(xy[0], xy[1], yerr=[lo, hi], capsize=1.8, elinewidth=ERROR_LW, ecolor=st['c'], **kw)[1]:
            cap.set_markeredgewidth(ERROR_LW)
    else:
        ax.plot(*xy, **kw)


def _axis(ax, which: str, spec: dict, equal: bool):
    """Range as on the screen when the user zoomed, otherwise fitted to the data. Plotly replaces autorange 'reversed' by true once a plot is drawn: then the order of
    the range tells the direction (magnitudes downwards, RA to the left)."""
    rng, auto = spec.get('range'), spec.get('autorange')
    getattr(ax, f'set_{which}label')(_text(spec.get('title')))
    if spec.get('type') == 'log':
        getattr(ax, f'set_{which}scale')('log')
        a = getattr(ax, f'{which}axis')
        a.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0))); a.set_major_formatter(ScalarFormatter()); a.set_minor_formatter(NullFormatter())
    if rng and len(rng) == 2 and None not in rng and auto in (None, False):
        lo, hi = (10 ** float(v) if spec.get('type') == 'log' else float(v) for v in rng)
        getattr(ax, f'set_{which}lim')(lo, hi)
    elif (auto == 'reversed' or (rng and len(rng) == 2 and None not in rng and float(rng[0]) > float(rng[1]))) and not getattr(ax, f'{which}axis_inverted')():
        getattr(ax, f'invert_{which}axis')()


def _legend_symbols(lg):
    for q in lg.legend_handles:                              # the tiny dots of field stars would be invisible in the legend
        if hasattr(q, 'get_markersize') and q.get_marker() not in ('None', None, ''):
            q.set_markersize(min(6.0, max(3.4, q.get_markersize())))


def _place_legend(fig, ax):
    """Legend in the emptiest corner; when every corner covers data, above the plot."""
    h, lab = ax.get_legend_handles_labels()
    if len(h) < 2:
        return
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    pts, solid = [np.empty((0, 2))], [np.empty((0, 2))]                                              # points of clouds; points along lines, error bars and outlines
    along = lambda a, b, n: a + (b - a) * np.linspace(0, 1, n)[:, None]
    for ln in ax.get_lines():
        q = np.column_stack([np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)])
        q = q[np.isfinite(q).all(axis=1)]
        if len(q) > 1 and ln.get_linestyle() not in ('None', 'none', '', ' ') and len(q) < 2000:      # long straight lines: points in between count too
            solid.append(ax.transData.transform(np.concatenate([along(a, b, 40) for a, b in zip(q[:-1], q[1:])])))
        else:
            pts.append(ax.transData.transform(q))
    for lc in ax.collections:                                                                        # error bars
        if hasattr(lc, 'get_segments'):
            solid += [ax.transData.transform(along(q[0], q[-1], 20)) for q in lc.get_segments() if len(q) > 1 and np.isfinite(q).all()]
    for p in ax.patches:                                                                             # histogram outlines
        v = p.get_path().vertices
        solid.append(p.get_transform().transform(np.concatenate([along(a, b, 12) for a, b in zip(v[:-1], v[1:])]) if len(v) > 1 else v))
    box = ax.get_window_extent()
    cut = lambda q, b, pad: q[(q[:, 0] > b.x0 - pad) & (q[:, 0] < b.x1 + pad) & (q[:, 1] > b.y0 - pad) & (q[:, 1] < b.y1 + pad)]
    cloud, solid = cut(np.concatenate(pts), box, 0), cut(np.concatenate(solid), box, 0)
    kw = dict(frameon=False, handlelength=2.4, labelspacing=0.3, borderpad=0.4, handletextpad=0.5, numpoints=1)
    best = None
    for loc in ('upper right', 'upper left', 'lower left', 'lower right'):
        b = ax.legend(h, lab, loc=loc, **kw).get_window_extent(canvas.get_renderer())
        hit = (len(cut(solid, b, 2)), len(cut(cloud, b, 2)))
        if b.width < 0.72 * box.width and (best is None or hit < best[0]):
            best = (hit, loc)
    if best is not None and best[0][0] == 0 and best[0][1] <= (LEGEND_FREE * len(cloud) if len(cloud) > 1000 else 0):
        _legend_symbols(ax.legend(h, lab, loc=best[1], **kw))
        return
    ax.get_legend().remove()
    full = fig.bbox.width
    for ncol in range(min(4, len(h)), 0, -1):                                                          # as many columns as fit
        lg = fig.legend(h, lab, loc='outside upper center', ncol=ncol, columnspacing=1.0, **dict(kw, handlelength=2.1))
        _legend_symbols(lg)
        canvas.draw()
        if lg.get_window_extent(canvas.get_renderer()).width <= 0.98 * full or ncol == 1:
            return
        lg.remove()


def _draw_3d(fig, traces: list, layout: dict):
    """3-D positions seen from the direction chosen on the page. The view is enlarged until it fills the width, then the height of the figure follows."""
    fig.set_layout_engine('none')
    fig.set_size_inches(fig.get_figwidth(), 1.4 * fig.get_figwidth())                                # room on all sides while the right enlargement is looked for
    ax = fig.add_axes((0, 0, 1, 1), projection='3d')
    for k, t in enumerate(traces):
        _series(ax, t, k, True)
    sc = layout.get('scene') or {}
    lim = {c: getattr(ax, f'get_{c}lim')() for c in 'xyz'}
    size = {c: max(b - a, 1e-6) for c, (a, b) in lim.items()}
    pad = dict(x=6, y=6, z=2) if fig.get_figwidth() > 5 else dict(x=10, y=10, z=3)                    # pt: axis labels clear of the numbers
    for c in 'xyz':
        getattr(ax, f'set_{c}label')(_text((sc.get(f'{c}axis') or {}).get('title')), labelpad=pad[c])
        a = getattr(ax, f'{c}axis')
        a.set_pane_color((1, 1, 1, 1)); a._axinfo['grid'].update(color='#D9D9D9', linewidth=0.5)
        a.set_tick_params(pad=-2)
        a.set_major_locator(MaxNLocator(max(2, round(5 * size[c] / max(size.values())))))              # a short axis gets few numbers
    eye = ((sc.get('camera') or {}).get('eye')) or dict(x=1.25, y=1.25, z=1.25)
    ax.view_init(elev=float(np.degrees(np.arctan2(eye['z'], np.hypot(eye['x'], eye['y'])))), azim=float(np.degrees(np.arctan2(eye['y'], eye['x']))))
    canvas, zoom, W, H0, dpi = FigureCanvasAgg(fig), 0.6, fig.get_figwidth(), fig.get_figheight(), fig.dpi

    def ink():                                                                                       # what is really drawn (inches from the left / lower edge)
        ax.set_box_aspect([size[c] for c in 'xyz'], zoom=zoom)                                       # same scale on the three axes
        canvas.draw()
        dark = (np.asarray(canvas.buffer_rgba())[..., :3] < 245).any(axis=2)
        c, q = np.flatnonzero(dark.any(axis=0)), np.flatnonzero(dark.any(axis=1))
        return c[0] / dpi, c[-1] / dpi, H0 - q[-1] / dpi, H0 - q[0] / dpi
    for _ in range(3):
        x0, x1, y0, y1 = ink()
        zoom *= 0.95 * W / (x1 - x0)
    while True:                                                                                      # the letters do not shrink with the picture: step back until all is inside
        x0, x1, y0, y1 = ink()
        if min(x0, W - x1, y0, H0 - y1) > 0.02 or zoom < 0.2:
            break
        zoom *= 0.95
    h, lab = ax.get_legend_handles_labels()
    top = 0.24 if len(h) > 1 else 0.04
    H = y1 - y0 + top + 0.06
    fig.set_size_inches(W, H)
    ax.set_position((0.5 - 0.5 * (x0 + x1) / W, (0.04 - y0) / H, 1.0, H0 / H))                       # picture to the middle and to the lower edge
    if len(h) > 1:
        fig.legend(h, lab, loc='upper center', ncol=min(3, len(h)), frameon=False, columnspacing=1.2, handletextpad=0.3, borderpad=0.3)


def draw(kind: str, traces: list, layout: dict | None = None, journal: str = PAPER_JOURNAL, width: str = PAPER_WIDTH, height_mm: float | None = None) -> Figure:
    """One journal figure. kind = plot of the page ('plot-cmd-iso', 'plot-imf', ...): sets the shape; traces / layout: see TERMINOLOGY."""
    if journal not in JOURNALS or width not in ('single', 'double'):
        raise ValueError(f"journal must be one of {tuple(JOURNALS)} and width 'single' or 'double'")
    layout = layout or {}
    traces = [q for t in traces if t.get('visible') not in (False, 'legendonly') for q in _split_by_flag(t)]
    traces = [dict(t, name='Cluster centre' if journal == 'mnras' else 'Cluster center') if str(t.get('name')).lower() == 'cluster center' else t for t in traces]
    if not any(len(t.get('x') if t.get('x') is not None else []) for t in traces):
        raise ValueError('This plot is empty: run its step first.')
    w = JOURNALS[journal][width]
    h = height_mm or w * ASPECT.get(kind, ASPECT[''])[width == 'double']
    with _LOCK, matplotlib.rc_context(PAPER_STYLE):
        fig = Figure(figsize=(w / 25.4, h / 25.4), layout='constrained', facecolor='white')
        fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02)
        if any(t.get('type') == 'scatter3d' for t in traces):
            _draw_3d(fig, traces, layout)
            return fig
        ax = fig.add_subplot()
        for k, t in enumerate(traces):
            if t.get('type') == 'histogram':
                _histogram(ax, t, k)
            elif kind == 'plot-2d-quiver' and t.get('mode') == 'lines':
                _arrows(ax, t, _look(t.get('name'), k))
            else:
                _series(ax, t, k)
        ya = layout.get('yaxis') or {}
        equal = bool(ya.get('scaleanchor'))
        ax.margins(0.04)
        if any(t.get('type') == 'histogram' for t in traces):
            ax.set_ylim(bottom=0)
        _axis(ax, 'x', layout.get('xaxis') or {}, equal)
        _axis(ax, 'y', ya, equal)
        if equal:                                                                                    # same angle on the sky in both directions
            ax.set_aspect(float(ya.get('scaleratio') or 1.0), adjustable='datalim')
        ax.tick_params(direction='in', which='both', top=True, right=True, width=AXIS_LW)
        ax.tick_params(which='major', length=3.2); ax.tick_params(which='minor', length=1.7)
        for a in (ax.xaxis, ax.yaxis):
            if a.get_scale() == 'linear':
                a.set_minor_locator(AutoMinorLocator())
        for s in layout.get('shapes') or []:                                                          # reference lines drawn as shapes on the page
            if s.get('type') == 'line' and s.get('y0') == s.get('y1') and s.get('y0') is not None:
                ax.axhline(float(s['y0']), color='#606060', ls=':', lw=AXIS_LW, zorder=1)
        _place_legend(fig, ax)
    return fig


def to_bytes(fig: Figure, fmt: str = 'pdf') -> bytes:
    """File content. PDF and EPS: vector, fonts embedded. TIFF: LZW, no transparency. The size is the size of the figure, nothing is cropped."""
    if fmt not in PAPER_FORMATS:
        raise ValueError(f'format must be one of {PAPER_FORMATS}')
    buf = io.BytesIO()
    with _LOCK, matplotlib.rc_context(PAPER_STYLE):
        if fmt in ('pdf', 'eps'):
            fig.savefig(buf, format=fmt, dpi=PAPER_DPI[fmt], facecolor='white', metadata={'Creator': 'StarNest'})
        else:
            from PIL import Image
            canvas = FigureCanvasAgg(fig)
            old = fig.dpi
            fig.set_dpi(PAPER_DPI[fmt]); fig.set_facecolor('white')
            canvas.draw()
            Image.fromarray(np.asarray(canvas.buffer_rgba())[..., :3].copy()).save(buf, fmt.upper(), dpi=(PAPER_DPI[fmt],) * 2, **({'compression': 'tiff_lzw'} if fmt == 'tiff' else {}))
            fig.set_dpi(old)
    return buf.getvalue()


def save(kind: str, traces: list, layout: dict, base_path: str, journal: str = PAPER_JOURNAL, width: str = PAPER_WIDTH, formats=('pdf',)) -> list:
    """draw() + files base_path.<format>; returns the paths."""
    os.makedirs(os.path.dirname(os.path.abspath(base_path)), exist_ok=True)
    out = []
    for f in formats:
        fig = draw(kind, traces, layout, journal, width)
        out.append(f'{base_path}.{f}')
        with open(out[-1], 'wb') as fh:
            fh.write(to_bytes(fig, f))
    return out


# ------------------------------ result tables -> traces (the same plots as on the page) ------------------------------
def membership_traces(members, field) -> dict:
    """{kind: (traces, layout)} of the membership step: sky, proper motions, parallaxes, colour-magnitude diagram. members / field: tables with VizieR names."""
    groups = [(f'Non-member ({len(field)})', field), (f'Member ({len(members)})', members)]
    two = lambda x, y: [dict(x=d[x].to_numpy(float), y=d[y].to_numpy(float), mode='markers', name=n) for n, d in groups]
    dec = float(np.nanmedian(members['DE_ICRS'])) if len(members) else 0.0
    out = {'plot-vpd': (two('pmRA', 'pmDE'), dict(xaxis=dict(title='pmRA (mas/yr)'), yaxis=dict(title='pmDE (mas/yr)')))}
    if 'RA_ICRS' in members:
        tr = two('RA_ICRS', 'DE_ICRS')
        every = np.concatenate([t['x'] for t in tr])
        if np.nanmax(every) - np.nanmin(every) > 180:                                                  # field across RA = 0
            for t in tr:
                t['x'] = np.where(t['x'] > 180, t['x'] - 360, t['x'])
        out['plot-ra-dec'] = (tr, dict(xaxis=dict(title='RA (deg)', autorange='reversed'), yaxis=dict(title='DEC (deg)', scaleanchor='x', scaleratio=1 / max(0.1, np.cos(np.radians(dec))))))
    allp = np.concatenate([d['Plx'].dropna().to_numpy(float) for _, d in groups])
    bins = dict(start=float(allp.min()), end=float(allp.max()), size=float((allp.max() - allp.min()) / 40) or 0.05)
    out['plot-gmm-plx'] = ([dict(x=d['Plx'].to_numpy(float), type='histogram', histnorm='probability density', xbins=bins, name=n.split(' (')[0]) for n, d in groups],
                           dict(xaxis=dict(title='Parallax (mas)'), yaxis=dict(title='Probability density')))
    out['plot-gmm-cmd-mem'] = ([dict(x=members['BP-RP'].to_numpy(float), y=members['Gmag'].to_numpy(float), mode='markers', name='Member')],
                               dict(xaxis=dict(title='BP - RP (mag)'), yaxis=dict(title='G (mag)', autorange='reversed')))
    return out


def cmd_traces(stars, iso_plot=None, iso_label: str = 'PARSEC', reddened: bool = True) -> tuple:
    """Colour-magnitude diagram with isochrone. stars: table of the isochrone step; iso_plot: isochrone rows to draw (Gmag, G_BPmag, G_RPmag)."""
    cx, my = ('bp_rp_obs', 'M_G_obs') if reddened else ('bp_rp_corr', 'M_G_corr')
    ok = stars['bprp_corr_ok'].to_numpy(bool) if 'bprp_corr_ok' in stars else np.ones(len(stars), bool)
    kind = stars['Star_Type'].to_numpy() if 'Star_Type' in stars else np.full(len(stars), 'Members')
    tr = [dict(x=stars.loc[m, cx].to_numpy(float), y=stars.loc[m, my].to_numpy(float), mode='markers', name=f'{n} ({int(m.sum())})')
          for n, m in [('colour out of range', ~ok)] + [(k, ok & (kind == k)) for k in dict.fromkeys(kind)] if m.any()]
    if iso_plot is not None and len(iso_plot):
        tr.append(dict(x=(iso_plot['G_BPmag'] - iso_plot['G_RPmag']).to_numpy(float), y=iso_plot['Gmag'].to_numpy(float), mode='lines', name=iso_label))
    lay = dict(xaxis=dict(title='(G_BP - G_RP) observed (mag)' if reddened else '(G_BP - G_RP)₀ (mag)'),
               yaxis=dict(title='M_G = G - DM (mag, not de-reddened)' if reddened else 'M_G (mag)', autorange='reversed'))
    return tr, lay


def imf_traces(res) -> tuple:
    """Mass function. res: IMFResult of compute_imf (bins, chi2, curves, meta)."""
    b, m = res.bins[res.bins['count'] > 0], res.meta
    tr = [dict(x=q['logM_center'].to_numpy(float), y=q['log_dN'].to_numpy(float), error_y=dict(array=q['log_err'].to_numpy(float)), mode='markers', name=n)
          for n, q in ((f"Complete (N={m['n_masses']}, {m['n_bins']} bins)", b[b['complete']]), ('incomplete (not fitted)', b[~b['complete']])) if len(q)]
    chi = res.chi2.set_index('Model')['red_chi2']
    with np.errstate(divide='ignore'):
        tr += [dict(x=res.curves['logM'], y=np.log10(np.maximum(res.curves[n], 1e-12)), mode='lines', name=f'{n} (χ²_ν={chi[n]:.1f})') for n in ('Salpeter', 'Kroupa', 'Chabrier')]
    half, c = m['bin_width_dex'] / 2, b[b['complete']]['logM_center']
    xf = np.array([c.min() - half, c.max() + half])
    tr.append(dict(x=xf, y=m['fit_gamma'] * xf + m['fit_intercept'], mode='lines', name=f"Empirical fit: Γ = {m['fit_gamma']:.2f} ± {m['fit_gamma_err']:.2f}"))
    y = b['log_dN'].to_numpy(float)
    lo, hi = float(y.min()) - 0.8, float(y.max()) + 0.8
    tr.append(dict(x=[m['fit_min_logm']] * 2, y=[lo, hi], mode='lines', name=f"Completeness limit (logM = {m['fit_min_logm']:.2f})"))
    return tr, dict(xaxis=dict(title='log₁₀(M / M☉)'), yaxis=dict(title='log₁₀(dN / dlog M)', range=[lo, hi]))


def msr_traces(msr) -> tuple:
    """Mass segregation ratio against the number of heaviest stars. msr: records or table with N, Lambda, Lambda_lo, Lambda_hi."""
    r = msr.to_dict('records') if hasattr(msr, 'to_dict') else list(msr)
    r = [q for q in r if all(isinstance(q.get(k), (int, float)) and np.isfinite(q[k]) for k in ('Lambda', 'Lambda_lo', 'Lambda_hi'))]
    n, L = np.array([q['N'] for q in r], float), np.array([q['Lambda'] for q in r], float)
    e = dict(array=np.array([q['Lambda_hi'] for q in r]) - L, arrayminus=L - np.array([q['Lambda_lo'] for q in r]))
    return [dict(x=n, y=L, error_y=e, mode='lines+markers', name='Lambda')], dict(xaxis=dict(title='N heaviest stars', type='log'), yaxis=dict(title='Λ<sub>MSR</sub>'), shapes=[dict(type='line', y0=1, y1=1)])


def motion_traces(kin: dict) -> dict:
    """{kind: (traces, layout)}: arrows of the motion relative to the cluster (all of the same length: they show the direction) and 3-D positions. kin: compute_kinematics()."""
    v, p, m3 = kin['vectors_2d'], kin['positions_3d'], kin.get('meta3d') or {}
    ra, de, u, w, st = np.asarray(v['ra'], float), np.asarray(v['dec'], float), np.asarray(v['u'], float), np.asarray(v['v'], float), np.array(v['star_type'])
    cd = np.maximum(0.1, np.cos(np.radians(de)))
    cm = max(0.1, float(np.cos(np.radians((de.min() + de.max()) / 2))))
    L = max(np.ptp(ra) * cm or 1.0, np.ptp(de) or 1.0) / 25.0
    x1, y1, a = ra + u * L / cd, de + w * L, np.arctan2(w, u)
    wing = lambda s: (x1 - 0.28 * L * np.cos(a + s * np.pi / 6) / cd, y1 - 0.28 * L * np.sin(a + s * np.pi / 6))
    nan, (ax_, ay_), (bx_, by_) = np.full(len(ra), np.nan), wing(-1), wing(1)
    X, Y = np.column_stack([ra, x1, nan, x1, ax_, nan, x1, bx_, nan]), np.column_stack([de, y1, nan, y1, ay_, nan, y1, by_, nan])
    tr = [dict(x=X[st == k].ravel(), y=Y[st == k].ravel(), mode='lines', name=k) for k in dict.fromkeys(st)]
    tr.append(dict(x=[v['center_ra']], y=[v['center_dec']], mode='markers', name='Cluster Center'))
    pre, s3 = 'Δ' if m3.get('centred') else '', np.array(p['star_type'])
    ax3 = ('X (RA=0°)', 'Y (RA=90°)', 'Z (NCP)') if m3.get('frame') == 'icrs' else ('X (l=0°, GC)', 'Y (l=90°)', 'Z (NGP)')
    t3 = [dict(x=np.asarray(p['x'])[s3 == k], y=np.asarray(p['y'])[s3 == k], z=np.asarray(p['z'])[s3 == k], type='scatter3d', mode='markers', name=k) for k in dict.fromkeys(s3)]
    return {'plot-2d-quiver': (tr, dict(xaxis=dict(title='RA (deg)', autorange='reversed'), yaxis=dict(title='Dec (deg)', scaleanchor='x', scaleratio=1 / cm))),
            'plot-3d': (t3, dict(scene={f'{c}axis': dict(title=f'{pre}{n} [pc]') for c, n in zip('xyz', ax3)}))}
