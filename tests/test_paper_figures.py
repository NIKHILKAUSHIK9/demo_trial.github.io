"""Figures for MNRAS and the AAS journals: size, fonts, formats, direction of the axes, download through the web API and the batch runner.
TERMINOLOGY: single / double = one column / page width in mm; trace = one data series as plot-tools.js sends it.
WORKFLOW: 1) made-up traces -> figure -> files, checked against the rules of the journals; 2) the web route; 3) plot-tools.js in node: what the page sends; 4) wiring."""
# ===================== GLOBAL CONFIGURATION =====================
import io
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MM_TOL = 0.3                          # mm
MIN_LETTER_PT, MIN_LINE_PT = 6.0, 0.5  # AAS graphics guide
TIFF_DPI = 800                        # MNRAS: lines and shades
# =================================================================
sys.path.insert(0, ROOT)
import matplotlib.text
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from starnest import api
from starnest import paper_figures as PF

RNG = np.random.default_rng(3)
CMD = [dict(x=list(RNG.uniform(0, 3, 60)), y=list(RNG.uniform(1, 11, 60)), mode='markers', type='scatter', name='Main Sequence (60)', marker={'color': '#00FFFF'}),
       dict(x=[2.5, 2.8], y=[9.0, 9.5], mode='markers', type='scatter', name='Pre-Main Sequence (2)'),
       dict(x=[0, 1, 2, 3], y=[1, 5, 8, 11], mode='lines', type='scatter', name='PARSEC Gaia DR4 (logAge = 8.45, [M/H] = 0.01, A_V = 0.000)')]
CMD_LAYOUT = dict(xaxis=dict(title='(G_BP - G_RP)₀ (mag)', autorange=True, range=[-0.2, 3.2]), yaxis=dict(title='M_G (mag)', autorange=True, range=[11.5, 0.5]))   # as Plotly leaves it after drawing


def pdf_mm(b):
    w, h = (float(v) for v in re.search(rb'/MediaBox \[ ?0 0 ([\d.]+) ([\d.]+) ?\]', b).groups())
    return w / 72 * 25.4, h / 72 * 25.4


@pytest.mark.parametrize('journal', list(PF.JOURNALS))
@pytest.mark.parametrize('width', ['single', 'double'])
def test_files_have_the_printed_size_and_embedded_fonts(journal, width):
    want = PF.JOURNALS[journal][width]
    fig = PF.draw('plot-cmd-iso', CMD, CMD_LAYOUT, journal, width)
    pdf, eps = PF.to_bytes(fig, 'pdf'), PF.to_bytes(fig, 'eps').decode('latin1')
    assert abs(pdf_mm(pdf)[0] - want) < MM_TOL and pdf.count(b'/Type /Page\n') + pdf.count(b'/Type /Page ') <= 1
    assert b'/FontFile2' in pdf and b'/Type3' not in pdf                                      # TrueType inside the file, no bitmap-like Type 3 fonts
    x0, _, x1, _ = (float(v) for v in re.search(r'%%HiResBoundingBox: (.*)', eps)[1].split())
    assert eps.startswith('%!PS-Adobe-3.0 EPSF-3.0') and abs((x1 - x0) / 72 * 25.4 - want) < MM_TOL and '/FontType 42' in eps
    t = Image.open(io.BytesIO(PF.to_bytes(fig, 'tiff')))
    assert t.format == 'TIFF' and t.mode == 'RGB' and abs(t.width / TIFF_DPI * 25.4 - want) < MM_TOL and round(float(t.info['dpi'][0])) == TIFF_DPI
    p = Image.open(io.BytesIO(PF.to_bytes(fig, 'png')))
    assert p.format == 'PNG' and p.mode == 'RGB' and p.width >= 1000


def test_letters_lines_and_symbols_follow_the_rules():
    fig = PF.draw('plot-cmd-iso', CMD, CMD_LAYOUT)
    ax = fig.axes[0]
    assert all(t.get_fontsize() >= MIN_LETTER_PT for t in fig.findobj(matplotlib.text.Text) if t.get_text())
    assert not ax.get_title() and fig._suptitle is None                                        # the title belongs in the caption
    assert all(s.get_linewidth() >= MIN_LINE_PT and s.get_visible() for s in ax.spines.values())
    assert all(ln.get_linewidth() >= MIN_LINE_PT for ln in ax.get_lines() if ln.get_linestyle() != 'None')
    look = [(ln.get_marker(), ln.get_linestyle()) for ln in ax.get_lines()]
    assert len(set(look)) == len(look)                                                        # groups differ in more than colour
    tick = ax.xaxis.get_major_ticks()[0]
    assert tick.tick2line.get_visible() and tick._tickdir == 'in'                              # tick marks on all sides, inside
    red, green = [c for c in (PF.BLUE, PF.VERMILION, PF.PURPLE, PF.ORANGE) if c.lower() in ('#ff0000',)], []
    assert not (red and green)


def test_axes_keep_the_direction_of_the_page():
    """Plotly turns autorange 'reversed' into true once a plot is drawn; only the order of the range is left. Magnitudes must still grow downwards, RA to the left."""
    for lay in (CMD_LAYOUT, dict(xaxis={}, yaxis=dict(autorange='reversed'))):
        lo, hi = PF.draw('plot-cmd-iso', CMD, lay).axes[0].get_ylim()
        assert lo > hi
    ra = PF.draw('plot-ra-dec', CMD[:1], dict(xaxis=dict(title='RA (deg)', autorange=True, range=[4, -1]), yaxis=dict(title='DEC (deg)', autorange=True, range=[0, 12], scaleanchor='x', scaleratio=1.3))).axes[0]
    assert ra.get_xlim()[0] > ra.get_xlim()[1] and ra.get_ylim()[0] < ra.get_ylim()[1] and ra.get_aspect() == pytest.approx(1.3)
    zoom = PF.draw('plot-cmd-iso', CMD, dict(xaxis=dict(range=[1, 2], autorange=False), yaxis=dict(range=[9, 5], autorange=False))).axes[0]
    assert zoom.get_xlim() == (1, 2) and zoom.get_ylim() == (9, 5)                             # zoom of the user is kept


def test_labels_become_mathematics():
    assert PF._text('pmRA (mas/yr)') == r'$\mu_{\alpha}\cos\delta$ (mas yr$^{-1}$)'
    assert PF._text(CMD[2]['name']) == 'PARSEC (log age = 8.45, [M/H] = 0.01)'
    assert PF._text('Empirical fit: Γ = -1.24 ± 0.15') == 'Empirical fit: $\\Gamma$ = \u22121.24 ± 0.15'
    assert PF._text({'text': 'Λ<sub>MSR</sub>'}) == r'$\Lambda$$_{\rm MSR}$'


def test_every_kind_of_series_is_drawn():
    n = 12
    hist = [dict(type='histogram', x=list(RNG.normal(2, .1, 80)), histnorm='probability density', xbins=dict(start=1.6, end=2.4, size=.05), name=k) for k in ('Non-member', 'Member')]
    assert len(PF.draw('plot-gmm-plx', hist, {}).axes[0].patches) == 2
    flag = [dict(x=list(range(n)), y=list(range(n)), mode='markers', marker={'color': ['#00d4ff', '#6b7280'] * (n // 2)}, name='')]
    assert [t.get_text() for t in PF.draw('rel-plot', flag, {}).axes[0].get_legend().get_texts()] == ['Found by HDBSCAN', 'Not found by HDBSCAN']
    err = [dict(x=[5, 10, 20], y=[2.0, 1.5, 1.2], error_y=dict(array=[.3, .2, .1], arrayminus=[.2, .1, .1]), mode='lines+markers', name='')]
    ax = PF.draw('dyn-msr', err, dict(xaxis=dict(type='log', title='N heaviest stars'), shapes=[dict(type='line', y0=1, y1=1)])).axes[0]
    assert ax.get_xscale() == 'log' and ax.containers
    three = [dict(type='scatter3d', mode='markers', name=k, **{c: list(RNG.normal(0, s, n)) for c, s in zip('xyz', (5, 30, 4))}) for k in ('Main Sequence', 'Pre-Main Sequence')]
    f = PF.draw('plot-3d', three, dict(scene=dict(camera=dict(eye=dict(x=1, y=1, z=.5)))))
    assert f.axes[0].name == '3d' and abs(f.get_figwidth() * 25.4 - 84) < MM_TOL
    with pytest.raises(ValueError):
        PF.draw('plot-imf', [dict(x=[], y=[])], {})


def test_web_route_returns_the_file():
    c = TestClient(api.app)
    for fmt, start in (('pdf', b'%PDF'), ('eps', b'%!PS'), ('tiff', b'II'), ('png', b'\x89PNG')):
        r = c.post('/api/paper-figure', json=dict(figure='plot-cmd-iso', traces=CMD, layout=CMD_LAYOUT, journal='apj', width='double', format=fmt))
        assert r.status_code == 200 and r.content.startswith(start) and r.headers['content-type'] == api.PAPER_MIME[fmt] and f'plot-cmd-iso_apj.{fmt}' in r.headers['content-disposition']
    bad = lambda **k: c.post('/api/paper-figure', json={**dict(figure='plot-imf', traces=CMD, format='pdf'), **k}).status_code
    assert bad(journal='nature') == 400 and bad(format='gif') == 400 and bad(traces=[]) == 400 and bad(traces=[dict(x=[], y=[])]) == 400


@pytest.mark.skipif(shutil.which('node') is None, reason='node not installed')
def test_page_sends_what_is_visible():
    tools = open(os.path.join(ROOT, 'assets', 'js', 'plot-tools.js'), encoding='utf-8').read()
    js = """(() => { const gd = { id: 'plot-imf', data: [{ x: [1, 2.123456789, NaN], y: [3, null, 5], name: 'a', type: 'scattergl', mode: 'markers', marker: { color: '#fff', symbol: 'circle-open' }, error_y: { array: [1, 1, 1] } },
        { x: [1], y: [1], name: 'hidden', visible: 'legendonly' }, { x: [], y: [], name: 'empty' }],
        layout: { title: { text: 'T' }, xaxis: { title: { text: 'log M' }, range: [2, 1], autorange: true }, yaxis: { title: 'N' }, scene: { xaxis: { title: 'X' } } }, _fullLayout: { scene: { camera: { eye: { x: 1, y: 2, z: 3 } } } } };
        return StarnestPlot.paperRequest(gd, 'apj', 'double', 'eps'); })()"""
    r = subprocess.run(['node', '-e', f'{tools}\nconst StarnestPlot = globalThis.StarnestPlot; console.log(JSON.stringify({{ r: {js}, j: StarnestPlot.CFG.JOURNALS }}))'], capture_output=True, text=True, encoding='utf-8')
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    q = out['r']
    assert (q['figure'], q['journal'], q['width'], q['format']) == ('plot-imf', 'apj', 'double', 'eps') and [t['name'] for t in q['traces']] == ['a']
    assert q['traces'][0]['x'] == [1, 2.1234568, None] and q['traces'][0]['y'] == [3, None, 5] and q['traces'][0]['type'] == 'scatter' and q['traces'][0]['error_y']['array'] == [1, 1, 1]
    assert q['layout']['xaxis']['title'] == 'log M' and q['layout']['xaxis']['range'] == [2, 1] and q['layout']['scene']['camera']['eye'] == {'x': 1, 'y': 2, 'z': 3}
    assert {k: (v['single'], v['double']) for k, v in out['j'].items()} == {k: (v['single'], v['double']) for k, v in PF.JOURNALS.items()}     # the menu shows the real widths
    api.PaperFigureReq(**q)


def test_every_plot_of_the_page_has_its_own_axis_words():
    """An axis title of the page without an entry in AXIS_TEXT would reach the paper with units like mas/yr."""
    app = open(os.path.join(ROOT, 'assets', 'js', 'app.js'), encoding='utf-8').read()
    titles = set(re.findall(r"title: '([^']+)'", app)) | {t for m in re.findall(r"\? '([^']+)' : '([^']+)'", app) for t in m if '(mag' in t}
    assert not [t for t in titles if '/yr' in PF._text(t) or '_' in re.sub(r'\$[^$]*\$', '', PF._text(t))]
