"""Plot toolbar: download button, no overlap with legend or title, pictures for papers; control panels without a sideways scroll bar.
TERMINOLOGY: arrange = plot-tools.js function that gives toolbar, title and legend their own space; paper picture = white background, darker colours.
WORKFLOW: 1) static wiring of the page; 2) plot-tools.js run in node with made-up plots; 3) styles of the panels and the help bubble."""
# ===================== GLOBAL CONFIGURATION =====================
import json
import os
import re
import shutil
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLBAR_BOTTOM_PX = 28                # height of one row of icons
# =================================================================
import pytest


def _read(*p):
    with open(os.path.join(ROOT, *p), encoding='utf-8') as f:
        return f.read()


APP, PANELS, TOOLS, PAGE, CSS = (_read('assets', 'js', 'app.js'), _read('assets', 'js', 'panels.js'), _read('assets', 'js', 'plot-tools.js'), _read('index.html'),
                                 _read('assets', 'css', 'styles.css'))
needs_node = pytest.mark.skipif(shutil.which('node') is None, reason='node not installed')


def node(expr):
    r = subprocess.run(['node', '-e', f'{TOOLS}\nconst P = globalThis.StarnestPlot; console.log(JSON.stringify({expr}))'], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_every_plot_uses_the_common_drawing_call_and_the_button():
    assert not re.search(r'Plotly\.(react|newPlot)\(', APP + PANELS)                       # a direct call would lose the spacing and the button
    assert 'modeBarButtonsToAdd: [StarnestPlot.downloadButton]' in APP and "'toImage'" in APP
    assert PAGE.index('assets/js/plot-tools.js') < PAGE.index('assets/js/app.js')
    app = _read('streamlit_app', 'streamlit_app.py')
    assert app.index('"plot-tools"') < app.index('"app"')


def test_every_plot_of_the_page_has_a_file_name():
    ids = set(re.findall(r'id="(plot-[\w-]+)"', PAGE)) | set(re.findall(r"plot\('([\w-]+)'", PANELS))
    ids -= {'plot-container'}
    named = set(re.findall(r"'([\w-]+)': '[\w]+'", TOOLS[TOOLS.index('FILE_NAMES'):TOOLS.index('const TASK')]))
    assert ids and ids <= named, ids - named


@needs_node
@pytest.mark.parametrize('width', [186, 262, 340, 774, 900, 1246])
def test_title_and_legend_stay_clear_of_the_icons(width):
    traces = "[{name:'Main Sequence (115)'},{name:'Pre-Main Sequence (29)'},{name:'PARSEC Gaia DR4 (logAge = 8.45, [M/H] = 0.01, A_V = 0.000)'}]"
    title = 'De-reddened CMD and PARSEC Isochrone (logAge = 8.45, [M/H] = 0.01)'
    a = node(f"P.arrange({width}, 550, {traces}, {{title:{{text:'{title}',font:{{size:13}}}},legend:{{font:{{size:10}}}}}})")
    rows = 2 if width < 222 else 1
    lines = a['title']['text'].split('<br>')
    if len(lines) == 1 and a['title']['pad']['t'] < TOOLBAR_BOTTOM_PX:                      # same line as the icons: only if the text ends before them
        assert a['margin']['l'] + len(title) * 13 * 0.56 <= width - 235
    else:
        assert a['title']['pad']['t'] >= rows * TOOLBAR_BOTTOM_PX
    assert a['margin']['t'] >= rows * TOOLBAR_BOTTOM_PX + 12                               # the plot, and a legend beside it, start below the icons
    if width < 1000:
        assert a['legend']['orientation'] == 'h' and a['legend']['y'] < 0                   # this long legend would take more than a third of the plot: below it
    else:
        assert a['legend']['orientation'] == 'v' and a['legend']['y'] == 1
    assert a['modebar']['orientation'] == 'h'


@needs_node
def test_short_legend_stays_beside_a_wide_plot():
    a = node("P.arrange(900, 540, [{name:'Member (144)'},{name:'Non-member (473)'}], {title:{text:'pmRA vs pmDE'}})")
    assert a['legend']['orientation'] == 'v' and a['legend']['x'] > 1 and a['legend']['y'] == 1
    assert 'legend' not in node("P.arrange(900, 540, [{name:'Member'}], {title:{text:'x'}})")


@needs_node
def test_paper_picture_is_readable_on_white_and_leaves_the_screen_alone():
    r = node("""(() => { const gd = { data: [{ marker: { color: ['#00FFFF', '#3b82f6'], line: { color: '#ffffff' } }, error_y: { color: '#e5e7eb' } }, { line: { color: '#facc15' } }, { marker: { color: 'rgba(0,0,0,0)' } }],
        layout: { paper_bgcolor: 'rgba(0,0,0,0)', font: { color: '#9ca3af' }, xaxis: { range: [1, 4] }, scene: { xaxis: {}, bgcolor: '#111' }, legend: {}, shapes: [{ line: { color: '#f59e0b' } }] } };
        const before = JSON.stringify(gd), f = P.exportFigure(gd, true), d = P.exportFigure(gd, false), c = (x) => P.contrastOnWhite(P.parseColor(x));
        return { same: before === JSON.stringify(gd), bg: f.layout.paper_bgcolor, dark: d.layout.paper_bgcolor, range: f.layout.xaxis.range, iso: f.data[1].line.color, none: f.data[2].marker.color,
                 contrast: [...f.data[0].marker.color, f.data[0].marker.line.color, f.data[0].error_y.color, f.data[1].line.color, f.layout.font.color, f.layout.shapes[0].line.color].map(c) }; })()""")
    assert r['same'] and r['bg'] == '#ffffff' and r['dark'].startswith('#') and r['range'] == [1, 4]
    assert min(r['contrast']) >= 3 and r['none'] == 'rgba(0,0,0,0)'


@needs_node
def test_file_name_has_cluster_and_plot():
    assert node("(globalThis.rawFileName = 'UPK_185_DR4_raw.csv', [P.fileName({id:'plot-cmd-iso'}, true, 'png'), P.fileName({id:'plot-imf'}, false, 'png')])") == [
        'UPK_185_CMD_isochrone_fit.png', 'UPK_185_mass_function_dark.png']


def test_icons_in_one_row_and_panels_scroll_only_up_and_down():
    assert re.search(r'\.modebar-btn svg \{ display: inline-block', CSS)                    # the CSS reset makes svg a block: icons in a column over the legend
    assert re.search(r'\.side-scroll \{[^}]*overflow-y: auto; overflow-x: hidden', CSS)
    assert '.tooltip-trigger::after' not in CSS and '#help-bubble' in CSS and 'initHelpBubble();' in APP       # a bubble inside the panel made it wider than its box


def test_home_page_describes_the_current_version():
    home = PAGE[PAGE.index('id="page-home"'):PAGE.index('id="home-workflow"')]
    assert 'Gaia DR4' in home and 'experimental' in home and 'saved as an image' in home
