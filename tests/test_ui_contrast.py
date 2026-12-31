"""Readability of dropdown lists and panel buttons (static check of the shipped CSS / JS; no browser needed).
TERMINOLOGY: option list = the pop-up of a <select>, drawn by the browser itself; BTN = class string of the main button on every Python-only panel.
WORKFLOW: 1) the option list must carry its own dark background and light text; 2) BTN must set its own text colour (the panel rows are grey text)."""
# ===================== GLOBAL CONFIGURATION =====================
import os
import re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSS, PANELS, PAGE = (os.path.join(ROOT, *p) for p in (('assets', 'css', 'styles.css'), ('assets', 'js', 'panels.js'), ('index.html',)))
# =================================================================


def _read(p):
    with open(p, encoding='utf-8') as f:
        return f.read()


def test_option_lists_have_their_own_dark_colours():
    rule = re.search(r'select option[^{]*\{([^}]*)\}', _read(CSS)).group(1)
    bg, fg = (re.search(k + r':\s*#([0-9a-f]{6})', rule).group(1) for k in ('background-color', '(?<!-)color'))
    lum = lambda h: sum(int(h[i:i + 2], 16) for i in (0, 2, 4)) / 3
    assert lum(bg) < 60 and lum(fg) > 200


def test_panel_buttons_match_the_run_gmm_button():
    btn = re.search(r"const BTN = '([^']+)'", _read(PANELS)).group(1).split()
    run = re.search(r'id="btn-run-gmm" class="([^"]+)"', _read(PAGE)).group(1).split()
    assert 'text-white' in btn                                                     # else the label inherits text-gray-400 from its row
    assert set(run) - {'w-full'} <= set(btn)
