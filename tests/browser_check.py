"""End-to-end check of the page in a real browser (Chromium via Playwright). NOT collected by pytest (name does not start with test_); run:
    python tests/browser_check.py           # exit 0 = every check passed, 1 = at least one failed
TERMINOLOGY: E2E = drive the real page; forced mismatch = release selector set to DR3 while the file is DR4 (or the reverse); browser-only = the
Python back end is blocked, so the in-browser engine answers (the DR4 aliases are what lets it read an Archive-named file).
WORKFLOW: start the app (uvicorn) -> case A DR3 file -> case B DR4 file -> case C forced mismatch both ways (file refused, message shown, nothing loaded)
-> case D DR4 file with the back end blocked (aliases + approximate-engine warning, GMM still runs) -> print PASS / FAIL per check.
Passed when A and B work end to end AND C shows a mismatch warning."""
# ===================== GLOBAL CONFIGURATION =====================
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 8765
CDN = os.environ.get('STARNEST_E2E_CDN', '')       # folder holding node_modules/gsap and node_modules/plotly.js-dist-min (page libraries served offline)
N_CL, N_FLD = 150, 400                              # synthetic cluster / field stars
GMM_TIMEOUT_MS = 120000
DIST_PC, HALF_WIDTH_PC = 341, 195.5                 # window of the synthetic cluster (parallax 2.94 mas); the page has no default distance
# =================================================================
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
from playwright.sync_api import sync_playwright  # noqa: E402
from test_methods import gaia_like  # noqa: E402
from test_release import to_dr4  # noqa: E402

results = []


def check(name, ok, detail=''):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def route_factory(block_api):
    def route(r):
        u = r.request.url
        if block_api and '/api/' in u:
            return r.abort()
        if CDN and 'gsap' in u:
            return r.fulfill(path=CDN + '/node_modules/gsap/dist/gsap.min.js', content_type='application/javascript')
        if CDN and 'plotly' in u:
            return r.fulfill(path=CDN + '/node_modules/plotly.js-dist-min/plotly.min.js', content_type='application/javascript')
        if 'tailwindcss' in u:
            return r.fulfill(body="window.tailwind = window.tailwind || {}; var st=document.createElement('style'); st.textContent='.hidden{display:none !important}'; document.head.appendChild(st);", content_type='application/javascript')
        if u.endswith('.css') or 'fonts.googleapis' in u:
            return r.fulfill(body='', content_type='text/css')
        if u.startswith(f'http://127.0.0.1:{PORT}'):
            return r.continue_()
        return r.fulfill(body='', status=200)
    return route


def open_page(b, block_api=False):
    pg = b.new_page(viewport=dict(width=1500, height=1000))
    errs = []
    pg.on('pageerror', lambda e: errs.append(str(e)))
    pg.route('**/*', route_factory(block_api))
    pg.goto(f'http://127.0.0.1:{PORT}/')
    pg.wait_for_timeout(1500)
    pg.click('button[data-page="membership"]')
    pg.wait_for_timeout(400)
    return pg, errs


def run_gmm(pg):
    pg.fill('#input-distance', str(DIST_PC))
    pg.fill('#input-half-width', str(HALF_WIDTH_PC))
    pg.click('#btn-run-gmm')
    pg.wait_for_function("document.querySelector('#toast-container') && document.querySelector('#toast-container').innerText.includes('GMM complete')", timeout=GMM_TIMEOUT_MS)


def main():
    tmp = tempfile.mkdtemp()
    dr3 = gaia_like(N_CL, N_FLD)
    dr4 = to_dr4(dr3)
    p3, p4 = os.path.join(tmp, 'dr3.csv'), os.path.join(tmp, 'dr4.csv')
    dr3.to_csv(p3, index=False)
    dr4.to_csv(p4, index=False)
    srv = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'starnest.api:app', '--port', str(PORT), '--log-level', 'warning'], cwd=ROOT)
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{PORT}/api/health', timeout=1)
                break
            except Exception:
                time.sleep(0.5)
        with sync_playwright() as p:
            b = p.chromium.launch()

            # ---- A: DR3 file
            pg, errs = open_page(b)
            pg.set_input_files('#file-raw-data', p3)
            pg.wait_for_selector('#rel-badge', timeout=20000)
            t = pg.inner_text('#rel-badge')
            check('A badge says Gaia DR3, epoch J2016.0', 'Gaia DR3' in t and 'J2016.0' in t, repr(t))
            check('A cut inputs keep DR3 values', pg.input_value('#input-ruwe') == '1.6' and pg.input_value('#input-nper') == '10')
            check('A DR4 controls disabled', pg.is_disabled('#rel-preset') and pg.is_disabled('#rel-drop'))
            check('A no warnings list', not pg.is_visible('#rel-warnings'))
            run_gmm(pg)
            check('A GMM runs on the DR3 file', True)
            pg.click('button[data-page="kinematics"]')
            pg.wait_for_timeout(600)
            check('A epoch chip visible on the kinematics page', 'J2016.0' in pg.inner_text('#epoch-chip'))
            check('A no page errors', not errs, str(errs))
            pg.close()

            # ---- B: DR4 file (Python back end)
            pg, errs = open_page(b)
            pg.set_input_files('#file-raw-data', p4)
            pg.wait_for_selector('#rel-badge', timeout=20000)
            t = pg.inner_text('#rel-badge')
            check('B badge says Gaia DR4, epoch J2017.5, per-star bias', 'Gaia DR4' in t and 'J2017.5' in t and 'per-star bias' in t, repr(t))
            check('B cut inputs follow the DR4 preset', pg.input_value('#input-ruwe') == '1.4' and pg.input_value('#input-nper') == '19')
            check('B DR4 controls enabled, drop + keep checked', pg.is_enabled('#rel-drop') and pg.is_checked('#rel-drop') and pg.is_checked('#rel-keep'))
            check('B back-end upload accepted the Archive file', pg.evaluate('window.rawFileName') == 'dr4.csv')
            rng = pg.evaluate('StarnestRelease.gRange([6, 12, 20])')
            check('B completeness axis reaches DR4 depth', rng[1] >= 21.5, str(rng))
            run_gmm(pg)
            check('B GMM runs on the DR4 file', True)
            pg.click('button[data-page="kinematics"]')
            pg.wait_for_timeout(600)
            check('B epoch chip visible on the kinematics page and says J2017.5', 'J2017.5' in pg.inner_text('#epoch-chip'))
            check('B no page errors', not errs, str(errs))
            pg.close()

            # ---- C: forced mismatch, both ways
            pg, errs = open_page(b)
            pg.select_option('#rel-release', 'DR3')
            pg.set_input_files('#file-raw-data', p4)
            pg.wait_for_selector('#rel-error', timeout=20000)
            t = pg.inner_text('#rel-error')
            check('C DR4 file forced to DR3: mismatch warning shown', 'DR4-only' in t, repr(t[:120]))
            check('C gmm error box visible and nothing loaded', pg.is_visible('#gmm-error-box') and not pg.evaluate('window.rawFileName'))
            pg.select_option('#rel-release', 'DR4')
            pg.set_input_files('#file-raw-data', p3)
            pg.wait_for_function("document.querySelector('#rel-error') && document.querySelector('#rel-error').innerText.includes('VizieR')", timeout=20000)
            check('C DR3 file forced to DR4: mismatch warning shown', True)
            pg.select_option('#rel-release', 'auto')
            pg.wait_for_selector('#rel-badge', timeout=20000)
            check('C back to Auto-detect loads the file again', 'Gaia DR3' in pg.inner_text('#rel-badge'))
            pg.close()

            # ---- D: back end blocked, DR4 file in the browser engine
            pg, errs = open_page(b, block_api=True)
            pg.wait_for_timeout(1500)
            pg.set_input_files('#file-raw-data', p4)
            pg.wait_for_selector('#rel-badge', timeout=20000)
            t = pg.inner_text('#rel-badge') + pg.inner_text('#rel-status')
            check('D aliases let the browser read the Archive file (DR4 badge)', 'Gaia DR4' in t, repr(t[:100]))
            check('D approximate-engine warning shown', 'In-browser engine: approximate' in pg.inner_text('#rel-status'))
            run_gmm(pg)
            check('D in-browser GMM runs on the aliased DR4 file', True)
            check('D no page errors', not errs, str(errs))
            pg.close()
            b.close()
    finally:
        srv.terminate()
    ok = all(results)
    print(f"\n{sum(results)}/{len(results)} checks passed -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
