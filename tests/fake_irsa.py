"""Local stand-in for the IRSA dust upload form (tests only). Replies copy the pages IRSA returned on 2026-12-29: a status page while the job runs, a result page with
the link to extinction.tbl, and the IPAC table itself (17 columns). E(B-V) here is an invented smooth function of position."""
import re
import threading
from email import message_from_bytes
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

COLS = ('objname ra dec cutout_size E_B_V_SandF mean_E_B_V_SandF stdev_E_B_V_SandF max_E_B_V_SandF min_E_B_V_SandF AV_SandF '
        'E_B_V_SFD mean_E_B_V_SFD stdev_E_B_V_SFD max_E_B_V_SFD min_E_B_V_SFD AV_SFD errmsg').split()
WIDTH = [64, 15, 15, 16] + [18] * 12 + [128]


def sfd(ra, dec):
    return 0.12 + 0.02 * (ra - 289.0) + 0.01 * (dec + 16.0)


def table_text(pos):
    line = lambda v, s: s + s.join(str(x).ljust(w) for x, w in zip(v, WIDTH)) + s
    out = [f'\\Rows = {len(pos)}', '\\SFD: Schlegel et al. 1998 (ApJ 500, 525)', line(COLS, '|'), line(['char', 'double', 'double'] + ['float'] * 13 + ['char'], '|'),
           line(['', 'deg', 'deg', 'deg'] + ['mags'] * 12 + [''], '|')]
    for ra, dec in pos:
        e = sfd(ra, dec); s = 0.86 * e
        out.append(line(['', f'{ra:.6f}', f'{dec:.6f}', '5.0'] + [f'{x:.4f}' for x in (s, s, .004, s, s, 3.1 * s, e, e, .005, e, e, 3.1 * e)] + [''], ' '))
    return '\n'.join(out) + '\n'


class FakeIrsa:
    def __init__(self, n_wait=1, mangle=None, refuse=False):
        self.n_wait, self.mangle, self.refuse, self.uploads, self.polls, self.fields, self.cookies = n_wait, mangle, refuse, [], 0, None, []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, body, ctype='text/html'):
                b = body.encode(); self.send_response(200); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(b)))
                self.send_header('Set-Cookie', 'ISIS=TMP_x; path=/'); self.end_headers(); self.wfile.write(b)

            def _page(self):
                if outer.polls < outer.n_wait:
                    return ('<html><head><meta http-equiv="Refresh" content="15"></head><b> Your job is still running.  Execution time so far: 18 sec<p/></b>'
                            '<form method=get" action="/cgi-bin/bgTools/nph-bgEmail">\n   <input type="hidden" name="ws" value="/TMP_CM0nLq_2742226/bgTools/2742226">\n</form></html>')
                return (f'<html><b>E(B-V) + Extinction</b> <a href="{outer.url}/workspace/TMP_bbJR8Z_2742233/DUST/TBL_UPLOAD/extinction.tbl"><b>Download table</b></a>'
                        f'<a href="{outer.url}/workspace/TMP_bbJR8Z_2742233/DUST/TBL_UPLOAD/i100.tbl">Download table</a></html>')

            def do_POST(self):
                raw = self.rfile.read(int(self.headers['Content-Length']))
                outer.cookies.append(self.headers.get('Cookie'))
                if not self.path.startswith('/cgi-bin/bgTools/nph-bgExec'):
                    self.send_error(404); return
                msg = message_from_bytes(b'Content-Type: ' + self.headers['Content-Type'].encode() + b'\r\n\r\n' + raw)
                parts = {p.get_param('name', header='content-disposition'): p.get_payload(decode=True).decode() for p in msg.get_payload()}
                outer.fields = {k: v for k, v in parts.items() if k != 'upload'}
                if outer.refuse:
                    self._send('<html>ERROR: The upload table has no ra column.</html>'); return
                tab = parts['upload'].split('\n')
                assert [c.strip() for c in tab[0].strip('|').split('|')] == ['ra', 'dec'] and all(len(r) <= len(tab[0]) for r in tab)       # columns inside their bars
                outer.uploads.append([tuple(map(float, r.split())) for r in tab[3:] if r.strip()]); outer.polls = 0
                self._send(self._page())

            def do_GET(self):
                u = urlparse(self.path)
                if u.path == '/cgi-bin/bgTools/nph-bgMonitor':
                    assert re.fullmatch(r'/TMP_\w+/bgTools/\d+', parse_qs(u.query)['ws'][0])
                    outer.polls += 1; self._send(self._page())
                elif u.path.endswith('/extinction.tbl'):
                    pos = outer.uploads[-1]
                    self._send(table_text(outer.mangle(pos) if outer.mangle else pos), 'text/plain')
                else:
                    self.send_error(404)

        self.srv = HTTPServer(('127.0.0.1', 0), H)
        self.url = f'http://127.0.0.1:{self.srv.server_port}'
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def attach(self, setter, E):
        """setter = monkeypatch.setattr or setattr"""
        setter(E, 'IRSA_HOST', self.url); setter(E, 'IRSA_TABLE_URL', self.url + '/cgi-bin/bgTools/nph-bgExec')
        setter(E, 'IRSA_TABLE_MONITOR', self.url + '/cgi-bin/bgTools/nph-bgMonitor'); setter(E, 'IRSA_TABLE_POLL_S', 0.01); setter(E, 'IRSA_WAIT_S', 0.01)
        setter(E, 'NET_USE_SYSTEM_PROXY', False); setter(E, '_IRSA_STARS', {}); setter(E, '_IRSA_CACHE', {})

    def close(self):
        self.srv.shutdown(); self.srv.server_close()
