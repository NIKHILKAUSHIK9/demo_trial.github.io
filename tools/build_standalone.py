"""Make the single-file scripts in standalone/ from the package, so that the web app and the scripts always run the same formulas.

TERMINOLOGY
  step       : a module of starnest/steps (membership, mass_function, ...). It imports functions from the package.
  standalone : the same step as ONE file: every function and setting that it needs is copied in, nothing of StarNest has to be installed.
  reachable  : used by the step directly or through another function; everything else is left out.
WORKFLOW
  1) read the package with Python's own parser (ast); 2) start at the names of the step and collect all reachable functions and settings; 3) take out the imports between
  StarNest modules (EXT.get_parsec -> get_parsec); two modules with the same name for different things: the name gets the module name as ending (COL_gmm);
  4) write: description, imports, RUN SETTINGS, METHOD SETTINGS, functions, terminal command.
USE
  python tools/build_standalone.py            write standalone/*.py
  python tools/build_standalone.py --check    compare only (exit code 1 when a file is out of date); the tests do this
Do not edit the files in standalone/ to change the method: edit starnest/ and run this script. Editing a copy for your own work is fine.
"""
from __future__ import annotations

import ast
import importlib
import os
import re
import sys

# ===================== GLOBAL CONFIGURATION =====================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, 'starnest')
OUT = os.path.join(ROOT, 'standalone')
STEPS = ('literature_lookup', 'gaia_file', 'membership', 'extinction', 'isochrone_cmd', 'isochrone_fit', 'mass_function', 'binaries_total_mass', 'kinematics', 'dynamics', 'journal_figure')
ORDER = ('gaia_release', 'ext_law', 'parsec_grid', 'imf', 'gmm', 'extinction_isochrone', 'binaries', 'kinematics', 'dynamics', 'stars', 'paper_figures', 'steps._terminal')   # a module comes after those it uses
PIP = {'sklearn': 'scikit-learn', 'PIL': 'pillow', 'yaml': 'PyYAML'}        # import name -> pip name
OPTIONAL = {'astroquery': 'E(B-V) from IRSA, literature lookup', 'astropy': 'E(B-V) from IRSA, orbit', 'requests': 'isochrones from CMD', 'galpy': 'orbit', 'dustmaps': 'Bayestar dust', 'pyarrow': 'local isochrone grid'}
RULE = '# ' + '=' * 100
# =================================================================


class Module:
    """One source file cut into its top-level pieces: {name: (first line, last line, node)}."""
    def __init__(self, name: str):
        self.name = name
        self.src = open(os.path.join(PKG, *name.split('.')) + '.py', encoding='utf-8').read()
        self.lines = self.src.split('\n')
        self.tree = ast.parse(self.src)
        self.alias, self.direct, self.imports, self.pieces = {}, {}, [], []          # alias: EXT -> module; direct: name -> (module, name); pieces: (names, start, end, node)
        for n in ast.walk(self.tree):
            if isinstance(n, ast.ImportFrom) and n.level:
                self._relative(n)
        end = 0
        self.doc = ast.get_docstring(self.tree, clean=False)
        for n in self.tree.body:
            first = min([n.lineno] + [d.lineno for d in getattr(n, 'decorator_list', [])])
            if isinstance(n, (ast.Import, ast.ImportFrom)) or (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)):
                if isinstance(n, (ast.Import, ast.ImportFrom)) and not getattr(n, 'level', 0) and getattr(n, 'module', '') != '__future__':
                    self.imports.append(n)
                end = n.end_lineno
                continue
            start = end                                                              # comment lines above a piece belong to it ...
            while start < first - 1 and (not self.lines[start].strip() or self.lines[start].startswith(' ')):
                start += 1                                                           # ... indented ones to the piece before
            if self.pieces:
                last = self.pieces[-1]
                k = last[2]
                while k < first - 1 and self.lines[k].startswith(' ') and self.lines[k].strip().startswith('#'):
                    k += 1
                last[2] = k
            self.pieces.append([self._names(n), start, n.end_lineno, n])
            end = n.end_lineno

    def _relative(self, n):
        base = self.name.split('.')[:-n.level] if n.level > 1 or '.' in self.name else []
        if '.' in self.name:                                                         # steps.x: one dot = steps, two dots = starnest
            base = ['steps'] if n.level == 1 else []
        for a in n.names:
            full = '.'.join(base + ([n.module] if n.module else []) + [a.name])
            if os.path.isfile(os.path.join(PKG, *full.split('.')) + '.py'):
                self.alias[a.asname or a.name] = full
            else:
                self.direct[a.asname or a.name] = ('.'.join(base + [n.module]), a.name)

    @staticmethod
    def _names(n):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            return [n.name]
        t = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AnnAssign) else []
        return [q.id for x in t for q in ast.walk(x) if isinstance(q, ast.Name)]

    def uses(self, node):
        """(module, name) of everything in this node that lives at the top level of a StarNest module."""
        own = {k for p in self.pieces for k in p[0]}
        for q in ast.walk(node):
            if isinstance(q, ast.Attribute) and isinstance(q.value, ast.Name) and q.value.id in self.alias:
                yield self.alias[q.value.id], q.attr
            elif isinstance(q, ast.Name) and q.id in self.direct:
                yield self.direct[q.id]
            elif isinstance(q, ast.Name) and q.id in own:
                yield self.name, q.id


def collect(step: str, mods: dict) -> set:
    """All (module, name) that the step needs. Pieces without a name (statements at the top level of the step) count as used."""
    m = mods[step]
    todo, seen = [u for p in m.pieces for u in m.uses(p[3])] + [(step, k) for p in m.pieces for k in p[0]], set()
    while todo:
        key = todo.pop()
        if key in seen:
            continue
        seen.add(key)
        mod, name = key
        piece = next((p for p in mods[mod].pieces if name in p[0]), None)
        if piece is None:
            if name in mods[mod].direct:                                             # re-exported name
                todo.append(mods[mod].direct[name]); continue
            raise SystemExit(f'{step}: {mod}.{name} not found')
        todo += list(mods[mod].uses(piece[3])) + [(mod, k) for k in piece[0]]
    return seen


def rewrite(m: Module, piece: list, rename: dict, final) -> list:
    """Source lines of one piece without imports between StarNest modules; EXT.x -> x; colliding names renamed."""
    _, start, end, node = piece
    lines, edits, drop = m.lines[start:end], [], set()
    for q in ast.walk(node):
        if isinstance(q, ast.ImportFrom) and q.level:
            drop |= set(range(q.lineno, q.end_lineno + 1))
        elif isinstance(q, ast.Attribute) and isinstance(q.value, ast.Name) and q.value.id in m.alias:
            edits.append((q.lineno, q.col_offset, q.end_lineno, q.end_col_offset, final((m.alias[q.value.id], q.attr))))
        elif isinstance(q, ast.Name) and (q.id in m.direct or (m.name, q.id) in rename):
            new = final(m.direct.get(q.id, (m.name, q.id)))
            if new != q.id:
                edits.append((q.lineno, q.col_offset, q.end_lineno, q.end_col_offset, new))
    for l0, c0, l1, c1, new in sorted(set(edits), reverse=True):
        assert l0 == l1
        b = lines[l0 - start - 1].encode()
        lines[l0 - start - 1] = (b[:c0] + new.encode() + b[c1:]).decode()
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and (m.name, node.name) in rename:
        i = node.lineno - start - 1
        lines[i] = lines[i].replace(node.name, rename[(m.name, node.name)], 1)
    return [x for i, x in enumerate(lines, start + 1) if i not in drop]


def import_lines(m: Module, pieces: list, text: str) -> set:
    out = set()
    for n in m.imports:
        for a in n.names:
            used = (a.asname or a.name).split('.')[0]
            if re.search(rf'(?<![\w.]){re.escape(used)}\b', text):
                what = a.name + (f' as {a.asname}' if a.asname else '')
                out.add(f'import {what}' if isinstance(n, ast.Import) else f'from {n.module} import {what}')
    return out


def plain_value(line: str, mod: str) -> str:
    """BINARY_FRACTION = F_BIN  # ... -> BINARY_FRACTION = 0.5  # ...: a setting that repeats a default of a module shows the number itself."""
    m = re.match(r'(\w+(?:, \w+)*) = (?!None|True|False)([A-Z]\w*(?:, [A-Z]\w*)*)(\s*#.*)?$', line)
    if not m:
        return line
    sys.path.insert(0, ROOT)
    values = [getattr(importlib.import_module('starnest.' + mod), k) for k in m[1].split(', ')]
    return f"{m[1]} = {', '.join(map(repr, values))}{m[3] or ''}"


def merged(tops: set) -> set:
    """from x import a / from x import b -> from x import a, b"""
    out, by = set(), {}
    for x in tops:
        if x.startswith('from '):
            by.setdefault(x.split()[1], []).append(x.split(' import ', 1)[1])
        else:
            out.add(x)
    return out | {f"from {m} import {', '.join(sorted(v))}" for m, v in by.items()}


def packages(text: str, top: set) -> tuple:
    """(needed, optional) pip names."""
    std = set(sys.stdlib_module_names)
    every = {q.split('.')[0] for q in re.findall(r'^\s*(?:import|from)\s+([\w.]+)', text, re.M)} - std - {'__future__', 'mpl_toolkits'}
    need = {x.split()[1].split('.')[0] for x in top} - std
    need |= {q for q in every if q not in OPTIONAL and q != 'urllib3'}
    return sorted(PIP.get(q, q) for q in need), sorted(q for q in every - need if q in OPTIONAL)


def build(step: str, mods: dict) -> str:
    full = f'steps.{step}'
    used = collect(full, mods)
    order = list(ORDER) + [f'steps.{s}' for s in STEPS if s != step] + [full]
    owners: dict = {}
    for mod, name in used:
        if name not in mods[mod].direct or any(name in p[0] for p in mods[mod].pieces):
            owners.setdefault(name, []).append(mod)
    rename = {(mod, name): f"{name}_{mod.split('.')[-1].strip('_')}" for name, ms in owners.items() if len(ms) > 1 for mod in ms if mod != full}

    def final(key):
        while key[1] in mods[key[0]].direct and not any(key[1] in p[0] for p in mods[key[0]].pieces):
            key = mods[key[0]].direct[key[1]]
        return rename.get(key, key[1])
    settings, functions, own_settings, more_settings, own_functions, tops = [], [], [], [], [], set()
    for mod in order:
        m = mods[mod]
        a = next((i for i, x in enumerate(m.lines) if 'GLOBAL CONFIGURATION' in x or 'RUN SETTINGS' in x), 0)
        b = next((i for i, x in enumerate(m.lines[a + 1:], a + 1) if re.match(r'# =+$', x)), 0)
        cfg, fun, text = [], [], ''
        for p in m.pieces:
            if mod != full and not any((mod, k) in used for k in p[0]):
                continue
            if isinstance(p[3], ast.If) and mod != full:
                continue
            q = [x for x in rewrite(m, p, rename, final) if not (x.startswith('# =') or re.match(r'# =+ (GLOBAL CONFIG|RUN SETT)', x))]
            while q and not q[0].strip():
                q.pop(0)
            text += '\n'.join(q) + '\n'
            if a < p[3].lineno <= b + 1 and isinstance(p[3], (ast.Assign, ast.AnnAssign)):
                cfg += q
            else:
                fun.append('\n'.join(q).rstrip())
        tops |= import_lines(m, m.pieces, text)
        if mod == full:
            own_settings, own_functions = cfg, fun
        else:
            if cfg and mod.startswith('steps.'):                                      # settings of a step that this one uses, output folder, figure files: for the user
                more_settings += [x for x in cfg if x.strip()]
            elif cfg:
                settings += [f'# --- {mod.split(".")[-1].strip("_")} ---'] + cfg
            if fun:
                functions += [f'{RULE}\n# from starnest/{mod.replace(".", "/")}.py\n{RULE}'] + fun
    body = '\n\n\n'.join(functions + [f'{RULE}\n# this step\n{RULE}'] + own_functions)
    need, opt = packages('\n'.join(sorted(tops)) + '\n' + body, tops)
    doc = mods[full].doc.strip('\n')
    head = [f'"""{doc}', '', 'ONE FILE, NOTHING ELSE OF STARNEST NEEDED: copy it, install the packages, run it.', f"  pip install {' '.join(need)}" + (f"        # optional: {', '.join(f'{q} ({OPTIONAL[q]})' for q in opt)}" if opt else ''),
            f'  python {step}.py --help            all options;  in Python or a notebook:  from {step} import run',
            f'Settings: RUN SETTINGS (your data) and METHOD SETTINGS (thresholds) below. Made from the package StarNest by tools/build_standalone.py (source: starnest/steps/{step}.py).', '"""',
            'from __future__ import annotations', '']
    std = set(sys.stdlib_module_names)
    tops = merged(tops)
    a, b = sorted(x for x in tops if x.split()[1].split('.')[0] in std), sorted(x for x in tops if x.split()[1].split('.')[0] not in std)
    first = [plain_value(x, full) for x in own_settings if x.strip()] + more_settings
    first.sort(key=lambda x: not x.startswith('INPUT_FILE'))                                        # the input file on top, the rest in its order
    out = head + a + [''] + b + ['', '# ===================== GLOBAL CONFIGURATION: RUN SETTINGS (change these) ====================='] + first + ['']
    out += ['# ===================== GLOBAL CONFIGURATION: METHOD SETTINGS (same values as the web app) ====================='] + settings
    out += [RULE, '', '', body]
    return re.sub(r'\n{4,}', '\n\n\n', '\n'.join(out)).rstrip() + '\n'


def main(argv=None):
    if sys.version_info < (3, 12):
        sys.exit('needs Python 3.12 or newer (older versions report wrong positions inside f-strings)')
    check = '--check' in (argv if argv is not None else sys.argv[1:])
    mods = {m: Module(m) for m in list(ORDER) + [f'steps.{s}' for s in STEPS]}
    os.makedirs(OUT, exist_ok=True)
    stale = []
    for s in STEPS:
        text, p = build(s, mods), os.path.join(OUT, f'{s}.py')
        old = open(p, encoding='utf-8').read() if os.path.isfile(p) else None
        if old != text:
            stale.append(s)
            if not check:
                with open(p, 'w', encoding='utf-8', newline='\n') as fh:
                    fh.write(text)
        print(f'{s:<22}{text.count(chr(10)):>6} lines  ' + ('unchanged' if old == text else 'OUT OF DATE' if check else 'written'))
    if check and stale:
        sys.exit('standalone/ is out of date: run python tools/build_standalone.py')


if __name__ == '__main__':
    main()
