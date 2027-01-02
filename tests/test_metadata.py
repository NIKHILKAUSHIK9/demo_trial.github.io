"""Metadata tests: citation metadata, placeholders, engine banner wiring, README against the files and the code.
TERMINOLOGY: CFF = CITATION.cff (GitHub "Cite this repository"); Zenodo JSON = .zenodo.json; footer BibTeX = the constants in assets/js/footer.js.
WORKFLOW: the software title / authors / version and the paper title / authors must be identical in every place they are written; no TODO or dead
link may ship; every file the README names must exist, every section it points to too; its DR3 / DR4 table must state the presets of the code."""
# ===================== GLOBAL CONFIGURATION =====================
import json, os, re, shutil, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
PLACEHOLDER_SCAN = ('README.md', 'index.html', 'CITATION.cff', '.zenodo.json', 'examples/config.example.yaml', 'assets/js/app.js',
                    'assets/js/panels.js', 'assets/js/release.js', 'assets/js/footer.js', 'assets/css/styles.css')
# =================================================================
import pytest
import yaml


def _read(rel):
    return open(os.path.join(ROOT, rel), encoding='utf-8').read()


CFF = yaml.safe_load(_read('CITATION.cff'))
ZEN = json.loads(_read('.zenodo.json'))
FOOTER = _read('assets/js/footer.js')


def _bib_field(block, name):
    m = re.search(rf'{name}\s*=\s*\{{(.*)\}},?\s*$', block, re.M)
    assert m, name
    return m.group(1)


def _footer_block(const):
    m = re.search(rf'const {const} = `(.*?)`;', FOOTER, re.S)
    assert m, const
    return m.group(1)


def _bib_authors(block):
    out = []
    for a in _bib_field(block, 'author').split(' and '):
        a = a.strip()
        out.append(a[1:-1] if a.startswith('{') else a)                       # '{Monu}' -> 'Monu'
    return out


def _cff_names(authors):
    return [f"{a['family-names']}, {a['given-names']}" if 'given-names' in a else a['family-names'] for a in authors]   # Monu: single name


def test_cff_structure_and_unpublished_paper():
    for k in ('cff-version', 'message', 'title', 'authors', 'version', 'license', 'repository-code'):
        assert k in CFF, k
    assert CFF['type'] == 'software'
    paper = next(r for r in CFF['references'] if r['type'] == 'unpublished')
    assert paper['status'] == 'in-preparation'
    for forbidden in ('journal', 'volume', 'issue', 'start', 'end', 'doi', 'pages', 'identifiers'):
        assert forbidden not in paper, f'an unpublished paper must not carry {forbidden}'
    assert 'preferred-citation' not in CFF, 'the unpublished paper must not become the preferred citation'


def test_cff_references_cite_the_verified_papers():
    refs = {r['title']: r for r in CFF['references']}
    a = refs['Revisiting the mass of open clusters with Gaia data']
    assert (a['volume'], a['start'], a['year']) == (525, 2315, 2023)
    k = refs['Astrophysical parameters of Galactic open clusters']
    assert (k['volume'], k['start'], k['end'], k['year']) == (438, 1163, 1173, 2005)


def test_version_is_identical_everywhere():
    init = _read('starnest/__init__.py')
    v = re.search(r"__version__\s*=\s*'([^']+)'", init).group(1)
    assert CFF['version'] == ZEN['version'] == v
    assert re.search(rf'version\s*=\s*"{re.escape(v)}"', _read('pyproject.toml'))
    assert re.search(rf'version\s*=\s*\{{{re.escape(v)}\}}', _footer_block('BIBTEX_REPO'))


def test_software_title_and_authors_identical_in_cff_zenodo_footer():
    repo = _footer_block('BIBTEX_REPO')
    title = _bib_field(repo, 'title')
    assert title.startswith('{') and title.endswith('}')
    title = title[1:-1]
    assert CFF['title'] == ZEN['title'] == title
    cff_names = _cff_names(CFF['authors'])
    assert cff_names == [c['name'] for c in ZEN['creators']] == _bib_authors(repo)


def test_paper_title_and_author_order_identical_in_cff_and_footer():
    paper = next(r for r in CFF['references'] if r['type'] == 'unpublished')
    bib = _footer_block('BIBTEX_PAPER')
    assert bib.startswith('@unpublished{'), 'an unpublished paper is @unpublished, not @article'
    assert 'journal' not in bib and 'doi' not in bib.lower()
    assert _bib_field(bib, 'title') == paper['title']
    assert _bib_authors(bib) == _cff_names(paper['authors'])
    assert str(paper['year']) in _bib_field(bib, 'year')
    bibitem = _footer_block('BIBITEM_PAPER')
    assert paper['title'] in bibitem and 'in preparation' in bibitem


def test_zenodo_json_fields():
    assert ZEN['upload_type'] == 'software' and ZEN['access_right'] == 'open' and ZEN['license'] == 'MIT'
    assert ZEN['creators'] and all(c['name'] for c in ZEN['creators'])
    assert 'publication_date' not in ZEN, 'Zenodo sets the date at release time'


def test_no_placeholders_ship():
    bad = re.compile(r'TODO|FIXME')
    for rel in PLACEHOLDER_SCAN:
        assert not bad.search(_read(rel)), f'{rel} still contains a TODO / FIXME'
    assert "PAPER_DOI_URL     = '#'" not in FOOTER and 'journal      = {In preparation}' not in FOOTER
    assert re.search(r"const PAPER_DOI_URL\s*= '';", FOOTER), 'empty = the Paper / DOI button is hidden'
    assert 'coming soon' not in FOOTER


def test_paper_button_is_hidden_not_dead():
    assert "if (!PAPER_DOI_URL)" in FOOTER and "a.style.display = 'none'" in FOOTER
    assert 'data-paper-link' in _read('index.html')


def test_engine_banner_wiring():
    html, app = _read('index.html'), _read('assets/js/app.js')
    assert html.count('id="engine-approx-banner"') == 1
    assert 'display:none' in re.search(r'<div id="engine-approx-banner"[^>]*>', html).group(0), 'hidden until the probe fails'
    assert html.index('id="engine-approx-banner"') < html.index('<main id="pages-container"')
    assert 'approximate, not the published method' in html
    assert "backendAlive === false" in app and "getElementById('engine-approx-banner')" in app


def test_readme_attribution_and_references():
    r = _read('README.md')
    assert 'not a strict replication' in r and 'inspired by' in r
    assert 'MNRAS 525, 2315' in r
    assert re.search(r'^20\. Kharchenko', r, re.M) and re.search(r'^21\. Cummings', r, re.M)
    assert 'in preparation' in r and 'unpublished working paper' in r
    assert 'Relation to Almeida et al. (2023)' in r


def test_readme_difference_table_matches_code():
    """The 'what differs' claims are about the code: if the code changes, the README must too."""
    b = _read('starnest/binaries.py')
    assert 'F_BIN = 0.5' in b and 'N_SYNTH = 10000' in b
    assert not re.search(r'rng\.normal|photometric err', b, re.I), 'README says no photometric errors are injected into the synthetic cluster'
    assert 'IFMR_PIECES = ((0.87, 2.8' in b and '8.2, 0.0835, 0.565))' in b          # README: 0.87 to 8.2 Msun
    api = _read('starnest/api.py')
    assert "f_bin = float(p.get('f_bin', BIN.F_BIN))" in api and 'BIN.cluster_mass(tab, mle, m_to, f_bin=f_bin' in _read('starnest/stars.py')   # README: assumed F_BIN, not measured


@pytest.mark.skipif(shutil.which('cffconvert') is None, reason='cffconvert not installed')
def test_cff_validates_with_cffconvert():
    import subprocess
    r = subprocess.run(['cffconvert', '--validate', '-i', os.path.join(ROOT, 'CITATION.cff')], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def _sections(readme):
    return set(re.findall(r'^#{2,3} (\d+(?:\.\d+)?)\.? ', readme, re.M))


def test_readme_sections_and_links_exist():
    r = _read('README.md')
    have = _sections(r)
    text = r[:r.index('## 17. References')]
    for name, t in (('README.md', text), ('SECURITY.md', _read('SECURITY.md')), ('CHANGELOG.md', _read('CHANGELOG.md')), ('CITATION.cff', _read('CITATION.cff')),
                    ('.zenodo.json', _read('.zenodo.json')), ('standalone/README.md', _read('standalone/README.md')), ('examples/config.example.yaml', _read('examples/config.example.yaml'))):
        for group in re.findall(r'[Ss]ections? (\d+(?:\.\d+)?(?:(?:, | and )\d+(?:\.\d+)?)*)', t):
            for n in re.split(r', | and ', group):
                assert n in have, f'{name} points to section {n}, which does not exist'
    anchors = {re.sub(r'[^\w\- ]', '', h.lower()).strip().replace(' ', '-') for h in re.findall(r'^#{2,3} (.+)$', r, re.M)}
    for a in re.findall(r'\]\(#([^)]+)\)', r):
        assert a in anchors, f'dead link #{a}'


def test_readme_names_only_files_that_exist():
    r = _read('README.md')
    top = ('starnest', 'standalone', 'tools', 'examples', 'tests', 'assets', 'streamlit_app', 'images', '.github')
    found = set(re.findall(r'(?<![\w./-])((?:' + '|'.join(map(re.escape, top)) + r')/[\w./-]*\w)', r))
    assert len(found) > 10
    for f in found:
        assert os.path.exists(os.path.join(ROOT, f)), f'README names {f}, which does not exist'
    block = r[r.index('## 13. Repository layout'):r.index('## 14. Tests and style')]
    for folder in ('starnest', 'assets/js'):                                    # every module and script stands in the layout
        for f in os.listdir(os.path.join(ROOT, folder)):
            if f.endswith(('.py', '.js')) and not f.startswith('__'):
                assert f in block, f'{folder}/{f} is missing in the repository layout'
    for f in os.listdir(os.path.join(ROOT, 'standalone')):
        if f.endswith('.py'):
            assert f'`{f}`' in r, f'single file {f} is missing in the README'


def test_readme_release_table_matches_the_code():
    from starnest import gaia_release as R, gmm as G, kinematics as K
    r = _read('README.md')
    row = {m.group(1).strip().strip('`'): (m.group(2), m.group(3)) for m in re.finditer(r'^\| ([^|]+) \| ([^|]+) \| ([^|]+) \|', r[r.index('### 9.4'):r.index('### 9.5')], re.M)}
    for name, key in (('RUWE', 'RUWE_MAX'), ('Nper', 'NPER_MIN')):
        for cell, rel in zip(row[name], ('DR3', 'DR4')):
            assert float(re.search(r'[\d.]+', cell).group()) == G.QUALITY_BY_RELEASE[rel][key], (name, rel)
    assert [f"J{R.EPOCH[x]:.1f}" in c for x, c in zip(('DR3', 'DR4'), row['Epoch shown and saved'])] == [True, True]
    assert str(K.PM_FLOOR_BY_EPOCH[R.EPOCH['DR4']]) in row['Systematic error of the mean proper motion'][1]
    assert all(str(v) in row['Magnitudes'][1] for v in R.PHOT_OFFSET_DR4_MINUS_DR3.values())
    query = r[r.index('SELECT source_id'):r.index('FROM gaiadr4.gaia_source')]
    cols = re.findall(r'[a-z_0-9]+', query.replace('SELECT', ''))
    need = {a for a, b in R.ARCHIVE_TO_INTERNAL.items() if b in G.REQUIRED_COLUMNS} | {'ra', 'dec', R.BIAS_COLUMN, 'unreliable_astrometry'} | set(R.PHOT_ERR_COLUMNS.values()) | set(R.GSP_COLUMNS)
    assert need <= set(cols), f'the DR4 query lacks {sorted(need - set(cols))}'


def test_example_config_is_valid(tmp_path):
    from starnest import cli
    cfg = yaml.safe_load(_read('examples/config.example.yaml'))
    for c in cfg['clusters']:
        (tmp_path / c['csv']).write_text('x\n')
    p = tmp_path / 'config.yaml'; p.write_text(_read('examples/config.example.yaml'), encoding='utf-8')
    assert [c['name'] for c in cli.load_config(str(p))['clusters']] == ['UPK_545', 'UPK_185']
    assert not {'ruwe_max', 'nper_min'} & set(cfg['defaults']['gmm']), 'a fixed cut here would overrule the preset of the release'


def test_cluster_parameters_are_credited_to_their_real_sources():
    """COCD (2005) was the only source named, but it lists three of the six clusters. Page and README must name the same works, and each must be a numbered reference."""
    html, r = _read('index.html'), _read('README.md')
    assert 'Cluster parameters: COCD' not in html and '<dd>COCD' not in html
    table = re.search(r'<details id="param-sources".*?</details>', html, re.S).group(0)
    shown = [re.sub(r'&amp;', '&', x) for x in re.findall(r'<a [^>]*>([^<]+)</a>', table)]
    assert len(set(shown)) >= 12
    refs, sec = r[r.index('## 17. References'):], r[r.index('### Where the cluster parameters come from'):r.index('### Relation to Almeida')]
    for s in set(shown):
        year, first = re.search(r'\d{4}', s).group(0), re.split(r' et al| & |, ', s)[0]
        assert re.search(rf'^\d+\. [^\n]*{re.escape(first)}[^\n]*{year}', refs, re.M), f'{s} has no reference in README section 17'
        assert first in sec and year in sec, f'{s} is on the page but not in README section 16'
    for n in re.findall(r'(?<![\w)\]])\[([1-9]\d*)\]', r):
        assert re.search(rf'^{n}\. ', refs, re.M), f'reference [{n}] does not exist'
    for c in ('Haffner 14', 'Melotte 111', 'NGC 2910', 'Ruprecht 147', 'UBC 52', 'UPK 545', '25 '):
        assert f'>{c}' in table and f'| {c}' in sec
    assert 'data-open-sources' in html and 'param-sources' in _read('assets/js/footer.js')


def test_home_page_describes_what_the_code_does():
    """Age and metallicity are typed, not fitted; the map is heliocentric; excess noise is no quality cut of the membership step."""
    from starnest import gmm, kinematics
    html = _read('index.html')
    home = html[html.index('id="page-home"'):html.index('id="page-membership"')]
    assert 'fitting for age and metallicity' not in home and 'you type' in home
    assert 'Galactocentric' not in home and kinematics.KIN3D_FRAME == 'galactic'
    assert 'excess noise' not in home and 'epsi' not in gmm.REQUIRED_COLUMNS
    assert 'maximum likelihood' in home
