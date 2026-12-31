# StarNest

[![CI](https://github.com/NIKHILKAUSHIK9/StarNest/actions/workflows/ci.yml/badge.svg)](https://github.com/NIKHILKAUSHIK9/StarNest/actions/workflows/ci.yml)

**Photometry and kinematics of open star clusters with Gaia DR3 and DR4** (DR4 support is experimental: see section 12). StarNest goes from a Gaia table of one sky field to cluster members, extinction, an isochrone fit, motions, the mass function, the total mass and the dynamical state. Use it as a web app, as single Python files in your terminal, or as a batch program for many clusters.

| | |
|---|---|
| Live app | <https://starnest.streamlit.app/> |
| Example cluster | UPK 545 (Gaia DR3 cone search, 36 432 sources) |
| Language / stack | Python 3.10+ (NumPy, pandas, SciPy, scikit-learn, Matplotlib, Astropy/astroquery, FastAPI) + HTML/JS front end (Plotly) |
| Version | 2.2.0 (see `CHANGELOG.md`) |
| Licence | MIT (see `LICENSE`) |
| Security | Report privately: see `SECURITY.md` |

---

## Contents

1. [What StarNest does](#1-what-starnest-does)
2. [Quick start: three ways to use it](#2-quick-start-three-ways-to-use-it)
3. [Install and run the app on your computer](#3-install-and-run-the-app-on-your-computer)
4. [The app, tab by tab](#4-the-app-tab-by-tab)
5. [Single codes in your terminal](#5-single-codes-in-your-terminal)
6. [Figures for MNRAS and ApJ](#6-figures-for-mnras-and-apj)
7. [Batch runs and the local PARSEC grid](#7-batch-runs-and-the-local-parsec-grid)
8. [Using the package from Python](#8-using-the-package-from-python)
9. [Input data and workflow](#9-input-data-and-workflow)
10. [Parameters by stage](#10-parameters-by-stage)
11. [External websites and services](#11-external-websites-and-services)
12. [Limitations and validation](#12-limitations-and-validation)
13. [Repository layout](#13-repository-layout)
14. [Tests and style](#14-tests-and-style)
15. [Team](#15-team)
16. [How to cite](#16-how-to-cite)
17. [References](#17-references)

---

## 1. What StarNest does

| Step | Question answered | Tab of the app | Single file | Module |
|---|---|---|---|---|
| Read the Gaia file | DR3 or DR4? Is the download complete? | Membership | `gaia_file.py` | `gaia_release.py` |
| Membership | Which stars belong to the cluster? | Membership | `membership.py` | `gmm.py` |
| Extinction | How much dust lies in front of it? | Isochrone | `extinction.py` | `extinction_isochrone.py`, `ext_law.py` |
| Isochrone | Which age fits the colour-magnitude diagram (CMD)? Which mass has every star? | Isochrone | `isochrone_cmd.py`, `isochrone_fit.py` | `extinction_isochrone.py`, `stars.py` |
| Mass function | Does the mass distribution follow Salpeter, Kroupa or Chabrier? | IMF | `mass_function.py` | `imf.py` |
| Binaries and total mass | How heavy is the cluster, unseen stars included? | Kinematics | `binaries_total_mass.py` | `binaries.py` |
| Kinematics | What is its 3-D shape? Does it expand or rotate? | Kinematics | `kinematics.py` | `kinematics.py` |
| Dynamics | Are heavy stars concentrated? Is it relaxed? What is its orbit? | Kinematics | `dynamics.py` | `dynamics.py` |
| Figures | Plots ready for a paper | every plot | `journal_figure.py` | `paper_figures.py` |

All three ways of use run the same formulas and give the same numbers (tested, see section 14). Every module has a **GLOBAL CONFIGURATION** block at the top, so thresholds and defaults are changed in one place.

## 2. Quick start: three ways to use it

**A. The web app on your computer** (details: section 3)

```bash
git clone https://github.com/NIKHILKAUSHIK9/StarNest.git && cd StarNest
python3 -m venv .venv && source .venv/bin/activate        # Windows: py -m venv .venv ; .venv\Scripts\Activate.ps1
pip install -e ".[api]"
uvicorn starnest.api:app --port 8000                       # then open http://localhost:8000
```

**B. One code, without the rest** (details: section 5). Copy one file from `standalone/`, install the packages named at its top, run it:

```bash
pip install numpy pandas scipy scikit-learn matplotlib
python membership.py UPK_185_DR4_raw.csv --distance 546
```

The results are printed in the terminal and saved as CSV files and figures in `starnest_output/`.

**C. Many clusters at once** (details: section 7)

```bash
python -m starnest run config.yaml
```

---

## 3. Install and run the app on your computer

The app runs **on your own computer**. An internet connection is needed for the display libraries of the page (Tailwind, Plotly, GSAP, fonts) and for two steps: dust values from IRSA and isochrones from CMD. Membership, kinematics and the mass function are calculated entirely on your machine.

### 3.1 Requirements

| Item | Needed |
|---|---|
| Python | 3.10 or newer (CI runs 3.10 and 3.12; developed with 3.13) |
| Packages | declared in `pyproject.toml`; installed by `pip install -e ".[api]"` |
| Browser | Any current Chrome, Edge, Firefox or Safari |
| Data | your Gaia CSV (section 9.1) |

### 3.2 Install (once)

**Linux / macOS**

```bash
git clone https://github.com/NIKHILKAUSHIK9/StarNest.git
cd StarNest
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[api]"
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/NIKHILKAUSHIK9/StarNest.git
cd StarNest
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[api]"
```

No git? Download the repository as a ZIP from GitHub, extract it, and open a terminal in the extracted folder.

`galpy` (orbit of the cluster) and `dustmaps` (Bayestar19 dust) are optional: `pip install -e ".[api,orbit,dust]"`.

### 3.3 Start the app

```bash
uvicorn starnest.api:app --port 8000
```

Then open **http://localhost:8000** in your browser. The badge at the bottom of the page must read **"Engine: Python backend (PARSEC + IRSA)"**. Stop the app with `Ctrl + C`.

### 3.4 Other ways to start

| Goal | Command | Notes |
|---|---|---|
| Different port | `uvicorn starnest.api:app --port 8010` | open `http://localhost:8010` |
| Auto-reload while editing code | `uvicorn starnest.api:app --reload` | development only |
| Streamlit front end on your machine | `pip install -r streamlit_app/requirements.txt` then `streamlit run streamlit_app/streamlit_app.py` | same page, backend runs inside Streamlit |
| Page only, no server | open `index.html` in the browser | GMM, kinematics and IMF run in the browser; IRSA and PARSEC are unavailable (badge: "Engine: in-browser") |
| Use the back end with a page opened from a file | start `uvicorn starnest.api:app --port 8000`, then open `index.html` | the page finds `http://localhost:8000/api` by itself |

### 3.5 Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError` | Packages not installed or the virtual environment is not active | activate `.venv`, run `pip install -e ".[api]"` |
| `Address already in use` | Port 8000 is taken | use `--port 8010` |
| Badge says "in-browser" | Back end not reachable | check the terminal for errors; open `http://localhost:8000/api/health` (should return JSON) |
| Page looks unstyled or plots are missing | No internet for the CDN libraries | connect to the internet and reload |
| IRSA or PARSEC step red, "connect timeout" | Network, proxy or IPv6 problem | set an environment variable before starting: `STARNEST_NO_PROXY=1` (ignore the system proxy), `STARNEST_PROXY=http://host:port` (force a proxy) or `STARNEST_IPV4_ONLY=1`; on Windows PowerShell use `$env:STARNEST_NO_PROXY="1"` |
| PARSEC error "did not return an output file" | CMD server busy or rejected the parameters | read the message in the tracker; check `logAge` (6.6 to 10.13) and `[M/H]`; retry after a minute |
| "Missing required columns" | The CSV lacks columns from section 9.1 | export all of them from VizieR |
| Upload refused | File larger than 50 MB | raise `MAX_UPLOAD_MB` in `starnest/api.py` |

---

## 4. The app, tab by tab

Work from left to right: every tab uses the result of the tab before it. A `?` next to a setting explains it. The badge at the lower left says which engine calculates (Python, or the smaller one in the browser when no server answers).

### 4.1 Membership

1. Drop the Gaia CSV (up to 50 MB). The release (DR3 or DR4) is recognised from the columns; you can force it. A warning appears when the download was cut.
2. Type the distance of the cluster (`Dist Lit`). Leave `Half Width` empty: it is calculated from the file (section 10.1).
3. Press **Run GMM Analysis**.

| Feature | What it does |
|---|---|
| Quality cuts | limits on RUWE, gofAL, proper-motion errors, parallax S/N and visibility periods; the preset follows the release |
| GMM components, optimizer, cutoff, parallax zero-point | control of the mixture fit; `Auto` chooses the number of Gaussians with the BIC |
| Window line under the button | the window used, where its half width comes from, and a warning when it cuts part of the cluster |
| Plots | sky (RA, Dec), proper motions, parallax histogram, CMD of members and non-members |
| Membership reliability | members when all values are moved within their errors, and a second method (HDBSCAN) |
| Cluster-component rule | tightest group (default) or the group nearest to a literature motion; prefill from Hunt & Reffert (2023) |
| **Download Filtered Members CSV** | the member table with `PMemb` |
| **Start over** | clears file, settings and results |

### 4.2 Isochrone

1. Choose the source of E(B-V), type `log(Age/yr)` and `[M/H]`.
2. Press **Apply Extinction & Fetch PARSEC**. The tracker shows every network step in green or red.
3. Change E(B-V) with the box or the slider until the curve fits, or press **Fit** in the likelihood panel.

| Feature | What it does |
|---|---|
| Data source | members of the first tab, or your own CSV of members |
| E(B-V) source | IRSA for every star (average used), IRSA at the centre, IRSA per sky cell, or a typed value; optional scaling to the cluster distance |
| Extinction in the fit | dust on the isochrone (default) or removed from the stars; never both |
| Isochrone passbands | Gaia EDR3 = DR3 or Gaia DR4, automatic from the file |
| Show stars | switch star types on and off: main sequence, pre-main sequence, white dwarfs, giants, colours out of range |
| Likelihood fit | A_V, distance modulus, share of binaries and outliers with errors; **Draw the curve with this E(B-V)** copies the result |
| Downloads | original PARSEC file, members with IRSA values, extinction table, isochrone table |

### 4.3 Kinematics

| Feature | What it does |
|---|---|
| **Compute Kinematics** | 3-D map (stars with good parallaxes, shrunk parallaxes or all stars; Galactic or equatorial axes) and arrows of the motion relative to the cluster. The arrows show the direction only, they all have the same length |
| Text under the 3-D map | tells whether the length along the line of sight is real or only parallax error |
| Velocities | v_out (expansion), v_az (rotation), dispersion sigma_1D with errors, virial dispersion |
| Binaries & total mass | mass of the primary and the companion of every star, total mass with the unseen stars; full table as CSV |
| Dynamics | mass segregation Lambda_MSR, tidal radius, relaxation time, orbit (needs galpy and radial velocities) |

### 4.4 IMF

| Feature | What it does |
|---|---|
| Completeness limit | measured from the file; the slider sets your own value |
| Bins, mass range, companions | number of bins (automatic or typed), lowest and highest mass, companion masses of the binaries step |
| Mass function | points with Poisson errors, fitted slope Gamma, curves of Salpeter, Kroupa and Chabrier with their reduced chi^2 |
| Completeness plot | share of stars kept by the quality cuts against G |
| Downloads | table of bins, table of the model comparison |

### 4.5 Everywhere

- **Download icon in the toolbar of every plot**: figures for MNRAS or ApJ (section 6), or the picture as it is on the screen.
- Zoom, pan and hidden legend entries are kept in the downloaded figure.
- A browser refresh keeps the typed values, the open tab and the results, as long as the server still holds the session (6 hours).
- The page works on a phone; the footer holds the citations as BibTeX.

---

## 5. Single codes in your terminal

The folder `standalone/` holds every processing step as **one file that needs nothing else of StarNest**. Copy the file you want, run it, read the results in the terminal. No web page, no server, no installation of this project.

| File | Input | Prints and saves |
|---|---|---|
| `literature_lookup.py` | name of a cluster | distance, parallax, proper motion from Hunt & Reffert (2023); needs internet and `astroquery` |
| `gaia_file.py` | raw Gaia CSV | release, parallax correction, completeness of the field, table with uniform column names |
| `membership.py` | raw Gaia CSV, `--distance` | members, non-members, completeness curve, four figures; `--check` adds the reliability test |
| `extinction.py` | members | E(B-V), A_V, A_G, A_BP, A_RP, distance modulus, dust-free magnitudes and colours |
| `isochrone_cmd.py` | members, `--age` | extinction, PARSEC isochrone (downloaded or from a file), star types, masses, CMD figure |
| `isochrone_fit.py` | stars | best A_V and distance modulus with errors; `--ages 8.0 8.9 0.05` compares ages |
| `mass_function.py` | stars, or any list of masses | slope Gamma with error, comparison with Salpeter, Kroupa, Chabrier, figure |
| `binaries_total_mass.py` | stars | primary and companion masses, total mass |
| `kinematics.py` | members or stars | expansion, rotation, velocity dispersion, 3-D positions, two figures |
| `dynamics.py` | stars | mass segregation, tidal radius, relaxation time, orbit |
| `journal_figure.py` | any CSV | two columns as a figure for MNRAS or ApJ |

### 5.1 How to run one file

```bash
pip install numpy pandas scipy scikit-learn matplotlib      # the exact list stands at the top of each file
python mass_function.py my_masses.csv --min-mass 0.5         # any CSV with a column MC_Mass, Mass or mass
python mass_function.py --help                               # all options
```

There are two ways to give your values: options in the terminal, or the block **RUN SETTINGS** at the top of the file (file name, distance, age, ...); then `python membership.py` alone is enough. The thresholds of the method are in the block **METHOD SETTINGS** right below.

### 5.2 A whole cluster, file by file

Each step finds the files of the steps before it when they lie in the same folder, so distance modulus, A_V, isochrone and completeness limit are not typed again.

```bash
python membership.py UPK_185_DR4_raw.csv --distance 546 --half-width 70
python isochrone_cmd.py starnest_output/UPK_185_members.csv --age 8.45 --mh 0.01 --ebv 0.14
python isochrone_fit.py starnest_output/UPK_185_stars.csv
python mass_function.py starnest_output/UPK_185_stars.csv
python binaries_total_mass.py starnest_output/UPK_185_stars.csv
python kinematics.py starnest_output/UPK_185_stars.csv
python dynamics.py starnest_output/UPK_185_stars.csv
```

What `mass_function.py` prints for this cluster:

```
Mass function: UPK_185
----------------------
  masses                  144           0 evolved stars and 0 rough masses left out
  completeness limit   0.3452 Msun      measured: G_lim = 19.5
  log M limit          -0.462
  stars in the fit        139
  Gamma                 -1.24           +- 0.151 (mle); Salpeter = -1.35
  Gamma_err             0.151
  Gamma from the bins  -1.335           +- 0.203
  bins                      9
  Salpeter chi2_nu      1.021           Cash, 7 degrees of freedom
  Kroupa chi2_nu        1.075           Cash, 7 degrees of freedom
  Chabrier chi2_nu      1.457           Cash, 7 degrees of freedom
```

| Situation | What to do |
|---|---|
| No internet | `--ebv 0.14` (typed) and `--isochrone file.dat` (a table downloaded before from https://stev.oapd.inaf.it/cgi-bin/cmd with A_V = 0 in the photometric system of your file) |
| Only one step, own data | give the values as options, for example `binaries_total_mass.py stars.csv --isochrone iso.dat --dm 8.70 --av 0.38 --min-mass 0.35` |
| Other figures | `--journal apj --fig-width double --formats pdf eps`; `--formats none` makes no figures |
| Other folder or name | `--out results --name UPK_185` |

### 5.3 In a notebook or in your own script

```python
from membership import run                     # membership.py lies next to the notebook
r = run("UPK_185_DR4_raw.csv", distance=546)
members = r["members"]                         # pandas DataFrame
print(len(members), r["distance_pc"], r["half_width_pc"])
```

Every file has a `run(...)` function that returns the results and writes nothing.

### 5.4 Where these files come from

They are generated from the package by `python tools/build_standalone.py`: the functions a step needs are copied into one file. Change the method in `starnest/`, run the tool, and web app and single files stay equal; a test fails when they do not. With the whole project installed, the same steps run as `python -m starnest.steps.membership ...`.

---

## 6. Figures for MNRAS and ApJ

Click the download icon in the toolbar of a plot, choose the journal, the width and the format.

| Setting | MNRAS | ApJ, AJ (AAS journals) |
|---|---|---|
| One column | 84 mm | 85 mm |
| Page width | 178 mm | 180 mm |
| Vector files (recommended) | EPS, PDF | EPS, PDF |
| Pixel files | TIFF, 800 dpi | TIFF 800 dpi, PNG 600 dpi |

What the figures follow, from the author instructions of [MNRAS](https://academic.oup.com/mnras/pages/general_instructions) and the [AAS graphics guide](https://journals.aas.org/graphics-guide), read on 31 December 2026:

| Rule | Asked for | StarNest |
|---|---|---|
| Letters at the printed size | about 8 pt (MNRAS), at least 6 pt (AAS), Times or similar | 8 pt axes, 7 pt legend, STIX (Times-like), fonts embedded |
| Lines | at least 0.3 pt (MNRAS), 0.5 pt (AAS) | 0.6 pt axes, 0.6 pt or more for data |
| Axes | border and tick marks on all sides, units like km s^-1 | yes |
| Colour | readable for colour-blind readers and in grey, no red with green | colour-blind-safe colours, and every group has its own symbol or line style |
| Title | belongs in the caption | none in the figure |
| One figure per file, no transparency | yes | yes |

Include the file **without** a width option, because it already has the printed size:

```latex
\begin{figure}
  \centering
  \includegraphics{UPK_185_CMD_isochrone_fit_mnras_1col.pdf}
  \caption{Colour-magnitude diagram of UPK 185 with the PARSEC isochrone of log(age/yr) = 8.45.
  Alt text: ...}
\end{figure}
```

MNRAS also asks for an alt text under every caption. The widths come from the classes `mnras.cls` and `aastex631.cls`; for another journal add a line to `JOURNALS` in `starnest/paper_figures.py`.

The same figures come from the single files (`--journal`, `--fig-width`, `--formats`) and from batch runs (`paper_figures:` in the config, section 7.1). The menu also offers the plot as it is on the screen: PNG on white, PNG on dark, SVG. When the page runs without the Python engine, only these are available.

---

## 7. Batch runs and the local PARSEC grid

### 7.1 Batch runs

```
pip install -e ".[api]"
python -m starnest run config.yaml [--out DIR] [--only NAME ...]
```

`config.yaml` has `output_dir`, `steps`, `defaults` (one dict per step: gmm, cmd, imf, binaries, velocities, dynamics, isofit) and `clusters` (name, csv, optional per-step overrides). See `examples/config.example.yaml`. Per cluster it writes the member / extinction / isochrone / IMF / binary CSVs (`index=False`), PDF + PNG figures and `<name>_report.pdf` (one A4 page, warnings included). Per run it writes `summary.csv` (N, d, E(B-V), logAge, Gamma, sigma_Gamma, MSR, v_out, sigma_1D plus status, isochrone source, isochrone passbands (`photsys`), warnings) and `run_manifest.json` (parameters, package versions, SHA-256 of every input and of the grid). The CLI calls the same FastAPI app in-process, so its numbers are the web page's numbers. Exit code 0 = all ok, 1 = a cluster or step failed (others still written), 2 = config error.

Figures for a journal: add `paper_figures: {journal: mnras, width: single, formats: [pdf, eps]}` to the config (top level).

### 7.2 Local PARSEC grid (no CMD request at run time)

```
python -m starnest.build_grid   # once, needs internet: 11 CMD requests (+3 checks), resumable with --resume
```

Writes `data/parsec_grid.parquet`: logAge 6.6-10.1 (step 0.05) x [M/H] -0.5..+0.5 (step 0.1), A_V = 0, Gaia EDR3 (= DR3) Vega system. For DR4 files build a second grid with `python -m starnest.build_grid --photsys gaiaDR4` (`data/parsec_grid_gaiaDR4.parquet`); a grid of one system never serves the other, and without a matching grid CMD is asked. `get_parsec()` then blends the 4 surrounding isochrones bilinearly (per evolutionary phase, equal normalised arc length in the HR diagram) and applies A_V analytically with the A_band/A_V coefficients **measured from CMD at build time** (stored in the file). These are one value per band, taken from the hot main sequence at logAge 8, whereas CMD varies them with temperature, so a reddened grid isochrone is too faint at the cool end (by up to about 0.4 mag in G per magnitude of A_V for M dwarfs): use `STARNEST_PARSEC_SOURCE=cmd` unless A_V is small. The reddening self-check is kept, but for a grid isochrone it only tests that the shift lands in the expected range: it is not independent. The build also compares the interpolation with three off-grid CMD isochrones and stores the errors in the file (`interp_check`).

| Setting | Values | Effect |
|---|---|---|
| `STARNEST_PARSEC_SOURCE` | `auto` (default), `grid`, `cmd` | `auto`: grid if it covers (logAge, [M/H]), else CMD; `grid`: never contact CMD; `cmd`: ignore the grid |
| `STARNEST_PARSEC_GRID` | path | `gaiaEDR3` grid file (default `data/parsec_grid.parquet`); the DR4 grid is looked for next to it with the suffix `_gaiaDR4` |
| `STARNEST_ALLOW_MOCK_GRID` | `1` | tests only: a grid whose metadata says `source: MOCK` is refused otherwise |

`.gitignore` keeps `data/` out of the repository except the two grid files, so you can commit the finished grid (needed if the Streamlit app should not call CMD).

### 7.3 Examples and cross-verification against the literature

`examples/` holds the batch config template, a literature-table template and `verify.py`. No expected outputs are committed: age, E(B-V), masses and the mass-function slope depend on the isochrone, so they are only meaningful when produced with the real PARSEC grid (section 7.2) on your machine. See `examples/README.md` for the run order.

```
python -m starnest run my_config.yaml --out starnest_output
python examples/verify.py starnest_output/summary.csv my_literature_table.csv
```

`verify.py` compares your run with a literature table **you** supply (it never uses StarNest's own earlier output as the reference), using tolerances fixed in the `GLOBAL CONFIGURATION` block at the top of the script; it exits 1 if any checked value is outside its tolerance or missing.

---

## 8. Using the package from Python

```python
from starnest import gmm as GMM, kinematics as KIN, imf as IMF

raw   = GMM.load_raw("UPK545.csv")
clean = GMM.apply_quality_cuts(raw)                                   # section 10.1 cuts
hw    = GMM.auto_half_width(clean, 341.0)["half_width"]                # or type your own half width in pc
res   = GMM.run_gmm(clean, distance_lit_pc=341.0, half_width_pc=hw, optimizer="converged")
print(res.k, res.summary["n_members"])                                # chosen K, members

kin = KIN.compute_kinematics(res.members, mode="precision", max_frac=0.05)
KIN.save_kinematics(kin, "UPK545", out_dir="starnest_output")           # CSV files (index=False)

imf = IMF.compute_imf(masses)                                         # masses: array in Msun
print(imf.chi2)                                                       # reduced chi^2 per model
```

Stage 2-3 functions (`apply_extinction`, `get_parsec`, `fit_quality`) are in `starnest.extinction_isochrone`; without the local grid they need internet access. Install from a clone with `pip install -e ".[api]"`: the web page and its assets are read from the repository folder (set `STARNEST_ROOT` to use another folder).

---

## 9. Input data and workflow

### 9.1 Input data

The input is a Gaia DR3 CSV exported from VizieR (catalogue `I/355/gaiadr3`) with these columns (names as VizieR writes them):

| Column | Meaning | Unit | Used in |
|---|---|---|---|
| `RA_ICRS`, `DE_ICRS` | Sky position (ICRS) | deg | extinction, kinematics, sky plots |
| `Plx`, `e_Plx` | Parallax and its error | mas | distance, quality cut, GMM, kinematics |
| `pmRA`, `pmDE`, `e_pmRA`, `e_pmDE` | Proper motion (RA includes cos Dec) and errors | mas/yr | quality cut, GMM, kinematics |
| `Gmag`, `BPmag`, `RPmag`, `BP-RP` | Gaia magnitudes and colour (Vega) | mag | CMD, extinction |
| `RUWE`, `gofAL`, `Nper` | Astrometric quality flags | - | quality cut |

**Gaia DR4 files (Gaia Archive export) - preview.** An archive CSV is read as well. The release is detected from the column names (a file with
`tentative_parallax_bias`, `unreliable_astrometry` or `unreliable_g_photometry` is DR4) and the columns are mapped to the names in the table above
(`parallax` to `Plx`, `visibility_periods_used` to `Nper`, `astrometric_gof_al` to `gofAL`, `phot_g_mean_mag` to `Gmag`, and so on). `true`/`false`
flags become 1/0, the `target_*` columns and the archive's `epoch` column (the target's epoch, not the data epoch) are dropped, and
`/api/upload-raw` answers with `release`, `epoch` and `missing_columns`. An optional `release` form field (`auto`, `DR3`, `DR4`) or a per-cluster
`release:` key in the batch config forces the release; a value that contradicts the columns is refused with HTTP 400.

The per-star parallax bias and the DR4 quality cuts are described below; the isochrone is requested in the DR4 passbands (section 10.3). DR4 results are
still experimental: the DR3-against-DR4 validation gate did not pass (section 12).

A VizieR export that holds a second table (a `#Table` block after the first) is read up to that block only.

**Gaia DR4 quality rules (Phase 2).** DR3 files run exactly as before (quality preset `DR3` = the original cuts, no parallax correction). A DR4 file gets
preset `DR4`: RUWE < 1.4, Nper > 19 (DR3's 10 scaled by the 66/34-month baseline), `E_PM_MAX` unchanged, stars flagged `unreliable_astrometry` dropped, and stars
Gaia gave no quality solution (RUWE missing or Nper = 0) kept but marked `Quality_flag = 'unvetted'` (they count for membership, IMF and mass segregation; the
velocity fits leave them out). Parallax: if the file has `tentative_parallax_bias`, `Plx = parallax - bias` per star (`Plx_raw` keeps the archive value); without
that column nothing is applied and a warning is recorded. Config keys per cluster: `plx_correction: auto|bias_column|none`, and `gmm: {quality_preset: dr3}` to run a
DR4 file with the DR3-equivalent cuts (sensitivity run). Every file is checked for truncation (row count equal to a query limit, or uneven azimuthal density):
a truncated cone is an arbitrary subset of the sky, so re-export without a row limit. The photometric shift between the releases (`phot_offset: dr3_equivalent`) is off by default; when it is switched on the isochrone goes back to the EDR3 passbands.

### 9.2 Workflow

```
Gaia DR3 CSV (VizieR) or DR4 CSV (Gaia Archive)
   |
   v
[1] Quality cuts -> distance window -> standardise (pmRA, pmDE, Plx) -> Gaussian Mixture Model
   |                                                                  (K by BIC, tightest component = cluster)
   v  members (PMemb >= cutoff)
[2] member table -> IRSA Dust: one E(B-V) per star -> average (you can change it) -> A_V -> A_G, A_BP, A_RP of each star (colour-dependent) -> de-reddened M_G, (BP-RP)_0
   |
   v
[3] CMD 3.9 (PARSEC) isochrone at logAge, [M/H], A_V, in the passbands of the file (DR3: Gaia EDR3, DR4: Gaia DR4) -> overlay + fit quality
   |        -> star types and masses (isochrone interpolation)
   v
[4] Kinematics: 3-D map (distance filter / shrinkage) + residual proper-motion vectors
   |
   v
[5] Mass function: log-mass bins -> Poisson errors -> Salpeter / Kroupa / Chabrier -> reduced chi^2
```

Extinction is applied **once**: either to the isochrone (`reddened`, stars plotted as observed) or to the stars (`intrinsic`, isochrone at A_V = 0). The two are never mixed.

Typical use in the web app: upload the CSV on the **GMM** tab, run the analysis, then open **Isochrone**, **Kinematics** and **IMF**; every tab reads the member table of the previous step, and each stage offers CSV downloads.

---

## 10. Parameters by stage

### 10.1 Stage 1: quality cuts and GMM membership (`gmm.py`)

**Quality cuts** keep stars with a well-behaved astrometric solution. A star must pass all of them.

| Parameter | Default | What it is | How it is used |
|---|---|---|---|
| `RUWE_MAX` | 1.6 | Renormalised unit weight error; about 1 for a good single-star fit [3] | keep `RUWE < 1.6` |
| `E_PMRA_MAX`, `E_PMDE_MAX` | 0.1 mas/yr | Proper-motion uncertainty | keep `e_pmRA < 0.1` and `e_pmDE < 0.1` |
| `PLX_SNR_MIN` | 5 | Parallax signal-to-noise | keep `Plx / e_Plx > 5` |
| `GOFAL_MAX` | 3 | Goodness of fit of the along-scan astrometry | keep `gofAL < 3` |
| `NPER_MIN` | 10 | Number of visibility periods used | keep `Nper > 10` |

**Distance window and GMM.** A Gaussian Mixture Model [14] is fitted in the standardised space (pmRA, pmDE, Plx). The component with the smallest covariance determinant (the tightest blob in proper motion and parallax) is the cluster; every star gets `PMemb`, the posterior probability of belonging to it.

| Parameter | Default | What it is | How it is used |
|---|---|---|---|
| `DIST_LIT_PC` (`Dist_Lit`) | 341 pc | Literature distance of the cluster (UPK 545 in the example; **set your own**). The web page starts empty and does not run without it; the Python function, the command line and the API keep 341 | centre of the distance window |
| `HALF_WIDTH_PC` (`Half_Width`) | web page: empty = calculated; Python, command line, API: 195.5 pc | Half-width of the window | keep `abs(1000/(Plx - zp) - Dist_Lit) < Half_Width` |
| `HALF_WIDTH_NSIG` | 5 | Calculated half width: how many sigma of the member parallaxes the window reaches (sigma = larger of their robust scatter and their median error) | see "How the half width is calculated" below |
| `WINDOW_LOSS_WARN` | 0.10 | Window check: of the quality-cut stars that agree with the members in proper motion and parallax (at any distance), the share outside the window, chance matches of field stars subtracted | from 10 % on the page warns and suggests a window that holds them |
| `PLX_ZP` (`Plx ZP`) | 0.0 mas | Parallax zero-point offset; the Gaia DR3 global value is about -0.017 mas [4] | distance = `1000 / (Plx - zp)` |
| `CUTOFF` (`PMemb Cutoff`) | 0.5 | Membership probability limit | member: `PMemb >= cutoff`; non-member: `PMemb <= 1 - cutoff` |
| `FEATURES` | pmRA, pmDE, Plx | Dimensions of the mixture | standardised as `(x - median) / std` |
| `K_DEFAULT` (`GMM Components K`) | `None` = auto | Number of Gaussians | auto: fit K = 2 to 6 and keep the lowest BIC; or force one value |
| `K_RANGE` | (2, 6) | Range searched in auto mode | - |
| BIC | formula | Bayesian Information Criterion [14]: `-2 ln L + p ln N`, with `p = 10K - 1` free parameters for full covariances in 3-D | lower is better; penalises extra components |
| `OPTIMIZER` (`EM optimizer`) | `converged` | EM stopping rule. `colab`: scikit-learn defaults (tol 1e-3, 100 iterations), reproduces the original Colab script. `converged`: `GMM_TOL` 1e-6, `GMM_MAX_ITER` 1000 | `converged` is recommended for papers |
| `N_INIT`, `RANDOM_STATE` | 5, 42 | Random restarts and seed | reproducible fit; the stars are sorted first, so the row order of the file does not matter |
| `N_DENSE_STARTS` | 3 | Extra starts placed on the densest clumps of the window (`DENSE_NEIGHBOURS` = 15 stars, `DENSE_SEPARATION` = 4), `converged` mode only. Random starts often miss a tight cluster in a rich field: UPK 66 gave 69 or 481 members for the same stars | only starting points; the likelihood still chooses. `stats.k_table` lists `n_starts` and `n_valid` for each K |
| `MIN_COMPONENT_STARS` | 5 | A fitted component with fewer stars is a collapsed (singular) solution | that start is dropped; K is excluded only when all its starts collapse |
| `MIN_STARS_PER_COMPONENT` | 10 | Minimum window stars per component | error if `N < 10 x K_max` |
| MSS | output | Mean Separation Score: mean over features of `(std_nonmember - std_member) / max(std)` | 1 = compact members on a broad field, 0 = no separation |

**How the half width is calculated** (`gmm.auto_half_width`; web page: leave the box empty; command line and API: `half_width_mode: auto`).

1. First pass: a GMM in a wide starting window (3 median parallax errors of the 200 stars nearest to the typed distance, at least 25 % of that distance). It is used only to measure the cluster.
2. `sigma` = the larger of the robust scatter (1.4826 x MAD) and the median error of the parallaxes of those members.
3. Window edges in parallax: median parallax -+ 5 `sigma`, turned into distances with 1000 / Plx.
4. Half width = distance from the typed value to the farther edge, rounded up to 10 pc. Then the real GMM runs in that window.

Example, UPK 185 at 546 pc: `sigma` = 0.063 mas, edges 1.51 and 2.14 mas = 662 and 467 pc, farther edge 116 pc away, half width 120 pc.

Why 5 `sigma`: fake clusters with known members were put into the real DR4 fields of 25 clusters. The window loses faint stars first, because they have the largest parallax errors, so a narrow window makes the mass function too flat. Compared with 5 `sigma`, Gamma is flatter by 0.61 at 1, 0.21 at 2 and 0.05 at 3 `sigma`; between 4 and 8 `sigma` it changes by less than 0.02 and no extra field stars come in. No colour, magnitude or isochrone enters the calculation. **Do not choose the half width by which CMD or Gamma looks best**; state the rule and use it for every cluster.

Stage 1 applies **no** extinction: the member table carries only observed-plane columns (`M_G_obs`, `bp_rp_obs`) and a provisional `Star_Type` (`Star_Type_plane` = observed). `M_G_corr`, `bp_rp_corr` and `MC_Mass` appear after stage 2, together with `E_BV_used` (the E(B-V) actually applied) and `Mass_quality` (`ok` / `approx`). An explicit `ebv_ui` in the stage-1 request is still honoured and stamped in `E_BV_used`.

### 10.2 Stage 2: extinction (`extinction_isochrone.py`, `ext_law.py`)

Dust between us and the cluster dims and reddens the stars. The colour excess E(B-V) is read from the SFD dust map [7] through IRSA (see section 11).

| Parameter | Default | What it is | How it is used |
|---|---|---|---|
| `EBV_MODE` (`ebv_mode`) | `irsa_table` | `irsa_table`: the positions of the filtered members are uploaded to IRSA in one table, IRSA returns one E(B-V) per star, the **average** is used for the cluster. `center`: one IRSA query at the cluster centre. `per_star`: one query per 0.05 deg sky cell, every star keeps its own value. `fixed`: your own number | source of E(B-V) |
| `ebv_override` | none | The number you put in the "E(B-V) used" box (or slider) to fit the curve | replaces the average; the IRSA values stay in the CSV |
| `IRSA_TABLE_KEYS` | 6 columns | `E_B_V_SFD` (map value at the star), `mean_E_B_V_SFD` (mean within 5 arcmin, the one that is averaged), `stdev_E_B_V_SFD`, and the same three for `SandF` | added to the member CSV |
| `EBV_FIXED` | none | E(B-V) you supply (mag) | used when mode is `fixed` |
| `EBV_KEY` | `ext SFD mean` | IRSA column: the SFD value averaged within a 5-arcmin radius of the position (the total dust along the line of sight, an **upper limit** for a nearby cluster) | source of E(B-V) |
| `AV_PER_EBV` | 2.742 | `A_V / E(B-V)` for SFD maps [8] (3.1 would over-correct SFD by about 13 %) | `A_V = 2.742 x E(B-V)` |
| `DUST_DISTANCE_CORR` (`dust_distance_corr`) | False | Optional: scale the map value to the dust in front of the cluster | `E(B-V) = E(B-V)_map x [1 - exp(-d abs(sin b) / h)]`; never applied to a typed or edited value |
| `DUST_SCALE_HEIGHT_PC` | 125 pc | Scale height `h` of the dust layer [22] | see above |
| `EXT_LAW` (`ext_law`) | `cmd` | `cmd`: extinction ratios `k = A_band / A_V` that depend on the intrinsic colour and on A_V, fitted to CMD 3.9 (`starnest/ext_law.py`). `fixed`: the constants 0.789, 1.002, 0.589 of the original analysis script | `A_G = k_G A_V`, `A_BP = k_BP A_V`, `A_RP = k_RP A_V`, star by star |
| `USE_CLUSTER_DM` | True | One distance modulus from the median member parallax | `DM = 5 log10(d_pc) - 5` |
| `IRSA_ROUND_DEG`, `IRSA_MAX_QUERIES` | 0.05 deg, 150 | Sky-cell size and query budget for `per_star` | stars in one cell share one IRSA call |
| `BPRP0_RANGE` | (-0.8, 5.0) | Plausible intrinsic BP-RP | outside it the star is flagged `bprp_corr_ok = False` (over-correction) |

Derived columns:

| Column | Definition |
|---|---|
| `M_G_corr` | `G - DM - A_G` (absolute, de-reddened G) |
| `bp_rp_corr` | `(BP - A_BP) - (RP - A_RP)` (intrinsic colour) |
| `M_G_obs`, `bp_rp_obs` | `G - DM` and observed `BP - RP` (not de-reddened) |

**Why the extinction ratios depend on colour.** The Gaia bands are very wide, so dust takes more light from a blue star than from a red one. CMD reddens its isochrones star by star; the constants used before are right only near `(BP-RP)_0` = 1.4. At A_V = 1:

| `(BP-RP)_0` | A_G (CMD) | A_G (`cmd` law) | A_G (constant) |
|---|---|---|---|
| -0.21 (B star) | 0.993 | 0.992 | 0.789 |
| 0.40 (F star) | 0.906 | 0.906 | 0.789 |
| 1.31 (K dwarf) | 0.788 | 0.792 | 0.789 |
| 2.24 (M dwarf) | 0.699 | 0.701 | 0.789 |
| 3.85 (late M dwarf) | 0.612 | 0.602 | 0.789 |

With constants, stars and isochrone sat on different scales in the `intrinsic` view, in the masses, in the likelihood fit and in the completeness mass. Against a whole CMD table at A_V = 1 the law is good to 0.003 mag (rms) in G and 0.009 in BP-RP; the constants gave 0.130 and 0.049.

**From the member file to E(B-V).** (1) The GMM writes the filtered member file. (2) "Apply" sends the sky positions of those stars, and nothing else, to the "Upload Table" form of the IRSA dust service (about 0.2 s per star, at most 20 000 stars). (3) The columns IRSA returns are added to the member table: button "Members + IRSA E(B-V) (.csv)". (4) Their average fills the "E(B-V) used" box. (5) Change the box or the slider until the curve fits: the isochrone is reddened again at once, without a new request (within 0.01 mag of CMD at A_V = 1; "Apply" then fetches the CMD version). "Use IRSA average" goes back. A CSV that already has the columns is used without asking IRSA. Table upload is a web form, not part of IRSA's documented program interface: if it fails, the app uses the documented single query at the cluster centre and says so.

**Gaia DR4.** The dust map needs only a position, so it works for DR3 and DR4 files alike. DR3 (epoch 2016.0) and DR4 (2017.5) positions of the same star differ by far less than one map pixel (2.4 arcmin): 13 Ruprecht 147 stars gave identical values for both releases on 29 December 2026.

**The IRSA average is the total dust, not the dust in front of the cluster.** SFD measures all the dust out to the edge of the Galaxy. IRSA values of 29 December 2026 at the cluster centres:

| Cluster | b (deg) | E(B-V) SFD | A_V from IRSA | A_V scaled to the distance | A_V from the CMD or the literature |
|---|---|---|---|---|---|
| Ruprecht 147 | -12.8 | 0.129 | 0.35 | 0.15 | 0.34 (fit) |
| UPK 545 | -10.0 | 0.183 | 0.50 | 0.19 | near 0 (fit), see section 12 |
| NGC 2910 | -1.2 | 1.805 | 4.95 | 0.90 | 0.75 (fit) |
| Stock 2 | -1.6 | 1.155 | 3.17 | 0.26 | 0.86 (fit), 0.84 [24] |

The average is a good start for Ruprecht 147 and several times too high close to the Galactic plane. The scaling assumes a smooth dust layer and fails for Ruprecht 147 and Stock 2, so it is off by default. In both cases the likelihood fit decides: "Draw the curve with this E(B-V)" copies its result into the box.

**Two calibrations.** IRSA lists SFD and S&F values; S&F = 0.86 x SFD. `A_V = 2.742 x SFD` and `A_V = 3.1 x S&F` agree within 3 %. The app uses the SFD column with 2.742. A literature E(B-V) is usually on the S&F (true) scale: multiply it by 1.13 before typing it.

**Unreliable colours (`phot_ok`).** Stars with BP > `BP_FAINT_LIMIT` = 20.3 (BP is biased bright there) or, in EDR3 / DR3 files that carry the BP/RP flux excess factor, with `abs(C*)` > 5 sigma [5] are flagged. They stay members and are drawn, but do not enter the fit quality or the likelihood fit.

**Low Galactic latitude warning (`dust_warning`).** The SFD value is the *total* Galactic dust column, an upper limit for a cluster inside the dust layer. At |b| < 5 deg it can exceed the cluster's own reddening several-fold: for NGC 2910 (b = -1.2 deg) SFD gives A_V = 5.0 while the CMD itself prefers about 0.75 (E(B-V) 0.27 against a literature 0.22). When E(B-V) comes from SFD and |b| < `DUST_WARN_B_DEG` (5), `/api/compute-cmd` (`meta.dust_warning`, also appended to `meta.note`) and `/api/fit-isochrone-likelihood` (`dust_warning`, only for `dust_source = sfd`) return a warning string, also when the value was scaled to the cluster distance; otherwise the field is `null`. No number changes. In that regime absolute masses, A_G and the isochrone distance are unreliable: type an E(B-V) or use `dust_source = free`, and read mass-function slopes as relative (DR3 against DR4), not absolute. Bayestar19 cannot help south of Dec about -30 deg.

**Likelihood fit: what it assumes.** The model is the reddened isochrone plus an equal-mass-binary sequence (0.75 mag brighter) plus uniform outliers.

| Prior or cut | Rule |
|---|---|
| A_V, E(B-V) typed in mode `fixed`, or Bayestar19 | Gaussian, width `AV_PRIOR_SIGMA` = 0.10 mag. Bayestar19 [23] is converted with 0.996, the factor to the SFD scale that `AV_PER_EBV` = 2.742 expects |
| A_V, SFD scaled to the distance | Gaussian, width `max(0.10, 0.5 A_V)`, and the total SFD column as a ceiling |
| A_V, SFD not scaled (default), also after you changed the value | no preferred value, only the ceiling: a value tuned by eye on the CMD is not independent evidence |
| Distance modulus | Gaussian around the parallax value; width includes a 0.01 mas parallax systematic (`DM_PRIOR_PLX_SYS_MAS`) |
| Stars left out (`n_excluded`) | `phot_ok = False`, white dwarfs, and stars with M_G > `ISO_FIT_MG_MAX` = 8 |

The last cut is there because real red dwarfs are 0.04 to 0.14 mag redder in BP-RP than PARSEC v1.2S (measured in Stock 2 and Ruprecht 147); they pulled the A_V of Stock 2 up to 1.14, against 0.86 without them and about 0.84 from spectroscopy (E(B-V) = 0.27 [24]). The button "Draw the curve with this E(B-V)" puts the result into the plot. `f_bin` counts only pairs of nearly equal mass: a simulated cluster with 50 % binaries gives about 0.18.

**Unconstrained binary fraction (`f_bin_pegged`, `fit_valid`).** `/api/fit-isochrone-likelihood` adds `f_bin_pegged` (`upper` when the fitted `f_bin` >= `F_BIN_PEG_HI` = 0.99, `lower` when <= `F_BIN_PEG_LO` = 0.01, else `null`) and `fit_valid` (`false` only for `upper`). An `f_bin` near 1 means almost every star sits on the equal-mass-binary sequence, which is unphysical: the likelihood then has no information on A_V, age or distance (Haffner 14: BIC keeps falling to the edge of the age grid with `f_bin` = 1). Treat such a fit as not constrained. The flag never alters the fit. The same response carries `av_pegged` (`lower` / `upper` / `null`): `A_V` within `AV_PEG_TOL` = 0.01 mag of its bound (`AV_BOUNDS` = 0 to 5). Then the bound or the dust-map prior, not the CMD, set `A_V` and the isochrone distance (NGC 2910: SFD prior 5.03 against an upper bound of 5.0). It also never alters the fit.

### 10.3 Stage 3: PARSEC isochrone and fit (`extinction_isochrone.py`)

The isochrone is requested from the CMD 3.9 web service (PARSEC [10], [11]) in the Vega system that matches the photometry of the uploaded file.

| File | `photsys` | CMD table | Why |
|---|---|---|---|
| Gaia DR3 | `gaiaEDR3` | `YBC_tab_mag_odfnew/tab_mag_gaiaEDR3.dat` | G, BP, RP are identical in EDR3 and DR3 [5] |
| Gaia DR4 | `gaiaDR4` | `tab_mag_odfnew/tab_mag_gaiaDR4.dat` | DR4 passbands, added to CMD 3.9 on 17 December 2026 |
| Gaia DR4 with `phot_offset: dr3_equivalent` | `gaiaEDR3` | as DR3 | those magnitudes were moved to the DR3 scale |

`photsys: auto` (default) makes this choice; "Isochrone passbands" on the Isochrone tab, `photsys` in the `/api/compute-cmd` request or `cmd: {photsys: ...}` in a batch config overrides it, and a choice that does not match the photometry adds a warning. The system name CMD writes into its file is checked, so a table in another system is refused.

**What the DR4 passbands change** (CMD 3.9 tables compared at logAge 8.0, [M/H] 0, A_V 0, on 29 December 2026): on the main sequence and in the pre-main-sequence part above 0.25 Msun, DR4 minus EDR3 is 0.000 to 0.017 mag in G, -0.006 to 0.007 in BP and -0.017 to 0.003 in RP (at most 0.007 mag in any band on the main sequence itself); differences above 0.1 mag occur only for very red TP-AGB points, which are not drawn. The shift measured between the *observed* DR4 and DR3 magnitudes of the same stars (0.018, 0.012, 0.005 mag on UPK 545) is larger than this in G and BP for most stars, so the new passbands do not remove the whole difference between the releases. The EDR3 table of CMD 3.9 is identical to that of CMD 3.8 (all 465 points), so DR3 isochrones do not change.

| Parameter | Default / range | What it is | How it is used |
|---|---|---|---|
| `logAge` | 7.5 in the app; accepted 6.6 to 10.13 | log10 of the cluster age in years | isochrone age |
| `[M/H]` | 0.0; sanity range -2.5 to 0.8 | Metallicity | isochrone composition |
| `iso_extinction` | `reddened` | `reddened`: mean A_V is sent to CMD and stars are plotted as observed. `intrinsic`: A_V = 0 is sent and the stars are de-reddened | extinction is applied once |
| `photsys` (`PHOTSYSTEMS`) | `auto` | `auto`, `gaiaEDR3` or `gaiaDR4`: photometric system, see the table above | magnitudes G, G_BP, G_RP |
| `PHOTSYS_VERSION` | `YBCnewVega` | Bolometric-correction tables (YBC [12], Vega spectrum [17]) | same for both systems |
| `CMD_VERSION`, `CMD_URL` | `3.9`, `.../cgi-bin/cmd_3.9` | The address the form at https://stev.oapd.inaf.it/cgi-bin/cmd posts to. The versioned address is used so that a later CMD release cannot change results unnoticed | request target |
| `CMD_BASE_PARAMS` | form defaults | Every field of the CMD 3.9 form is sent (PARSEC v1.2S tracks, Cardelli extinction curve [9], Kroupa initial mass function file, ...) so nothing is left to server guessing | request body |
| `ISO_MAX_LABEL` | 7 | PARSEC evolutionary labels drawn (0 pre-MS, 1 MS, 2 sub-giant, 3 RGB, 4 core-He, 5 to 7 early AGB) | polyline used for the fit; it is cut at the helium flash (`ISO_GAP_MAG`), where a star jumps from the giant-branch tip to the red clump |
| `FIT_NEAR_MAG` | 0.2 mag | A star "fits" when its distance to the isochrone polyline in the CMD plane is below this | fit-quality percentage |
| `CHECK_DG_RANGE`, `CHECK_DC_RANGE` | 0.55 to 1.10; 0.25 to 0.65 | Expected shift of the reddened isochrone per unit A_V in G and in BP-RP | self-check that the server really applied A_V |
| `CMD_TIMEOUT_S`, `ISO_RETRIES`, `ISO_WAIT_S`, `CMD_MIN_INTERVAL_S` | 180 s, 4, 5 s, 2 s | Network politeness for the shared server | retry only on connection errors |

**Star types and masses** (`classify_star`, `derive_columns` in `starnest/stars.py`): rough labels from the de-reddened CMD, used for colours and for excluding evolved stars from the mass function.

| Type | Rule (`M_G` = `M_G_corr`, `c` = `bp_rp_corr`) |
|---|---|
| White Dwarf | `M_G > 10` and `c < 0.6` |
| Red Giant / Supergiant | `M_G < 3` and `c > 0.8` |
| Pre-Main Sequence | `4 < M_G < 3c + 2` |
| Main Sequence | everything else |

Mass (`MC_Mass`): among all isochrone branches that reach the star's `M_G` (pre-main sequence, main sequence, turn-off, giants), the mass is read from the one closest in colour. White dwarfs get no isochrone mass; outside the isochrone range a piecewise mass-luminosity relation is the fallback (flagged in `MC_Mass_src`, `Mass_quality = approx`). `Pre-Main Sequence` is not used above logAge 8.7. These thresholds are heuristic and not calibrated.

### 10.4 Stage 4: kinematics (`kinematics.py`)

| Parameter | Default | What it is | How it is used |
|---|---|---|---|
| `KIN3D_MODE` | `precision` | `precision`: keep stars with `e_Plx/Plx <= KIN3D_MAX_FRAC`. `shrink`: empirical-Bayes parallax pulled toward the cluster value. `raw`: `d = 1000/Plx` for all stars | controls the line-of-sight smearing of the 3-D map |
| `KIN3D_MAX_FRAC` | 0.05 | Largest allowed parallax fractional error | `precision` filter |
| `KIN3D_DEPTH_PC` | 5.0 pc | Assumed cluster depth that sets the prior width `tau = plx_c^2 x depth / 1000` (mas) | `shrink` weights: `1/e_Plx^2` (data) and `1/tau^2` (prior) |
| `KIN3D_FRAME` | `galactic` | `galactic` rotates ICRS (x, y, z) to Galactic axes with the Hipparcos matrix [16]; `icrs` keeps equatorial axes | 3-D coordinates |
| `KIN3D_CENTRE` | True | Subtract the median position | cluster at the origin |
| `MIN_STARS_3D` | 3 | Stars that must survive the distance filter | otherwise an error |

Outputs: x, y, z, distance and `e_Plx/Plx` per star; the residual proper motion `(pmRA - median, pmDE - median)` per star (drawn as unit arrows); and shape diagnostics:

| Diagnostic | Meaning |
|---|---|
| `elongation` | `sqrt(largest / mean of the other two eigenvalues)` of the position covariance; about 1 means round |
| `angle_to_los_deg` | Angle between the long axis and the line of sight (a needle along the line of sight signals parallax-error smearing) |
| `expected_err_sd_pc`, `implied_depth_pc` | Spread expected from parallax errors alone, and the remaining true depth `sqrt(observed^2 - expected^2)` |

### 10.5 Stage 5: mass function (`imf.py`)

| Parameter | Default | What it is | How it is used |
|---|---|---|---|
| `mass_min`, `mass_max` (`M_MIN_FLOOR`, `M_MAX_CAP`) | 0.08, 50 Msun | Mass range accepted | masses outside are dropped |
| `include_companions` | off | Add companion masses (`MC_CompMass`) to the sample. Unchecked by default. `MC_CompMass` is written by `POST /api/compute-binaries`, so run that step first; without the column the option is ignored | needs `MC_CompMass` |
| `include_approx_ml` (`INCLUDE_APPROX_ML`) | off | Masses flagged `MC_Mass_src = approx_ML` (crude luminosity fallback, `Mass_quality = approx`) are excluded from the fit unless you opt in | quality gate |
| `method` (`METHOD`) | `mle` | `mle`: truncated power-law maximum likelihood on [m_min, m_max], Gamma = 1 - alpha, sigma from `N_BOOT` = 1000 seeded bootstrap resamples. `binned`: the old Poisson-weighted line fit | slope and error |
| `N_BINS` (`bins`) | auto | Number of log-mass bins; auto = `min(15, max(8, ceil(log2 N + 1)))` | equal-width bins in log10 M |
| `COMPLETE_FRAC` (`gmm.py`) | 0.9 | Retained fraction (quality-cut survivors / raw stars in the distance window) that still counts as complete. `G_lim` = faintest G reached before the cumulative fraction, or the fraction in that magnitude bin alone (`LOCAL_CHECK`), first drops below it; converted to the mass above which every star of the reddened isochrone is brighter than `G_lim - DM` | **measured** completeness limit (needs stage 1 + a fetched isochrone) |
| `COMPLETE_NSIG` (`gmm.py`) | 2.0 | A fraction counts as below the threshold only when it is lower by more than this many counting errors, `sqrt(f (1 - f) / n)`. 7 of 10 stars kept is 0.70 +- 0.14, not a drop. In simulated clusters with a known limit, 2.0 gave the smallest scatter of Gamma | stops one sparse bright bin from ending the search |
| `limit_warning` | output | Text shown next to the result when the limit is not measured, or lies far below the lowest fitted mass (`lower_edge_p` < 0.01) | do not quote Gamma until it is cleared |
| `FIT_MIN_LOGM` (`fit_min_logM`) | -0.7 (about 0.2 Msun) | Fallback completeness limit, used only when no measured limit exists. Sending `fit_min_logM` in the request (or moving the slider) overrides the measured value | bins below the limit are shown (open markers) but not fitted. **Do not tune it to favour a model** (circular) |
| `MIN_MASSES` | 20 | Minimum stars | otherwise an error |
| `dN/dlogM` | formula | Stars per dex of mass, `count / bin_width`; error `sqrt(count) / bin_width` (Poisson) | observed points |
| Models | fixed | Salpeter [15]: slope `1 - alpha` with `alpha = 2.35`. Kroupa [15]: broken power law (alpha 0.3 / 1.3 / 2.3, breaks 0.08 and 0.5 Msun). Chabrier [15]: log-normal below 1 Msun (`m_c = 0.08`, `sigma = 0.69` dex), power law above | compared with the data |
| Scaling | formula | Each model is scaled so its integral over the complete range equals the observed count there | no free parameter |
| Reduced chi^2 / Cash | formula | Model counts are integrated over each bin. `sum((obs - model)^2 / obs) / (n_bins - 1)` when every complete bin holds >= 5 stars, otherwise the Cash statistic `2 sum(mu - n + n ln(n / mu))` / (n_bins - 1) | compare models **relatively** |
| Slope fit | formula | `mle` (default): see `method` above; the binned fit is always reported alongside (binned R^2). The Salpeter slope is -1.35 | reported with error |
| `MF_LABEL_INITIAL`, `MF_LABEL_PRESENT`, `IMF_LOGAGE_SPLIT` | IMF / Present-Day Mass Function, 7.5 | Heading and plot title follow the age: log(age/yr) <= 7.5 -> "Initial Mass Function (IMF)", above -> "Present-Day Mass Function" (stellar evolution and dynamics have modified the observed mass function) | label |
| `COMPLETENESS_G50`, `COMPLETENESS_W` | 17.2, 0.65 | Illustrative logistic completeness curve; **an assumption**, shown (flagged) only when no measured curve exists | display only |

### 10.6 Web-service and session settings (`starnest/api.py`)

| Parameter | Default | Meaning |
|---|---|---|
| `MAX_UPLOAD_MB` | 50 | Largest accepted upload |
| `SESSION_MAX`, `SESSION_TTL_S` | 20, 6 h | Visitor sessions kept in memory, and idle time before one is dropped; every visitor has a private state |
| `STARNEST_NO_PROXY`, `STARNEST_PROXY`, `STARNEST_IPV4_ONLY` | environment variables | Network switches for IRSA and CMD calls: ignore the system proxy, force a proxy URL, use IPv4 only |

### 10.7 Routes of the web service

| Endpoint | Module | What it returns |
|---|---|---|
| `POST /api/gmm-diagnostics` | `gmm.py` | HDBSCAN cross-check (Jaccard overlap with the GMM members) and per-star PMemb scatter from `N_RESAMPLE` draws within the Gaia errors |
| `POST /api/compute-binaries` | `binaries.py` | `MC_Mass`, `MC_CompMass`, `is_binary`, `q` per star (nearest synthetic system in G, BP, RP, `N_MC` repeats) and the cluster mass `M_T`. `is_binary` is a probability under the assumed `F_BIN`, not a detection. `M_T` uses the completeness limit of the mass function: `fit_min_logM` in this request, else the value last set in `/api/compute-imf` (slider), else the measured limit |
| `POST /api/compute-velocities` | `kinematics.py` | `v = 4.74 mu / plx`, perspective-corrected (Gaia RV), median `v_out` / `v_az` with bootstrap errors, ML `sigma_1D` with an outlier mixture chosen by delta-BIC, virial sigma |
| `POST /api/compute-dynamics` | `dynamics.py` | Mass-segregation ratio sweep, tidal radius, relaxation time, optional galpy orbit and tail check |
| `POST /api/paper-figure` | `paper_figures.py` | One plot of the page as PDF, EPS, TIFF or PNG for MNRAS or the AAS journals; the request holds the visible series, nothing is stored |
| `POST /api/fit-isochrone-likelihood` | `extinction_isochrone.py` | Likelihood fit of A_V, DM, equal-mass-binary fraction and outlier fraction; `dust_source` = `sfd` / `bayestar` / `free` |
| `GET /api/download-irsa` | `api.py` | The filtered member file with the E(B-V) columns IRSA returned for every star |
| `GET /api/session?filename=` | `api.py` | What the server still holds for this visitor (upload reply and newest GMM reply of that file); lets the page come back after a browser refresh |
| `GET /api/hunt-reffert?name=` | `gmm.py` | Optional literature prefill; never applied automatically |

`/api/run-gmm` also accepts optional `cluster_rule` (`smallest_det` or `closest_to_literature`, with `lit_pm` and `lit_plx`). `half_width_mode: auto` calculates the half width from the file (`distance_lit` is then required). The reply states the rule used (`stats.cluster_rule`), the window, where its half width comes from and the window check (`stats.window`).

Everything that needs an isochrone (binaries, dynamics, isochrone fit) requires the "Apply Extinction & Fetch PARSEC" step first.

---

## 11. External websites and services

| Service | Address | Used for | Needed when |
|---|---|---|---|
| Gaia Archive | https://gea.esac.esa.int/archive/ | Source of a DR4 input CSV | before the app, by you |
| Gaia DR3 via VizieR [1], [2], [6] | https://vizier.cds.unistra.fr (catalogue `I/355/gaiadr3`) | Source of the input CSV (cone search around the cluster) | before the app, by you |
| IRSA Dust (SFD) [7], [8] | https://irsa.ipac.caltech.edu/applications/DUST/ ("Upload Table" form; `nph-dust` for one position) | E(B-V) of every member star, or at the cluster centre | stage 2 (internet) |
| CMD 3.9, PARSEC isochrones [10], [11] | https://stev.oapd.inaf.it/cgi-bin/cmd | Isochrone in Gaia EDR3 (= DR3) or Gaia DR4 photometry | stage 3 (internet) |
| Streamlit Community Cloud | https://streamlit.io | Hosting of the public app | online use |
| Front-end libraries (CDN) | Tailwind CSS (`cdn.tailwindcss.com`), Plotly.js 2.27 (`cdn.plot.ly`), GSAP 3.12 and Font Awesome 6.5 (`cdnjs.cloudflare.com`), Google Fonts (Inter) | Page style, plots, animation, icons | whenever the page loads (internet) |

IRSA and CMD are shared public services: the app caches results, spaces its requests, never retries a request that failed because of bad parameters, and sends nothing while a slider moves.

---

## 12. Limitations and validation

- The membership is a three-dimensional Gaussian mixture; with a wide distance window the member list can contain field stars. Always inspect the distance distribution of the members.
- The IRSA E(B-V) is the total dust along the line of sight: an upper limit for the cluster. The optional factor that scales it to the cluster distance assumes a smooth layer and can be wrong by a factor of 2 to 3.
- One A_V is used for the whole isochrone: differential reddening across the cluster is not modelled and widens the sequence.
- Red dwarfs (M_G > 8) are 0.04 to 0.14 mag redder than PARSEC v1.2S, so their overlay and photometric masses are less reliable. For Stock 2 the fitted distance modulus is about 0.17 mag below the parallax value; the cause is not known (age, [M/H] or differential reddening are candidates).
- The mass function counts unresolved binaries as single stars, while Salpeter, Kroupa and Chabrier describe individual stars; this makes the observed slope look shallower at low mass.
- The in-browser fallback engine can only fetch isochrones if the CMD server allows cross-origin reads; its replies carried no such permission on 29 December 2026, so use the Python back end for isochrones.
- Star-type rules are heuristics. The mass-function completeness limit is measured from the fraction of stars that survive the quality cuts versus G (`COMPLETE_FRAC`); `FIT_MIN_LOGM` (-0.7) is only the fallback when no measured limit exists. That fraction counts losses to the quality cuts, not Gaia's intrinsic incompleteness (crowding, scanning law).
- The mass function endpoint (`/compute-imf`) uses `MC_Mass` from `derive_columns`: a single-star main-sequence interpolation on the isochrone, so unresolved binaries are not modelled there and the masses depend on the age you set. The binary-aware masses and total cluster mass (`binaries.py`) are a separate endpoint and are not fed back into the mass-function slope.
- `binaries.py` assumes a fixed synthetic binary fraction `F_BIN` = 0.5 with companions drawn from U(0, M_primary), injects no photometric errors into the synthetic cluster, and uses the assumed `F_BIN` (not the fraction measured from the observed stars) in `M_T = M_obs + M_unseen (1 + F_bin q) + M_WD`. The unseen mass is the fitted power law down to 0.5 Msun and a Kroupa slope of 1.3 from there to 0.09 Msun, so `M_T` carries a large systematic error.
- Results depend on the Gaia zero-point (`PLX_ZP`); the default is 0.

### Gaia DR3 against DR4: Phase 6 validation (v2.2.0) did NOT pass

v2.2.0 adds a Gaia DR4 input path (`starnest/gaia_release.py`: DR4 per-star parallax bias, DR4 quality preset, unvetted-row handling). Before release, six clusters were run on both releases and compared against limits fixed in advance (`phase6_kit/`). **The comparison gate failed. Limits were not moved after seeing the data.**

| Cluster | d_plx pull (limit 1.0) | sigma_1D pull (limit 1.0) | IMF slope, common mass range (limit 2.0) |
|---|---|---|---|
| UBC 52 | 0.84 pass | 0.83 pass | -0.38 pass |
| UPK 545 | 0.93 pass | 2.04 **fail** | -0.51 pass |
| Haffner 14 | 2.77 **fail** | 4.36 **fail** | -4.58 **fail** |
| Melotte 111 | 0.99 pass (marginal) | 0.92 pass | -0.62 pass |
| NGC 2910 | 5.29 **fail** | 2.16 **fail** | -1.19 pass |
| Ruprecht 147 | 1.25 **fail** | 1.07 **fail** | not computable |

What the failures mean, and what they do not:

- **Distance.** All six distance pulls are positive: the DR3 distance is the larger one in every cluster. Shared-star tests show a common offset of about 8-9 micro-arcsec between the two releases' calibrated parallaxes, equal to the documented systematics (DR4 8.0, DR3 11.6 micro-arcsec). The gate uses sampling-only errors, so it cannot pass for a cluster whose statistical parallax error is below about 8 micro-arcsec (Haffner 14 at 0.27 mas, NGC 2910, Ruprecht 147). That is a design flaw of the gate, not evidence that either release is wrong; the limit stays as registered and a systematic floor will be pre-registered for a future release. A per-star zero-point option exists as a secondary check only (it was declared before it was run and does not replace the gate); making it the DR3 default is deferred to a future release after an independent test.
- **Velocity dispersion.** sigma_1D differs mostly through member composition and DR3's roughly 3x larger proper-motion errors (Haffner 14: shared members 0.78 vs 0.65 km/s). Inflating the errors by the documented 1.05-1.3 factor does not close the gap (best case still 2.8 sigma).
- **Low Galactic latitude (|b| < 5 deg: NGC 2910 b = -1.2, UBC 52 +1.5, Haffner 14 -2.1).** The SFD dust column is the total Galactic column; for NGC 2910 it gives A_V = 5.0 while the CMD prefers 0.75 (literature E(B-V) 0.22). Absolute masses, A_G and isochrone distances there are unreliable, and fixing E(B-V) changes the fitted slopes by 1-2 in Gamma. Treat mass-function slopes of such clusters as relative (DR3 against DR4), not absolute. The API returns `dust_warning` in this regime. The NGC 2910 DR4 isochrone-distance check fails (7.52) in the gate run, which used the SFD column.
- **Haffner 14.** The CMD likelihood does not constrain age or A_V: BIC keeps falling to the edge of the age grid with the binary fraction pegged at 1.0. The age 8.6 is a frozen literature value; absolute Haffner 14 masses are not trustworthy. `f_bin_pegged` / `fit_valid` flag such fits.
- **UPK 545.** The pre-registered check against Gaia GSP-Phot extinction failed (A_G 0.204 from the CMD against 0.535 from GSP-Phot, pull -3.3). A free-A_V fit prefers an A_V near 0 (pegged at the lower bound in DR4), so the CMD and GSP-Phot disagree and the cause is unresolved.
- **Other.** Melotte 111's DR3 IMF completeness limit (G = 10.5) is implausible; its IMF was compared on the common range. Ruprecht 147 was re-run with a +-60 pc distance window after the first run used a window that admitted field stars (configuration error; the first run is archived); its IMF step does not complete (one complete bin).

- **Isochrone distance is bound-limited in places (exploratory [M/H] re-run, not a re-score).** Re-running the [M/H]-dependent steps with literature [M/H] values (`phase6_kit/phase6_mh_rerun.py`) left membership unchanged and moved d_iso by up to +12 pc for the nearby clusters. For NGC 2910 both releases end with A_V on the upper bound (5.0) and the DR4 d_iso jumps from 1601 to 1244 pc between [M/H] = 0 and 0.20, so the fit has more than one basin in A_V; its agreement with the parallax distance is weak evidence because the distance-modulus prior is tied to the parallax. Melotte 111 ends with A_V on the lower bound. `av_pegged` flags such fits. The pre-registered verdicts above were not changed.

These runs used the EDR3 passbands of CMD 3.8 for both releases and the code before the corrections listed in `CHANGELOG.md`; they have not been repeated. `phase6_kit` keeps `photsys: gaiaEDR3` for both releases, as registered.

Until a gate with pre-registered systematic floors passes, treat DR4 results as experimental and compare DR3 and DR4 outputs on the same members before drawing astrophysical conclusions.

---

## 13. Repository layout

```
starnest/                       Python package (pyproject.toml); no UI code, every module can be imported on its own
  api.py                          FastAPI back end: per-visitor sessions, upload, routes
  schemas.py                      Pydantic request models (HTTP 400 naming the bad fields)
  gmm.py                          Stage 1: quality cuts, GMM membership, reliability diagnostics
  gaia_release.py                 Reads Gaia DR3 (VizieR) and DR4 (Gaia Archive) CSVs; maps them to the column names above
  extinction_isochrone.py         Stages 2-3: IRSA extinction, PARSEC isochrone, fit quality, likelihood fit
  ext_law.py                      Colour-dependent Gaia extinction A_G, A_BP, A_RP per A_V (fitted to CMD 3.9)
  parsec_grid.py                  Local PARSEC grid: read, bilinear interpolation, A_V shift
  build_grid.py                   One-off download of that grid from CMD 3.9 (one grid per photometric system)
  kinematics.py                   Stage 4: 3-D map, proper-motion vectors, velocities
  imf.py                          Stage 5: mass function and model comparison
  stars.py                        Star types, masses, completeness mass, total mass: rules shared by app, batch and single files
  paper_figures.py                Figures for MNRAS and the AAS journals
  steps/                          One file per processing step with run() and a terminal command (section 5)
  binaries.py, dynamics.py        Binary-aware masses; mass segregation, tidal radius, relaxation time, orbit
  cli.py, report.py               Batch runner; figure export and one-page report
standalone/                     The same steps as single files that need nothing else (generated, section 5)
tools/build_standalone.py       Makes standalone/ from starnest/steps/
index.html                      Web page (markup)
assets/                         css/styles.css; js/plot-tools.js (spacing of toolbar, title and legend, picture download); js/app.js (page logic, plots, in-browser fallback engine); js/panels.js (Python-only panels); js/release.js (Gaia DR3 / DR4: release selector, badge, warnings, DR4 cuts, Archive-column aliases for the in-browser engine);
                                js/footer.js (footer, citation modal); js/tailwind-config.js
images/team/                    Team photos (file name = member name)
streamlit_app/                  Streamlit Community Cloud entry point, bridge and its requirements
tests/                          pytest suite (runs offline)
phase4_kit/, phase6_kit/        Pre-registered DR3-against-DR4 validation scripts and diagnostics (section 12); not needed to run the app
examples/                       Batch config, literature table template, verify.py (section 7.3)
.github/workflows/ci.yml        pytest + ruff on every push
pyproject.toml                  Package metadata and dependencies (extras: api, orbit, dust, dev); ruff and pytest settings
requirements.txt                `-e .[api]`: the same dependencies, for tools that look for this file name
CITATION.cff, .zenodo.json      Citation metadata (GitHub "Cite this repository") and Zenodo archive metadata
CHANGELOG.md                    Release notes (2.2.0, 1.1.0, 1.0.0)
SECURITY.md                     Security policy (GitHub shows it under the Security tab and next to the README)
LICENSE                         MIT licence
```

---

## 14. Tests and style

```
pip install -e ".[api]" pytest ruff
pytest -q          # offline; galpy tests skip when galpy is absent
ruff check .
```

GitHub Actions (`.github/workflows/ci.yml`) runs both on every push.

What the tests cover, among others: the single files give the same members, masses, slope, total mass, velocities and dynamics as the web routes; the files of `standalone/` are up to date (`python tools/build_standalone.py --check`); the figures have the width, letter size, line width and embedded fonts of section 6.

---

## 15. Team

| Member | Role |
|---|---|
| Neelam Panwar | Research supervisor, Scientist "D", ARIES Nainital |
| Richa Kundu | Research supervisor, Assistant Professor, Miranda House (University of Delhi) |
| Nikhil Kaushik | Researcher, M.Sc. Physics, IIT Roorkee |
| Pryanshu Basur | Researcher, M.Sc. Physics, IIT Mandi |
| Monu | Researcher, M.Sc. Physics, Dept. of Physics and Astrophysics (University of Delhi) |
| Shruti Prasad | Researcher, Int. PhD Physics, IISc Bengaluru |

## 16. How to cite

**Software.** Use `CITATION.cff` (GitHub shows a "Cite this repository" button). A Zenodo DOI is added to it after the first archived release (`.zenodo.json` holds the Zenodo metadata).

**Paper.** Our photometric and kinematic study of six open clusters (Haffner 14, Melotte 111, NGC 2910, Ruprecht 147, UBC 52, UPK 545) is in preparation and has no journal reference or DOI yet. It is listed under `references` in `CITATION.cff` as an unpublished working paper and is not the preferred citation. When it is published, move it to `preferred-citation`.

**Data and models.** Cite the data and model papers of the stages you use (section 17): Gaia [1-5], PARSEC [10-12], the dust map [7-8] and the cluster reference COCD [20].

### Relation to Almeida et al. (2023)

The binary-aware mass method (`binaries.py`) is **inspired by** Almeida, Monteiro & Dias (2023, MNRAS 525, 2315; [13]) and shares its core idea: a synthetic cluster (10 000 stars, Chabrier IMF, 50 % binaries, companion mass uniform in 0 to M_primary) is matched star by star to the observed stars by the nearest Euclidean distance in (G, BP, RP), repeated many times, with the median as the mass and the standard deviation as the error. **StarNest is not a strict replication.** What differs, as implemented:

| Step | Almeida et al. 2023 | StarNest |
|---|---|---|
| Cluster parameters | Age, distance, extinction and [Fe/H] taken from the Dias et al. 2021 catalogue, updated with Gaia eDR3 | Membership by the GMM of this app; E(B-V) from the IRSA dust map; age from the user (or the likelihood fit) |
| Synthetic cluster | Gaia photometric errors are added to the synthetic stars | No photometric errors are added |
| Binary fraction in `M_T` | Measured from the observed stars | The assumed input `F_BIN` (0.5) |
| Present-day mass function | Two-part segmented line fitted to a Sturges-binned histogram | Truncated power-law maximum likelihood above a measured completeness limit (one slope, bootstrap error); the binned fit is kept for comparison |
| Cluster mass | Two variants (integrated mass function; detailed, with separate single / primary / secondary mass functions); flat 20 % error | One formula; fitted power law extrapolated to 0.5 Msun, slope 1.3 below; no separate primary / secondary mass functions; error is not propagated |
| White-dwarf mass | Cummings et al. 2018 [21] relation for progenitors of 0.85 to 7.50 Msun | Cummings et al. 2018 [21] piecewise relation (PARSEC-based set) coded for 0.87 to 8.2 Msun |
| Mass segregation | Ratio of mean radii of stars above and below 1 Msun, plus a Kolmogorov-Smirnov test | Minimum-spanning-tree ratio Lambda_MSR (Allison et al. 2009) for the N most massive stars |

Results from StarNest are therefore not expected to reproduce numbers published with the OCMass app, and should not be presented as such.

## 17. References

1. Gaia Collaboration, Prusti T. et al., 2016, A&A 595, A1 (the Gaia mission).
2. Gaia Collaboration, Vallenari A. et al., 2023, A&A 674, A1 (Gaia DR3).
3. Lindegren L. et al., 2021, A&A 649, A2 (Gaia EDR3 astrometric solution; RUWE).
4. Lindegren L. et al., 2021, A&A 649, A4 (parallax bias and zero-point).
5. Riello M. et al., 2021, A&A 649, A3 (Gaia EDR3 photometry).
6. Ochsenbein F., Bauer P., Marcout J., 2000, A&AS 143, 23 (VizieR).
7. Schlegel D. J., Finkbeiner D. P., Davis M., 1998, ApJ 500, 525 (SFD dust map).
8. Schlafly E. F., Finkbeiner D. P., 2011, ApJ 737, 103 (recalibration, `A_V = 2.742 E(B-V)` for SFD).
9. Cardelli J. A., Clayton G. C., Mathis J. S., 1989, ApJ 345, 245 (extinction law).
10. Bressan A. et al., 2012, MNRAS 427, 127 (PARSEC).
11. Chen Y. et al., 2014, MNRAS 444, 2525; Tang J. et al., 2014, MNRAS 445, 4287; Chen Y. et al., 2015, MNRAS 452, 1068; Marigo P. et al., 2017, ApJ 835, 77 (PARSEC extensions).
12. Chen Y. et al., 2019, A&A 632, A105 (YBC bolometric corrections).
13. Almeida A., Monteiro H., Dias W. S., 2023, MNRAS 525, 2315 (arXiv:2307.15182), "Revisiting the mass of open clusters with Gaia data" (the OCMass method and web app, https://ocmass.streamlit.app). StarNest is inspired by, not a replication of, this method (section 16).
14. Dempster A. P., Laird N. M., Rubin D. B., 1977, JRSS B 39, 1 (EM algorithm); Schwarz G., 1978, Ann. Statist. 6, 461 (BIC); Pedregosa F. et al., 2011, JMLR 12, 2825 (scikit-learn).
15. Salpeter E. E., 1955, ApJ 121, 161; Kroupa P., 2001, MNRAS 322, 231; Chabrier G., 2003, PASP 115, 763 (initial mass functions).
16. ESA, 1997, The Hipparcos and Tycho Catalogues, ESA SP-1200 (ICRS to Galactic rotation matrix).
17. Bohlin R. C., Hubeny I., Rauch T., 2020, AJ 160, 21 (CALSPEC / Vega reference spectrum).
18. Astropy Collaboration, 2022, ApJ 935, 167; Ginsburg A. et al., 2019, AJ 157, 98 (astroquery).
19. Sim G. et al., 2019, J. Korean Astron. Soc. 52, 145 (the UPK cluster catalogue; source of the example cluster).
20. Kharchenko N. V., Piskunov A. E., Roser S., Schilbach E., Scholz R.-D., 2005, A&A 438, 1163 (COCD, the Catalogue of Open Cluster Data; the "Cluster parameters: COCD" label in the app footer). Note that COCD (2005) predates the UPK and UBC cluster discoveries, so it cannot be the source of parameters for those clusters.
21. Cummings J. D., Kalirai J. S., Tremblay P.-E., Ramirez-Ruiz E., Choi J., 2018, ApJ 866, 21 (initial-final mass relation).
22. Bonifacio P., Monai S., Beers T. C., 2000, AJ 120, 2065 (dust in front of a source from the total SFD column, h = 125 pc).
23. Green G. M. et al., 2019, ApJ 887, 93 (Bayestar19 three-dimensional dust map).
24. Alonso-Santiago J. et al., 2021, A&A 656, A149 (Stock 2: reddening, age and [Fe/H] from spectroscopy).
