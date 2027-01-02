# StarNest

[![CI](https://github.com/NIKHILKAUSHIK9/StarNest/actions/workflows/ci.yml/badge.svg)](https://github.com/NIKHILKAUSHIK9/StarNest/actions/workflows/ci.yml)

**Photometry and kinematics of open star clusters with Gaia DR3 and Gaia DR4.** StarNest goes from a Gaia table of one sky field to cluster members, extinction, an isochrone fit, motions, the mass function, the total mass and the dynamical state. Use it as a web app, as single Python files in your terminal, or as a batch program for many clusters.

| | |
|---|---|
| Live app | <https://starnest.streamlit.app/> |
| Data | Gaia DR3 (VizieR or Gaia Archive) and Gaia DR4 (Gaia Archive); the release is recognised from the file. Results from DR4 are **experimental** (section 12) |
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
9. [Gaia DR3 and DR4: data, differences, workflow](#9-gaia-dr3-and-dr4-data-differences-workflow)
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

### 1.1 The steps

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

### 1.2 Use cases

| You want to | Use | Gaia release | Section |
|---|---|---|---|
| Study one cluster from the Gaia table to the mass function, with plots to check every step | web app | DR3 or DR4 | 4 |
| Publish parameters that can be compared with existing cluster catalogues | web app or batch | DR3 as main result, DR4 as second run | 9.5, 9.6 |
| Reach fainter members and smaller velocity errors than DR3 allows | web app or batch | DR4 (experimental) | 9.5 |
| Find out whether a result depends on the data release | batch, one entry per release | both | 9.6 |
| Analyse many clusters with the same settings | batch, optional local PARSEC grid | DR3, DR4 or mixed | 7 |
| Get one quantity from your own table (mass-function slope, dispersion, mass segregation, ...) | one single file | none needed for a list of masses | 5 |
| Test a member list: errors resampled, second method, other cluster component | Membership tab, or `membership.py --check` | DR3 or DR4 | 4.1 |
| Make figures for MNRAS, ApJ or AJ, also from your own CSV | download icon of a plot, or `journal_figure.py` | any | 6 |
| Use the functions in a notebook or in your own pipeline | Python package or `run()` of a single file | DR3 or DR4 | 5.3, 8 |
| Teach or look around without installing anything | live app, or `index.html` in the browser | DR3 or DR4 | 3.4 |

### 1.3 Features at a glance

| Area | Features |
|---|---|
| Input | VizieR and Gaia Archive column names, DR3 or DR4 recognised, check for cut-off downloads, per-star DR4 parallax correction, quality cuts that follow the release |
| Membership | Gaussian mixture in proper motion and parallax, number of components by BIC, distance window calculated from the data, warning when the window cuts the cluster, reliability by resampling and HDBSCAN, literature values of Hunt & Reffert (2023) |
| Extinction | IRSA dust value for every star, average editable, colour-dependent Gaia extinction, Bayestar19 or free fit as alternatives, warning near the Galactic plane |
| Isochrones | PARSEC from CMD 3.9 in the passbands of the release, or a local grid; likelihood fit of A_V, distance modulus, binaries and outliers |
| Masses | star types, mass of every star, primary and companion masses, total mass with unseen stars and white dwarfs |
| Mass function | measured completeness limit, maximum-likelihood slope with bootstrap error, comparison with Salpeter, Kroupa and Chabrier |
| Motions | 3-D map, motion vectors, expansion, rotation, velocity dispersion with errors, perspective correction |
| Dynamics | mass segregation, tidal radius, relaxation time, Galactic orbit |
| Output | CSV of every table, figures for journals (PDF, EPS, TIFF, PNG), one-page PDF report, summary table, manifest with versions and checksums |
| Ways to run | web app (local or Streamlit Cloud), 11 single files, batch runner, Python package, HTTP API, browser-only mode |

### 1.4 DR3 and DR4 in short

- **Upload either file.** StarNest finds out the release and sets quality cuts, parallax correction, isochrone passbands and epoch for it. The badge on the Membership tab shows what was chosen.
- **DR3 is the tested path.** **DR4 is experimental:** a comparison of six clusters in both releases did not meet the limits set before it (section 12).
- How to download the files, what differs, and which release to take: section 9.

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
| "Missing required columns" | The CSV lacks columns from section 9.1 | download the file again with all of them (sections 9.2 and 9.3) |
| A DR4 file is shown as DR3 | The export has no column that exists only in DR4 | download it again with `tentative_parallax_bias` and `unreliable_astrometry` (section 9.3), or set Release to DR4 |
| "INCOMPLETE FILE?" | The number of rows equals a query limit, or one side of the field is empty | repeat the query without a row limit |
| Upload refused | File larger than 50 MB | download only the columns of section 9 and a limited parallax range, or set `STARNEST_MAX_UPLOAD_MB=200` before starting your own copy (at most 250 000 stars) |

---

## 4. The app, tab by tab

Work from left to right: every tab uses the result of the tab before it. A `?` next to a setting explains it. The badge at the lower left says which engine calculates (Python, or the smaller one in the browser when no server answers).

### 4.1 Membership

1. Drop the Gaia CSV (up to 50 MB). The release (DR3 or DR4) is recognised from the columns and shown in a badge with the epoch and the parallax correction. A warning appears when the download was cut.
2. Type the distance of the cluster (`Dist Lit`). Leave `Half Width` empty: it is calculated from the file (section 10.1).
3. Press **Run GMM Analysis**.

| Feature | What it does |
|---|---|
| Gaia release panel | Release: auto, DR3 or DR4. Parallax correction: auto, per-star bias, none. For DR4 also: DR4 cuts or DR3-equivalent cuts, drop unreliable stars, keep unvetted stars (section 9.4) |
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

`config.yaml` has `output_dir`, `steps`, `defaults` (one dict per step: gmm, cmd, imf, binaries, velocities, dynamics, isofit) and `clusters` (name, csv, optional per-step overrides). See `examples/config.example.yaml` (one DR3 and one DR4 cluster). Keys per cluster that concern the release: `release: auto|DR3|DR4`, `plx_correction: auto|bias_column|none`, `phot_offset: none|dr3_equivalent`, `gmm: {quality_preset: release|dr3}` (section 9.4). Per cluster it writes the member / extinction / isochrone / IMF / binary CSVs (`index=False`), PDF + PNG figures and `<name>_report.pdf` (one A4 page, warnings included). Per run it writes `summary.csv` (N, d, E(B-V), logAge, Gamma, sigma_Gamma, MSR, v_out, sigma_1D plus status, isochrone source, isochrone passbands (`photsys`), warnings) and `run_manifest.json` (parameters, package versions, SHA-256 of every input and of the grid). The CLI calls the same FastAPI app in-process, so its numbers are the web page's numbers. Exit code 0 = all ok, 1 = a cluster or step failed (others still written), 2 = config error.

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

---

## 8. Using the package from Python

```python
from starnest import gmm as GMM, kinematics as KIN, imf as IMF
from starnest.gaia_release import load_gaia_csv

raw, info = load_gaia_csv("UPK545.csv")                               # DR3 or DR4; info: release, epoch, parallax correction, warnings
clean = GMM.apply_quality_cuts(raw, GMM.quality_for(info["release"])) # cuts of that release (section 9.4)
hw    = GMM.auto_half_width(clean, 341.0)["half_width"]                # or type your own half width in pc
res   = GMM.run_gmm(clean, distance_lit_pc=341.0, half_width_pc=hw, optimizer="converged")
print(res.k, res.summary["n_members"])                                # chosen K, members

kin = KIN.compute_kinematics(res.members, mode="precision", max_frac=0.05)
KIN.save_kinematics(kin, "UPK545", out_dir="starnest_output")           # CSV files (index=False)

imf = IMF.compute_imf(masses)                                         # masses: array in Msun
print(imf.chi2)                                                       # reduced chi^2 per model
```

`GMM.save_members`, `EXT.save_outputs`, `IMF.save_imf` and `BIN.save_binaries` write the tables of the other steps in the same way. Stage 2-3 functions (`apply_extinction`, `get_parsec`, `fit_quality`) are in `starnest.extinction_isochrone` (`EXT`), the mass of binaries in `starnest.binaries` (`BIN`); without the local grid they need internet access. Install from a clone with `pip install -e ".[api]"`: the web page and its assets are read from the repository folder (set `STARNEST_ROOT` to use another folder).

---

## 9. Gaia DR3 and DR4: data, differences, workflow

| | Gaia DR3 | Gaia DR4 |
|---|---|---|
| Published | 13 June 2022 | 2 December 2026 |
| Observations used | 34 months | 66 months |
| Reference epoch of positions | J2016.0 | J2017.5 |
| Sources | 1.81 billion | 2.8 billion; 2.0 billion of them in the main table `gaia_source` |
| Typical parallax error, G = 9 to 14 / G = 20 | 0.02-0.03 / 0.5 mas | 0.01 / 0.4 mas |
| Typical proper-motion error, G = 9 to 14 / G = 20 | 0.02-0.03 / 0.5 mas/yr | 0.005 / 0.2 mas/yr |
| Radial velocities | 34 million | 85 million reliable ones |
| Parallax bias | no column; StarNest applies nothing by itself, you can type the average of -0.017 mas [4] | column `tentative_parallax_bias` for each star, subtracted by StarNest |

Sources: [2], [3], [25], [26] and the ESA pages for [DR3](https://www.cosmos.esa.int/web/gaia/dr3) and [DR4](https://www.cosmos.esa.int/web/gaia/dr4). `source_id` is **not** the same in the two releases; use the archive table `dr3_neighbourhood` to match stars.

### 9.1 Columns

One CSV file with the stars of one sky field. StarNest reads two families of names and uses the left one inside.

| VizieR (DR3) | Gaia Archive (DR3, DR4) | Meaning | Unit | Needed for |
|---|---|---|---|---|
| `Source` | `source_id` | Identifier | - | your own cross-matches |
| `RA_ICRS`, `DE_ICRS` | `ra`, `dec` | Sky position (ICRS) | deg | extinction, kinematics, sky plots |
| `Plx`, `e_Plx` | `parallax`, `parallax_error` | Parallax and its error | mas | **required** |
| `pmRA`, `e_pmRA`, `pmDE`, `e_pmDE` | `pmra`, `pmra_error`, `pmdec`, `pmdec_error` | Proper motion (RA includes cos Dec) and errors | mas/yr | **required** |
| `Gmag`, `BP-RP` | `phot_g_mean_mag`, `bp_rp` | G magnitude and colour (Vega) | mag | **required** |
| `BPmag`, `RPmag` | `phot_bp_mean_mag`, `phot_rp_mean_mag` | BP and RP magnitudes | mag | extinction, binaries |
| `RUWE`, `gofAL`, `Nper` | `ruwe`, `astrometric_gof_al`, `visibility_periods_used` | Quality of the astrometric solution | - | **required** (quality cuts) |
| `RV`, `e_RV` | `radial_velocity`, `radial_velocity_error` | Radial velocity | km/s | perspective correction, orbit |
| `epsi` | `astrometric_excess_noise` | Extra scatter of the solution | mas | velocities |
| `E(BP/RP)` | `phot_bp_rp_excess_factor` (DR3) | Test for unreliable colours | - | isochrone fit |
| `e_Gmag`, `e_BPmag`, `e_RPmag` | `phot_g_mean_flux_over_error`, same for `bp`, `rp` | Magnitude errors | mag / ratio | weights in the binary step |
| - | `tentative_parallax_bias` (DR4) | Parallax bias of the star | mas | parallax correction |
| - | `unreliable_astrometry` (DR4) | Flag of a poor solution | true / false | quality cut |
| - | `ag`, `ebpminrp`, `mh`, `distance_gspphot` (DR4) | Gaia's own extinction, metallicity, distance | mag, dex, pc | independent check, only reported |

Columns outside this table are kept and ignored. A file with a second table below the first (VizieR, `#Table` line) is read up to that line. The `target_*` and `epoch` columns that the archive adds for a target search are dropped: that `epoch` belongs to the target, not to the data.

### 9.2 Download a DR3 file

**VizieR** (https://vizier.cds.unistra.fr): open catalogue `I/355/gaiadr3`, type the cluster name or coordinates and a radius, tick the columns of section 9.1, set the maximum number of rows to *unlimited* and the output to CSV.

**Gaia Archive** (https://gea.esac.esa.int/archive/): use the query of section 9.3 with `gaiadr3.gaia_source`. Leave out `tentative_parallax_bias`, `unreliable_astrometry`, `ag`, `ebpminrp`, `mh` and `distance_gspphot`; you may add `phot_bp_rp_excess_factor`.

### 9.3 Download a DR4 file

Open the ADQL form of the Gaia Archive (https://gea.esac.esa.int/archive/), paste the query, change the numbers, run it as a job and download the result as CSV.

```sql
SELECT source_id, ra, dec, parallax, parallax_error, tentative_parallax_bias,
       pmra, pmra_error, pmdec, pmdec_error,
       ruwe, astrometric_gof_al, visibility_periods_used, astrometric_excess_noise, unreliable_astrometry,
       phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, bp_rp,
       phot_g_mean_flux_over_error, phot_bp_mean_flux_over_error, phot_rp_mean_flux_over_error,
       radial_velocity, radial_velocity_error, ag, ebpminrp, mh, distance_gspphot
FROM gaiadr4.gaia_source
WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', 346.394, 49.380, 0.65))
  AND parallax BETWEEN 0.9 AND 3.5
```

The numbers are for UPK 185: centre RA and Dec and radius of the field in degrees; parallax in mas, about 0.5 to 2 times 1000 / distance in pc.

| Advice | Reason |
|---|---|
| No `TOP` and no row limit | a cut-off result is an arbitrary part of the field; StarNest warns when it sees one |
| Keep the field and the parallax range clearly wider than the cluster | field stars on all sides are needed to separate the cluster and to calculate the half width and the completeness. Beyond about 1.5 kpc take 0.3 to 2 times 1000 / distance |
| Take the columns above, not `SELECT *` | one star needs about 0.3 kB, so 50 MB hold about 160 000 stars; with all columns it is far fewer |
| Keep `tentative_parallax_bias` and `unreliable_astrometry` | they tell StarNest that the file is DR4. Without any DR4 column the file looks like DR3: set Release to DR4 by hand; the parallaxes then stay uncorrected (distances about 2 % too large at 325 pc) |
| Do not save the CSV with Excel | Excel keeps 15 digits and damages the 19-digit `source_id` |

### 9.4 What StarNest does differently

Everything in this table happens automatically. The last column says how to change it: on the page (panel "Gaia release" unless noted), in a single file, in a batch config.

| Step | DR3 file | DR4 file | Change it |
|---|---|---|---|
| Release | VizieR names, or archive names without a DR4 column | archive names with a DR4 column; also a table that StarNest saved from a DR4 file | Release; `--release`; `release:`. A choice that contradicts the columns is refused |
| Parallax | as published | `Plx = parallax - tentative_parallax_bias` for each star; the published value stays in `Plx_raw`; stars without a bias value stay as they are and are counted | Parallax correction; `--plx-correction`; `plx_correction:`. Constant zero-point for both releases: `Plx ZP` (DR3 average about -0.017 mas [4]) |
| `RUWE` | < 1.6 | < 1.4 | quality cuts; `--ruwe-max`; `gmm: {ruwe_max: }` |
| `Nper` | > 10 | > 19 (10 x 66 / 34 months) | quality cuts; `--nper-min`; `gmm: {nper_min: }` |
| Proper-motion error, parallax S/N, `gofAL` | < 0.1 mas/yr, > 5, < 3 | the same. The smaller DR4 errors let fainter stars pass | quality cuts; `--e-pm-max`, `--plx-snr-min`, `--gofal-max` |
| Stars flagged `unreliable_astrometry` | no such flag | dropped | "drop unreliable"; `gmm: {drop_unreliable: false}` |
| Stars without a quality solution (`RUWE` empty or `Nper` = 0) | dropped by the cuts | kept when their errors are small, marked `Quality_flag = unvetted`; used for membership, masses and mass segregation, not for velocities | "keep unvetted"; `gmm: {keep_unvetted: false}` |
| Isochrone passbands | Gaia EDR3 (same as DR3) | Gaia DR4, from CMD 3.9 | "Isochrone passbands" on the Isochrone tab; `--photsys`; `cmd: {photsys: }` |
| Magnitudes | as published | as published. Option: shift to the DR3 scale (G 0.018, BP 0.012, RP 0.005 mag, for G < 18; measured in the field of UPK 545); the isochrone then uses the EDR3 passbands | `gaia_file.py --phot-offset`; `phot_offset: dr3_equivalent` |
| Magnitude errors | `e_Gmag`, `e_BPmag`, `e_RPmag` when the file has them | from the `flux_over_error` columns | - |
| Unreliable colours | BP > 20.3, and the BP/RP excess factor when the file has it | BP > 20.3 | - |
| Completeness curve | up to G = 20 | up to G = 21 | - |
| Systematic error of the mean proper motion | not added | 0.0041 mas/yr [26], given as error of the mean velocity | `velocities: {pm_floor: }` |
| Epoch shown and saved | J2016.0 | J2017.5 | - |
| Gaia's own extinction, [M/H] and distance | - | medians of the members in the reply of `/api/run-gmm` and in `run_manifest.json` of a batch run | - |
| Browser-only mode | works | works without the "unvetted" rule and without magnitude errors: use the Python engine for results | - |

**Why unvetted stars are kept.** In DR4 many bright stars have no quality solution: 79 of 497 stars with G < 14 in the field of UPK 545 (16 %), against 4 of 488 in DR3. Dropping them removes the most massive members.

### 9.5 DR3 or DR4?

| Aim | Take | Why |
|---|---|---|
| Main numbers of a paper | DR3, with DR4 as a second run | the DR3 path is tested, and most published cluster catalogues are based on DR3; DR4 results are experimental until the comparison of section 12 is passed |
| Faint members, low-mass end of the mass function | DR4 | the same error limits are met by fainter stars |
| Velocity dispersion, expansion, rotation | DR4, checked against DR3 | proper-motion errors of bright stars are about 5 times smaller. At 500 pc, 0.025 mas/yr are 0.06 km/s and 0.005 mas/yr are 0.012 km/s |
| Orbit, perspective correction | DR4 | more radial velocities |
| Comparison with Hunt & Reffert (2023) or other lists from DR2 and DR3 | DR3 | same data, so differences come from the method |
| Distance | either | type `Plx ZP` = -0.017 for a DR3 file (the default is 0); DR4 is corrected star by star. The two scales then still differ by about 0.008 to 0.009 mas (section 12): add this as a systematic error |

State in the paper: release, epoch, quality cuts, parallax correction, passbands. In a batch run the first four are written to `run_manifest.json`, the passbands to `summary.csv`.

### 9.6 The same cluster in both releases

Use the same centre, radius, distance, age and E(B-V) for both files, so that only the data differ. The third run tells changes of the data from changes of the cuts.

```yaml
# python -m starnest run both_releases.yaml
output_dir: both_releases
defaults:
  gmm: {distance_lit: 546, half_width: 110}                             # the same window for every run
  cmd: {age: 8.45, metallicity: 0.01, ebv_mode: fixed, ebv: 0.14}       # the same isochrone input
clusters:
  - {name: UPK_185__DR3,        csv: UPK_185_DR3_raw.csv, gmm: {plx_zp: -0.017}}              # DR3 zero-point, used by every later step; DR4 is corrected star by star
  - {name: UPK_185__DR4,        csv: UPK_185_DR4_raw.csv}
  - {name: UPK_185__DR4_as_DR3, csv: UPK_185_DR4_raw.csv, phot_offset: dr3_equivalent, gmm: {quality_preset: dr3}}   # DR4 data, DR3 cuts and DR3 magnitude scale
```

`summary.csv` then holds the three runs below each other. Compare the mass function only above the brighter of the completeness limits, and give differences in units of their error **plus** the systematic error of the parallax.

### 9.7 Workflow

```
Gaia DR3 CSV (VizieR or Gaia Archive) or DR4 CSV (Gaia Archive)
   |
   v
[0] Release from the column names -> epoch, quality cuts, DR4 parallax correction, check for a cut-off file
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

Typical use in the web app: upload the CSV on the **Membership** tab, run the analysis, then open **Isochrone**, **Kinematics** and **IMF**; every tab reads the member table of the previous step, and each stage offers CSV downloads.

---

## 10. Parameters by stage

### 10.1 Stage 1: quality cuts and GMM membership (`gmm.py`)

**Quality cuts** keep stars with a well-behaved astrometric solution. A star must pass all of them.

| Parameter | DR3 | DR4 | What it is | How it is used |
|---|---|---|---|---|
| `RUWE_MAX` | 1.6 | 1.4 | Renormalised unit weight error; about 1 for a good single-star fit [3] | keep `RUWE <` limit |
| `E_PMRA_MAX`, `E_PMDE_MAX` | 0.1 mas/yr | 0.1 mas/yr | Proper-motion uncertainty | keep `e_pmRA` and `e_pmDE <` limit |
| `PLX_SNR_MIN` | 5 | 5 | Parallax signal-to-noise | keep `Plx / e_Plx >` limit |
| `GOFAL_MAX` | 3 | 3 | Goodness of fit of the along-scan astrometry | keep `gofAL <` limit |
| `NPER_MIN` | 10 | 19 | Number of visibility periods used | keep `Nper >` limit |
| `DROP_UNRELIABLE` | - | True | Flag `unreliable_astrometry` | drop flagged stars |
| `KEEP_UNVETTED` | - | True | Stars without a quality solution | keep them with `Quality_flag = unvetted` (section 9.4) |

**Distance window and GMM.** A Gaussian Mixture Model [14] is fitted in the standardised space (pmRA, pmDE, Plx). The component with the smallest covariance determinant (the tightest blob in proper motion and parallax) is the cluster; every star gets `PMemb`, the posterior probability of belonging to it.

| Parameter | Default | What it is | How it is used |
|---|---|---|---|
| `DIST_LIT_PC` (`Dist_Lit`) | 341 pc | Literature distance of the cluster (UPK 545 in the example; **set your own**). The web page starts empty and does not run without it; the Python function, the command line and the API keep 341 | centre of the distance window |
| `HALF_WIDTH_PC` (`Half_Width`) | web page: empty = calculated; Python, command line, API: 195.5 pc | Half-width of the window | keep `abs(1000/(Plx - zp) - Dist_Lit) < Half_Width` |
| `HALF_WIDTH_NSIG` | 5 | Calculated half width: how many sigma of the member parallaxes the window reaches (sigma = larger of their robust scatter and their median error) | see "How the half width is calculated" below |
| `WINDOW_LOSS_WARN` | 0.10 | Window check: of the quality-cut stars that agree with the members in proper motion and parallax (at any distance), the share outside the window, chance matches of field stars subtracted | from 10 % on the page warns and suggests a window that holds them |
| `PLX_ZP` (`Plx ZP`) | 0.0 mas | Parallax zero-point offset; the Gaia DR3 global value is about -0.017 mas [4] | distance = `1000 / (Plx - zp)`. The value of the membership step is used by all later steps (web page, batch run and single codes) unless you type another one there |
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

### 10.6 Velocities, binaries and dynamics (`kinematics.py`, `binaries.py`, `dynamics.py`)

**Velocities**

| Parameter | Default | What it is |
|---|---|---|
| `VEL_PLX_MODE` (`plx_mode`) | `star` | `star`: v = 4.74 mu / plx with the parallax of each star; `cluster`: one parallax for all |
| `PERSPECTIVE_CORRECTION`, `MIN_RV_STARS` | True, 3 | Removes the apparent expansion caused by the radial motion and by the turning of the east and north directions across the field. Exact for wide fields; first-order formulas [41] leave up to 0.4 km/s at the edge of Melotte 111. The radial part needs at least 3 stars with radial velocity |
| `EPSI_MAX` | 1.0 mas | Largest astrometric excess noise; skipped without the column |
| `N_BOOT_KIN` | 500 | Bootstrap resamples for the errors of v_out, v_az and sigma_1D |
| `DELTA_BIC_MIN` | 10 | The second, broad group (binaries, non-members) is accepted only when BIC improves by more than this |
| `MIN_STARS_DISP` | 8 | Fewer stars: no dispersion |
| `ETA_VIRIAL` | 10 | `sigma_vir^2 = G M / (eta r_hm)` with the projected half-number radius of the members |
| `PM_ERR_INFLATION` (`pm_err_inflation`) | 1.0 | Factor on the proper-motion errors, for a test: the formal DR4 errors are usually too small by 1.05 to 1.3 [26] |

**Binaries and total mass**

| Parameter | Default | What it is |
|---|---|---|
| `F_BIN` (`f_bin`) | 0.5 | Assumed share of binaries in the synthetic cluster |
| `N_SYNTH`, `N_MC` | 10 000, 50 | Synthetic systems per repeat, number of repeats |
| `MATCH_MAX_DIST` | 0.5 mag | A star without a closer synthetic system gets no mass |
| `USE_PHOT_ERRORS`, `PHOT_ERR_FLOOR` | True, 0.01 mag | Distances weighted with the magnitude errors when the file has them |
| `M_BREAK`, `ALPHA_LOW`, `M_UNSEEN_FLOOR` | 0.5 Msun, 1.3, 0.09 Msun | Extrapolation of the mass function to stars that are too faint to be seen |

**Dynamics**

| Parameter | Default | What it is |
|---|---|---|
| `N_MASSIVE` | 5, 10, 20, 40 | Numbers of heaviest stars for Lambda_MSR [42] |
| `N_RANDOM` | 100 | Random groups of the same size to compare with |
| `OORT_A`, `OORT_B` | 15.3, -11.9 km/s/kpc [44] | Galactic rotation in the tidal radius, `r_t^3 = G M / (2 (A - B)^2)` [43]. The general form `G M / (4 A (A - B))` gives a radius 4 % smaller |
| `SIGMA_3D_FACTOR`, `D_FACTOR` | sqrt(3), 2 | Relaxation time `N / (8 ln N) x D / sigma_3D` with the cluster diameter D [45]. With the radius in place of the diameter, as in some textbooks, it is half as long |
| `ORBIT_T_MYR` | 50 Myr | Orbit from today forward and backward (galpy, MWPotential2014 [46]) |
| `TAIL_MIN_LOS_ANGLE_DEG` | 30 deg | If the orbit runs closer than this to the line of sight, the tail check gives no verdict: parallax errors stretch every cluster along that line |

**Membership reliability (`gmm.py`)**: `N_RESAMPLE` = 100 draws within the Gaia errors; HDBSCAN with at least `HDBSCAN_MIN_CLUSTER_SIZE` = 10 stars per group.

### 10.7 Web-service and session settings (`starnest/api.py`)

| Parameter | Default | Meaning |
|---|---|---|
| `MAX_UPLOAD_MB` (`STARNEST_MAX_UPLOAD_MB`) | 50 | Largest accepted upload |
| `OTHER_FILE_DM_TOL` | 0.5 mag | A file other than the one of the isochrone step may use that isochrone only if its stars are at the same distance within this limit. Total mass and velocity dispersion are never taken from another file |
| `SESSION_MAX`, `SESSION_TTL_S` | 20, 6 h | Visitor sessions kept in memory, and idle time before one is dropped; every visitor has a private state |
| `STARNEST_NO_PROXY`, `STARNEST_PROXY`, `STARNEST_IPV4_ONLY` | environment variables | Network switches for IRSA and CMD calls: ignore the system proxy, force a proxy URL, use IPv4 only |

### 10.8 Routes of the web service

| Endpoint | Module | What it returns |
|---|---|---|
| `POST /api/upload-raw` | `gaia_release.py` | Release, epoch, parallax correction, missing columns, completeness of the file, warnings. Form fields `release`, `plx_correction`, `phot_offset` (section 9.4); a release that contradicts the columns gives HTTP 400 |
| `POST /api/run-gmm` | `gmm.py` | Members, non-members, window, table over K, completeness curve. `quality_preset: dr3` runs a DR4 file with the DR3 cuts |
| `POST /api/compute-cmd` | `extinction_isochrone.py` | Extinction, isochrone, star types, masses, fit quality |
| `POST /api/compute-kinematics` | `kinematics.py` | 3-D positions and motion vectors |
| `POST /api/compute-imf` | `imf.py` | Mass function, slope, comparison with the models |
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
| Gaia Archive | https://gea.esac.esa.int/archive/ | Source of a DR4 or DR3 input CSV (section 9.3) | before the app, by you |
| VizieR [6] | https://vizier.cds.unistra.fr (catalogue `I/355/gaiadr3`) | Source of a DR3 input CSV (section 9.2); values of Hunt & Reffert (2023) on request | before the app, by you; optional in the app |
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

### Gaia DR3 against DR4: the comparison did not pass

Six clusters were run on both releases. The limits for "agreement" were fixed before the runs and not changed afterwards. Each number is the difference between DR3 and DR4 divided by its statistical error. **Three of the six clusters fail in distance and four in velocity dispersion, so StarNest calls its DR4 results experimental.**

| Cluster | Distance from parallax (limit 1.0) | Velocity dispersion sigma_1D (limit 1.0) | Slope of the mass function, common mass range (limit 2.0) |
|---|---|---|---|
| UBC 52 | 0.84 pass | 0.83 pass | -0.38 pass |
| UPK 545 | 0.93 pass | 2.04 **fail** | -0.51 pass |
| Haffner 14 | 2.77 **fail** | 4.36 **fail** | -4.58 **fail** |
| Melotte 111 | 0.99 pass (just) | 0.92 pass | -0.62 pass |
| NGC 2910 | 5.29 **fail** | 2.16 **fail** | -1.19 pass |
| Ruprecht 147 | 1.25 **fail** | 1.07 **fail** | not computable |

What is known about the failures:

- **Distance.** DR3 (zero-point -0.017 mas) gives the larger distance in all six clusters. Stars that are in both member lists show a common offset of about 8 to 9 micro-arcsec between the two calibrated parallax scales, as large as the documented systematic errors (DR4 8.0, DR3 11.6 micro-arcsec). The limits used statistical errors only, so a cluster with a statistical parallax error below about 8 micro-arcsec cannot pass (Haffner 14, NGC 2910, Ruprecht 147). This is a weakness of the limits, not evidence against one of the releases. A later comparison needs a systematic term, fixed in advance.
- **Velocity dispersion.** The difference comes mostly from different member lists and from the DR3 proper-motion errors, which are about 3 times larger (Haffner 14, common members only: 0.78 against 0.65 km/s). Larger DR4 errors (factor 1.05 to 1.3) do not remove it: 2.8 sigma remain in the best case.
- **Close to the Galactic plane** (NGC 2910 b = -1.2, UBC 52 b = +1.5, Haffner 14 b = -2.1 deg). The dust map gives the whole Galactic column: A_V = 5.0 for NGC 2910, where the CMD prefers 0.75 and the literature gives E(B-V) = 0.22 [40]. Masses, A_G and isochrone distances are then unreliable, and another E(B-V) changes the slope by 1 to 2. Use the slopes of such clusters only to compare DR3 with DR4. The app shows a warning (`dust_warning`). The isochrone distance of NGC 2910 in DR4 also failed its limit (7.52).
- **Haffner 14.** The CMD fixes neither age nor A_V: the fit runs to the edge of the age range with 100 % binaries (`f_bin_pegged`, `fit_valid`). The age of 8.6 is a literature value; do not use the absolute masses.
- **UPK 545.** The extinction from the CMD (A_G = 0.204) and from Gaia's GSP-Phot (0.535) disagree by 3.3 sigma; a free fit prefers A_V near 0. The cause is not known. **The age used in these runs, log(age/yr) = 8.91, is probably wrong.** Fifteen published catalogues give 7.4 to 8.1, and the nearest match is 7.91 at 342 pc (Tarricq et al. 2022 [39]), which points to a typing error of one digit. In a test on these data the age 8.2 also fitted better than 8.91 (BIC lower by 32 in DR4 and by 10 in DR3). Repeat the isochrone, the masses and the mass function with an age near 7.9 before you use them.
- **NGC 2910 and Melotte 111.** The fitted A_V sits at the edge of its range (`av_pegged`), and the DR4 isochrone distance of NGC 2910 changes from 1601 to 1244 pc when [M/H] goes from 0 to 0.20. Agreement with the parallax distance is weak evidence there, because the fit starts from the parallax.
- **Melotte 111 and Ruprecht 147.** The DR3 completeness limit of Melotte 111 (G = 10.5) is not plausible, so its slope was compared in the common mass range. Ruprecht 147 was run again with a window of +-60 pc, because the first window let field stars in; its mass function has only one complete bin.

These runs used the isochrones of CMD 3.8 in the EDR3 passbands for both releases, and the code before the corrections listed in `CHANGELOG.md`. They have not been repeated.

**Until a new comparison passes:** use DR3 for the main numbers, run DR4 as a second case (section 9.6), and check both on the same members before you interpret a difference.

---

## 13. Repository layout

```
index.html                      Web page
assets/
  css/styles.css                  Style
  js/app.js                       Page logic, plots, engine for the browser-only mode
  js/release.js                   Gaia DR3 / DR4: release panel, badge, warnings, DR4 settings
  js/panels.js                    Panels that need the Python engine (reliability, likelihood fit, velocities, binaries, dynamics)
  js/plot-tools.js                Plot toolbar, legend spacing, downloads
  js/footer.js                    Footer and citations
  js/tailwind-config.js           Colours and fonts
images/team/                    Team photos
streamlit_app/                  Entry point for Streamlit Cloud, its bridge to the page, its requirements
starnest/                       Python package: the engine of the web app, the batch runs and the single files
  api.py, schemas.py              Web service: routes, private session of each visitor, checks of the input
  gaia_release.py                 Reads DR3 and DR4 files, DR4 corrections, check for cut-off files
  gmm.py                          Quality cuts, membership, distance window, completeness, reliability
  extinction_isochrone.py         Dust, PARSEC isochrone, fit quality, likelihood fit
  ext_law.py                      Colour-dependent Gaia extinction
  parsec_grid.py, build_grid.py   Local isochrone grid: use and download
  stars.py                        Star types, masses, completeness mass, total mass
  kinematics.py                   3-D map, motion vectors, velocities
  binaries.py                     Masses of binaries, total mass
  dynamics.py                     Mass segregation, tidal radius, relaxation time, orbit
  imf.py                          Mass function
  paper_figures.py                Figures for MNRAS and the AAS journals
  cli.py, report.py               Batch runs, summary figures, one-page report
  steps/                          The steps as terminal commands; source of standalone/
standalone/                     The same steps as single files that need nothing else (section 5)
tools/build_standalone.py       Makes standalone/ from starnest/steps/
examples/config.example.yaml    Template for a batch run (section 7.1)
tests/                          Automatic tests (section 14); not needed to run StarNest
.github/workflows/ci.yml        Runs the tests on every push
pyproject.toml                  Package data, dependencies (extras: api, orbit, dust, dev)
requirements.txt                The same dependencies for tools that look for this file
CITATION.cff, .zenodo.json      Citation data for GitHub and Zenodo
CHANGELOG.md, LICENSE, SECURITY.md
```

---

## 14. Tests and style

```
pip install -e ".[api]" pytest ruff
pytest -q                               # offline; tests for galpy are skipped when it is not installed
ruff check .
python tools/build_standalone.py --check
```

GitHub Actions (`.github/workflows/ci.yml`) runs all three on every push. `python tests/browser_check.py` (needs Playwright with Chromium) also clicks through the page with a DR3 and a DR4 file.

What the tests cover, among others: both releases and both families of column names; the DR4 parallax correction and quality cuts; clusters with known members, slope, velocities and masses; the single files give the same numbers as the web app; the figures have the width, letter size, line width and embedded fonts of section 6; every file and section named in this README exists.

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

**Data and models.** Cite the data and model papers of the stages you use (section 17): Gaia [1-5], for DR4 also [25, 26], PARSEC [10-12], the dust map [7-8] and the sources of your cluster parameters. For the clusters of our study these are listed next.

### Where the cluster parameters come from

Every value was compared with the published catalogues collected in the Unified Cluster Catalogue [38]. COCD [20], named as the only source in earlier versions, lists three of the six clusters and explains only the values marked below.

| Cluster | Value | Source |
|---|---|---|
| Haffner 14 | distance 4800 pc, proper motion (-1.82, 1.73) mas/yr, radius 3.7 arcmin | Bisht et al. 2020 [27] |
| Melotte 111 | distance 87 pc | Kharchenko et al. 2005, COCD [20] |
| NGC 2910 | distance 1220 pc, log(age/yr) 8.017 | Almeida et al. 2023 [13] |
| Ruprecht 147 | log(age/yr) 9.3, [Fe/H] 0.16, E(B-V) 0.08 | Gaia Collaboration, Babusiaux et al. 2018 [28] |
| | distance 291 pc | Curtis et al. 2013 [29] |
| | position, radius 1.23 deg | Kharchenko et al. 2005, COCD [20] |
| UBC 52 | position | Castro-Ginard et al. 2019 [30] |
| | distance 2325 pc | Cantat-Gaudin & Anders 2020 [31] (2324 pc) |
| | log(age/yr) 8.8 | Dias et al. 2021 [32] (8.794) |
| UPK 545 | position | Sim et al. 2019 [19] |
| | [Fe/H] 0.121 | Dias et al. 2021 [32] |
| 25 clusters from Gaia DR4 | position, distance, proper motion | Hunt et al. 2026 [33] (CCATS 26.1) |
| | first value of log(age/yr), then fitted to the CMD | Hunt & Reffert 2024 [34] |
| | first value of E(B-V) | median of Hunt & Reffert 2024 [34], Cavallo et al. 2024 [35] and Dias et al. 2021 [32] |
| | [Fe/H] | Fu et al. 2022 [36] (LAMOST) or Dias et al. 2021 [32]; 0 where neither has the cluster |

No source is confirmed yet for the age and [Fe/H] of Haffner 14 (8.6, 0.22), the age of Melotte 111 (750 Myr), the [Fe/H] of NGC 2910 (0.20) and the distance and age of UPK 545 (341 pc, 8.91). Check these before you use them; the age of UPK 545 is discussed in section 12. The centres that the app marks on the sky map are those of Cantat-Gaudin et al. 2020 [37].

### Relation to Almeida et al. (2023)

The binary-aware mass method (`binaries.py`) is **inspired by** Almeida, Monteiro & Dias (2023, MNRAS 525, 2315; [13]) and shares its core idea: a synthetic cluster (10 000 stars, Chabrier IMF, 50 % binaries, companion mass uniform in 0 to M_primary) is matched star by star to the observed stars by the nearest Euclidean distance in (G, BP, RP), repeated many times, with the median as the mass and the standard deviation as the error. **StarNest is not a strict replication.** What differs, as implemented:

| Step | Almeida et al. 2023 | StarNest |
|---|---|---|
| Cluster parameters | Age, distance, extinction and [Fe/H] taken from the Dias et al. 2021 catalogue, updated with Gaia eDR3 | Membership by the GMM of this app; E(B-V) from the IRSA dust map; age and [M/H] from the user (several ages can be compared by BIC, `fit_isochrone_ages`) |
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
20. Kharchenko N. V., Piskunov A. E., Roser S., Schilbach E., Scholz R.-D., 2005, A&A 438, 1163 (COCD, the Catalogue of Open Cluster Data).
21. Cummings J. D., Kalirai J. S., Tremblay P.-E., Ramirez-Ruiz E., Choi J., 2018, ApJ 866, 21 (initial-final mass relation).
22. Bonifacio P., Monai S., Beers T. C., 2000, AJ 120, 2065 (dust in front of a source from the total SFD column, h = 125 pc).
23. Green G. M. et al., 2019, ApJ 887, 93 (Bayestar19 three-dimensional dust map).
24. Alonso-Santiago J. et al., 2021, A&A 656, A149 (Stock 2: reddening, age and [Fe/H] from spectroscopy).
25. Gaia Collaboration, 2026, arXiv:2612.06191 (Gaia DR4: content and properties).
26. Hernandez J. et al., 2026, arXiv:2612.03167 (Gaia DR4: the astrometric solution; parallax bias, proper-motion systematics).
27. Bisht D. et al., 2020, MNRAS 494, 607 (Haffner 14).
28. Gaia Collaboration, Babusiaux C. et al., 2018, A&A 616, A10 (Gaia DR2 Hertzsprung-Russell diagrams; Ruprecht 147 = NGC 6774).
29. Curtis J. L. et al., 2013, AJ 145, 134 (Ruprecht 147).
30. Castro-Ginard A. et al., 2019, A&A 627, A35 (discovery of UBC 52).
31. Cantat-Gaudin T., Anders F., 2020, A&A 633, A99 (distances from Gaia DR2).
32. Dias W. S. et al., 2021, MNRAS 504, 356 (parameters of 1743 clusters from Gaia DR2).
33. Hunt E. L. et al., 2026, arXiv:2612.39517 (CCATS 26.1, cluster catalogue from Gaia DR4; Zenodo 25562149).
34. Hunt E. L., Reffert S., 2023, A&A 673, A114 (the look-up in the app); 2024, A&A 686, A42.
35. Cavallo L. et al., 2024, AJ 167, 12.
36. Fu X. et al., 2022, A&A 668, A4 (LAMOST spectroscopy).
37. Cantat-Gaudin T. et al., 2020, A&A 640, A1 (ages and distances of about 2000 clusters).
38. Perren G. I. et al., 2023, MNRAS 526, 4107 (Unified Cluster Catalogue, https://ucc.ar).
39. Tarricq Y. et al., 2022, A&A 659, A59.
40. Giorgi E. E. et al., 2015, arXiv:1504.01675 (NGC 2910: E(B-V) 0.22 +- 0.01).
41. van Leeuwen F., 2009, A&A 497, 209.
42. Allison R. J. et al., 2009, MNRAS 395, 1449 (mass segregation ratio).
43. Pinfield D. J. et al., 1998, MNRAS 299, 955; general form: King I., 1962, AJ 67, 471 (tidal radius).
44. Bovy J., 2017, MNRAS 468, L63 (Oort constants).
45. Maciejewski G., Niedzielski A., 2007, A&A 467, 1065 (relaxation time as used for open clusters).
46. Bovy J., 2015, ApJS 216, 29 (galpy).
