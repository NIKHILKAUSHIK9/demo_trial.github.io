# Changelog

## 2.2.0 (2026-12)

### Corrected before release (these change results against v1.0.0 and earlier 2.2.0 builds)
- Perspective correction includes the projection (tan Dec) term; dispersion components can no longer swap labels; virial check uses the projected half-number radius once.
- Likelihood isochrone fit models the faint magnitude limit of the sample (`MAG_LIMIT`).
- Unseen mass flattens below 0.5 Msun (Kroupa) and no longer double counts observed stars; IFMR uses one consistent (PARSEC-based) set; relaxation time uses the 3-D velocity (`SIGMA_3D_FACTOR`).
- Unmatched stars are not reported as binaries; white dwarf / giant masses are flagged `approx`; only bins fully above the completeness limit are fitted.
- Parallax zero-point applied to velocities, dynamics and 3-D positions; stale results cleared when members or masses change; RA = 0/360 handled.
- Fixed: CSV starting with `#` read as empty, NumPy 1.x crash, blank cells read as 0 in the browser engine, browser engine CMD request (address, and fields sent in the POST body), out-of-range logAge accepted.
- Reddening self-check range widened to 0.55-1.10 in G (CMD gives 1.01 at logAge 6.8, which was reported as an error); `fetch_isochrone_grid` sends the POST body.
- **Colour-dependent extinction (`ext_law.py`).** Stars, likelihood fit, masses, binaries and the completeness mass now use the same star-by-star Gaia extinction as the CMD isochrone. The constants 0.789 / 1.002 / 0.589 were wrong by up to 0.2 mag in G per magnitude of A_V. `ext_law: fixed` brings them back.
- **E(B-V) star by star from IRSA** (`ebv_mode: irsa_table`, the new default). The filtered member table is uploaded to the IRSA dust service; the returned columns are added to the member CSV (`/api/download-irsa`), their average is the start value, and the user can change it (`ebv_override`, box and slider) with an instant redraw of the isochrone. Works for DR3 and DR4 files. The Phase 6 kit stays on `center`.
- Optional: SFD value scaled to the cluster distance (`1 - exp(-d |sin b| / 125 pc)`, `dust_distance_corr`), off by default: it is close to the CMD for NGC 2910 but far too low for Ruprecht 147 and Stock 2.
- Likelihood fit: the total SFD column is a ceiling, not a preferred value (a distance-scaled value is a wide prior); stars with unreliable BP/RP colours, white dwarfs and red dwarfs (M_G > 8, where PARSEC is too blue) are left out; the distance prior includes a parallax systematic. Bayestar19 values were converted twice (0.884 with 2.742); now 0.996 with 2.742.
- Masses are read from the isochrone branch closest in colour (turn-off, pre-main-sequence and giant stars were mixed or got a crude mass-luminosity value); observed giants are counted in the cluster mass.
- The completeness limit also requires each magnitude bin on its own to be complete; the cumulative curve alone accepted bins with 14 to 23 % of the stars left and biased Gamma by +0.04 to +0.16 in simulations.
- **Completeness limit: counting errors in both checks (`COMPLETE_NSIG` = 2).** One sparse bright bin (7 of 10 stars kept) could end the search at once; the slope then fell back to 0.2 Msun. UBC 290 gave Gamma = +0.39 +- 0.03 instead of -1.15 +- 0.11. Slopes from earlier 2.2.0 builds where the page shows `(default)` or an unusually bright `G_lim` must be re-run.
- **Total mass uses the limit of the mass function.** `/api/compute-binaries` ignored a limit set by the user (slider or `fit_min_logM`), so `M_T`, the tidal radius and the relaxation time did not follow it. It now takes `fit_min_logM`, or the value last set in `/api/compute-imf`; changing the limit later refreshes `M_T`.
- **Membership no longer depends on the row order or on lucky starts.** Each EM start is judged on its own (one collapsed start used to discard the whole K), three starts are placed on the densest clumps (`N_DENSE_STARTS`), and the stars are sorted before the fit. UPK 66 gave 69 or 481 members for the same stars. Python and browser engine; `optimizer: colab` is unchanged.
- `limit_warning` in the `/api/compute-imf` reply and on the IMF page: the limit is not measured, or lies far below the lowest fitted mass.
- The isochrone line is cut at the helium flash; stars are no longer compared with a line that no star follows.
- Web app, distance: the distance box starts empty and is required (it used to hold 341 pc, the value of one cluster, and gave other clusters a wrong member list without a word). `gmm.window_check` warns when the window cuts the cluster and suggests one that holds it; a new file clears the distance of the file before.
- **Half width calculated from the file** (`gmm.auto_half_width`, `half_width_mode: auto`, web page: empty box). It used to start at 195.5 pc, the value of UPK 545. The window now reaches 5 sigma of the member parallaxes. Tested with fake clusters of known members in 25 real DR4 fields: narrower windows lose faint members first and make the mass function too flat (Gamma +0.05 at 3 sigma, +0.21 at 2 sigma, +0.61 at 1 sigma, relative to 5). On the 25 real clusters with the full parallax range it found the cluster every time, also when the typed distance was 10 % off. The defaults of the Python function, the command line and the API are unchanged. `tests/test_auto_half_width.py`.
- Window check: chance matches of field stars are subtracted (a rich field could raise a false alarm); it also reports a cluster found far from the typed distance, and "members" that are not one compact group. "Only N stars in distance window" now also says where the stars of the file lie.
- **Figures for MNRAS and the AAS journals (ApJ, AJ)** (`paper_figures.py`, `POST /api/paper-figure`). The download menu of every plot offers the journal, one column or page width, and PDF, EPS, TIFF or PNG: printed size, 8 pt letters, embedded fonts, tick marks on all sides, no title, colour-blind-safe colours with a different symbol or line style for every group. Batch runs: `paper_figures:` in the config.
- **Every processing step as a single file** (`standalone/`, generated from `starnest/steps/` by `tools/build_standalone.py`). Copy one file, run it in a terminal, get the results as text, CSV and figures; no web page and no installation of StarNest. `python -m starnest.steps.<name>` runs the same steps from the package. Same numbers as the web app (`tests/test_standalone.py`).
- Star types, masses, completeness mass and total mass moved from `api.py` to `stars.py`, so that app, batch and single files share them; `starnest.api` still exports the old names. New `extinction_isochrone.read_isochrone()` reads a CMD table or a CSV.
- README rewritten: quick start, guide to every tab, single codes, journal figures; the parameter reference is unchanged.
- **Web app, plots can be downloaded.** Each plot (sky map, proper motions, parallaxes, CMDs, isochrone fit, 3-D, vectors, mass function, completeness, reliability, mass segregation, orbit) has a download icon in its toolbar: PNG on white, PNG on dark, or SVG on white. It replaces the camera icon, whose picture had light text on no background. `assets/js/plot-tools.js`, `tests/test_plot_tools.py`.
- Web app, plot toolbar: the icons stood in a column over the legend (the CSS reset turned them into blocks). They are in one row now, and title and legend have their own space at every width; a long legend goes below the plot, which makes the isochrone CMD almost twice as wide.
- Web app, control panels of Membership and Isochrone: no sideways scroll bar. The hidden help bubbles made the panels wider than their box; the bubbles are now fixed to the window and no longer cut at the panel edge.
- Web app, mass function: the point of an incomplete bin was drawn in a transparent colour; only its error bar could be seen. Axis titles with Greek letters in two panel plots showed their HTML code.
- Web app, home page: the abstract describes the current version (Gaia DR3 and DR4, calculated distance window, downloads, extended sample).
- Web app, wording: badge and text name the cluster rule and the choice of K that the run really used (they always said "smallest det").
- Web app, colours: one colour for members and one for non-members on all membership plots; red now only means red giant.
- Web app, phones: all five tabs are on the screen (three were outside it).
- Web app, refresh: typed values, open tab, member list and main plots come back (`GET /api/session`); "Start over" clears them. `tests/test_first_fixes.py` covers these five points.
- Web app, Isochrone page: "Apply Extinction & Fetch PARSEC" works on the first click. Leaving a box by clicking the button started an automatic refresh that disabled the button before the click counted, on slow servers every time.
- Web app: the option lists of the dropdowns are dark with white text (the browser drew them white on white, so only the option under the pointer could be read), and the buttons inside the panels (Check reliability, Fit, Compute) have the same colour, white label and height as the main buttons instead of a faded grey label. `tests/test_ui_contrast.py` checks both.
- `Pre-Main Sequence` label not used above logAge 8.7. README: the SFD mean covers a 5-arcmin radius, not a few degrees.
- Results in README section 12 were produced BEFORE these changes and have not been re-run.

Gaia DR4 input path added. **The Phase 6 DR3-against-DR4 validation gate did not pass; DR4 support is experimental.** See README section 7.

### Added
- `starnest/gaia_release.py`: release adapter. DR4 per-star parallax bias subtracted, DR4 quality preset (RUWE < 1.4, Nper > 19, unreliable rows dropped, unvetted rows kept for membership but excluded from velocity fits), DR3 preset unchanged.
- **CMD 3.9 and Gaia DR4 passbands.** Isochrones now come from CMD 3.9 (was 3.8). DR4 files are compared with isochrones in the DR4 passbands (`photsys: gaiaDR4`), DR3 files with EDR3 = DR3 as before; `photsys` (`auto` / `gaiaEDR3` / `gaiaDR4`) is available in the API, the batch config, the Isochrone tab and `build_grid --photsys`. The system named in the CMD reply is checked, and it is part of the file name, provenance header, `meta.photsys` and `summary.csv`. EDR3 isochrones of CMD 3.9 are identical to those of 3.8.
- `dust_warning` field (`/api/compute-cmd` `meta`, `/api/fit-isochrone-likelihood`): SFD dust used at |b| < 5 deg.
- `f_bin_pegged` and `fit_valid` fields in `/api/fit-isochrone-likelihood`: binary fraction at its bound.
- `av_pegged` field in `/api/fit-isochrone-likelihood` (`lower` / `upper` / null, tolerance `AV_PEG_TOL` = 0.01 mag): the fitted A_V sits on its bound (`AV_BOUNDS` = 0..5), so the bound or the dust prior, not the CMD, set A_V and the isochrone distance. Flag only; the fit is unchanged. `phase6_compare.py` prints an informational row for it.
- `phase6_kit/phase6_mh_rerun.py` (+ `RUN_MH_RERUN.bat`): exploratory re-run of the [M/H]-dependent steps with the literature [M/H] values; never re-scores the gate.
- `phase4_kit/` and `phase6_kit/`: pre-registered DR3-against-DR4 comparison scripts and diagnostics (informational ones are labelled).
- `SECURITY.md` (private vulnerability reporting, scope and documented design limits) and a cleaned repository tree (generated caches removed from the release).
- Wider IMF slope search bounds (v1.0.0 pegged flat samples such as Haffner 14).

### Known issues
- Phase 6 gate failed for Haffner 14, NGC 2910 and Ruprecht 147 (distance), and for velocity dispersion in four clusters; the distance gate is too strict for clusters with small statistical error (a future release: pre-register a systematic floor).
- Absolute masses and slopes at |b| < 5 deg depend on the dust map (see `dust_warning`).
- UPK 545: CMD extinction disagrees with GSP-Phot (unresolved).
- Haffner 14: CMD age and A_V unconstrained.
- Isochrone distances are bound-limited in places: NGC 2910 A_V sits on the upper bound (5.0) in both releases, and Melotte 111 on the lower bound (0.0) when [M/H] = 0.119. Agreement of d_iso with d_plx there is weak evidence (the distance-modulus prior is tied to the parallax).
- d_iso of NGC 2910 DR4 depends on the assumed [M/H] (1601 pc at 0.0, 1244 pc at 0.20): the fit has more than one basin in A_V.

## 1.1.0
Tagged from an earlier repository state; its changes are not itemised in this file.

## 1.0.0
Initial release (Gaia DR3).
