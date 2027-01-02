# Changelog

Section numbers refer to `README.md`. The numbers of earlier 2.2.0 test builds are not comparable with this version: see "Corrected".

## 2.2.0

Gaia DR4, a calculated distance window, journal figures and single-file codes. **DR4 results are experimental:** the comparison with DR3 did not meet its limits (section 12).

### Added

**Gaia DR4**
- DR3 and DR4 files are recognised from their columns (`gaia_release.py`). DR4: parallax bias of each star subtracted, own quality cuts (RUWE < 1.4, Nper > 19), flagged stars dropped, stars without a quality solution kept and marked `unvetted`, magnitude errors from the flux errors, epoch J2017.5. DR3 files are treated as before.
- Isochrones in the DR4 passbands from CMD 3.9 (`photsys`: `auto`, `gaiaEDR3`, `gaiaDR4`). The EDR3 tables of CMD 3.9 and 3.8 are identical.
- Checks for cut-off files, a release panel on the Membership tab, and options for tests (`quality_preset: dr3`, `phot_offset: dr3_equivalent`, `plx_correction`).

**Analysis**
- Half width of the distance window calculated from the file: 5 sigma of the member parallaxes (`half_width_mode: auto`). A warning appears when the window cuts the cluster.
- E(B-V) from IRSA for every member; the average is the start value and can be changed with an instant redraw of the isochrone.
- Colour-dependent Gaia extinction (`ext_law.py`); `ext_law: fixed` brings the constants back.
- Optional scaling of the dust value to the cluster distance (`dust_distance_corr`).
- Warnings in the results: `dust_warning`, `limit_warning`, `f_bin_pegged`, `fit_valid`, `av_pegged`.

**Ways to use it**
- Every processing step as one file that runs alone in a terminal (`standalone/`, section 5).
- Figures for MNRAS, ApJ and AJ as PDF, EPS, TIFF or PNG from every plot, batch run and single file (section 6).
- Web app: download icon on every plot, all tabs usable on a phone, results and typed values come back after a refresh, **Start over** button.

### Changed
- Web app: the distance box starts empty and is required. It used to hold the distance of one cluster.
- Masses are read from the isochrone branch closest in colour, so giants, turn-off and pre-main-sequence stars are no longer mixed.
- Star types, masses and total mass are in `stars.py`, shared by web app, batch and single files. `starnest.api` still offers the old names.
- The label `Pre-Main Sequence` is not used above log(age/yr) = 8.7.
- The plot toolbar is one row that does not cover the legend; control panels have no sideways scroll bar; dropdown lists and panel buttons are readable; members and field stars have one colour each.
- README rewritten, with a guide to DR3 and DR4 (section 9).
- `pyproject.toml`: licence in the form that setuptools requires from February 2027.

### Corrected
These corrections change results against version 1.0.0 and earlier 2.2.0 builds.

- **Membership** does not depend on the row order of the file any more. Each start of the fit is judged on its own, and three starts are placed on the densest groups. UPK 66 gave 69 or 481 members for the same stars.
- **Completeness limit** takes counting errors into account (`COMPLETE_NSIG` = 2) and checks every magnitude bin. One sparse bright bin could end the search; UBC 290 gave Gamma = +0.39 instead of -1.15.
- **Extinction**: constant ratios were wrong by up to 0.2 mag in G per magnitude of A_V. Bayestar19 values were converted twice.
- **Likelihood fit**: models the faint limit of the sample; the total dust column is an upper limit, not a preferred value; red dwarfs (M_G > 8), white dwarfs and unreliable colours are left out.
- **Total mass**: uses the completeness limit of the mass function, also when you change it; the unseen part is flatter below 0.5 Msun and counts no star twice; one consistent initial-final mass relation.
- **Velocities and dynamics**: complete perspective correction, exact on wide fields (the first-order formula left up to 0.4 km/s at the edge of Melotte 111); positions projected exactly on the sky (2 % for Melotte 111, 11 % at declination 85 deg); projected radius used once in the virial check; 3-D velocity in the relaxation time; fields across RA = 0 handled, also on the sky map.
- **Orbit and tail check**: the direction of the orbit was the one 50 Myr in the future (82 deg off in the case of UPK 545), and the line of sight was read from positions already centred on the cluster. **Earlier tail verdicts are not valid.** When the orbit runs along the line of sight the page now says that the check cannot decide.
- **Parallax zero-point**: the value typed in the membership step is used by all later steps. Before, the isochrone kept its own 0.0, which is 8 % in distance at 4.8 kpc for -0.017 mas.
- **Two files in one session**: total mass, velocity dispersion and age of one file were used for another file; a file uploaded again under the same name with new content kept the old results.
- **Own CSV files**: a missing column is named in a message instead of "Internal Server Error"; a plain table of masses (`MC_Mass` or `Mass`) is enough for the mass function.
- **Cluster parameters** are credited to the works they come from (section 16). COCD was named as the only source, but lists three of the six clusters. The centres marked on the sky map come from one catalogue; Haffner 14 and UBC 7 were wrong, and file names with an underscore were not recognised.
- **Home page**: it said that age and metallicity are fitted (you type them), named a cut on astrometric excess noise that the membership step does not make, and a Galactocentric frame (the map is centred on the Sun or the cluster).
- **Hunt & Reffert look-up**: reads the table of clusters, not the one of member stars, and accepts names such as `UPK_545`.
- **DR4 tables saved by StarNest** (`gaia_file.py`, member CSV) were read back as DR3 and got the DR3 cuts: 132 instead of 144 members for UPK 185. They are read as DR4 now, and the parallax correction is not applied twice.
- **Files and server**: a CSV that starts with `#` was read as empty; blank cells counted as 0 in the browser engine; results of an earlier member list stayed on the page; NumPy 1.x crash; ages outside the PARSEC range were accepted.
- **Isochrone tab**: "Apply Extinction & Fetch PARSEC" works on the first click. The isochrone line ends at the helium flash instead of jumping to the red clump.
- **Mass function plot**: points of incomplete bins were invisible.

### Known issues
- The numbers in section 12 were made before these corrections and have not been repeated.
- Distances agree less well between DR3 and DR4 than their statistical errors (Haffner 14, NGC 2910, Ruprecht 147); velocity dispersions differ in four of six clusters.
- Masses and slopes of clusters at |b| < 5 deg depend on the dust value.
- **UPK 545: the age used so far, log(age/yr) = 8.91, is probably a typing error for 7.91.** Fifteen catalogues give 7.4 to 8.1. Its isochrone, masses and mass function have to be repeated (section 12).
- UPK 545: the extinction from the CMD and from GSP-Phot disagree. Haffner 14: age and A_V are not constrained by the CMD.
- NGC 2910: the isochrone distance in DR4 depends on [M/H] (1601 pc at 0.0, 1244 pc at 0.20).

## 1.1.0

Tagged from an earlier state of the repository; its changes were not recorded.

## 1.0.0

First release (Gaia DR3).
