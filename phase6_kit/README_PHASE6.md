# StarNest Phase 6 kit: DR3 vs DR4 on six clusters (config-driven, N clusters)

Run everything from the StarNest root (the folder holding `starnest/`). Windows: `phase6_kit\RUN_PHASE6.bat`.

## What you must provide (the only manual step)
Raw exports of each cluster for BOTH releases, from the SAME Colab notebook, into `data/`:

| file | how |
|---|---|
| `<Cluster>_gaiadr4_raw.csv` | notebook as is (`gaiadr4.gaia_source`) |
| `<Cluster>_gaiadr3_raw.csv` | same notebook, `GAIA_TABLE='gaiadr3.gaia_source'`, suffix `_gaiadr3_raw.csv`, **same cone centre and radius** |

* Same cone = same RA, Dec, radius. UPK 545: r = 25 arcmin for both releases (the 6 arcmin cone is too small).
* No row limit. A file whose row count equals a typical cap (1000, 2000, ..., 50000, ...) is **refused** (truncated export).
* Zips are fine; unzip into `data/`. If your upload is refused for size, send one zip per cluster.
* Cluster names in `clusters.phase6.yaml` must match the file prefixes. To add a cluster, add one row to that table; no code changes.
* Optional but better: give the typed cone as `cone_dr3` / `cone_dr4` in the table. Otherwise it is estimated from the stars (exact to <0.01 arcmin on UBC 52 and Haffner 14).

## Workflow
1. `python phase6_kit/phase6_prepare.py --stage clip`   (clips both files to the largest common circle; writes `phase6/clip_report.csv`; READ IT)
2. Only for clusters with `half_width: null` (NGC 2910): `--stage pass1`, run the printed CLI command, then `--stage halfwidth`.
3. `python phase6_kit/phase6_prepare.py --stage config`  (writes `phase6/config.phase6.yaml`: `<Cluster>__DR3` and `<Cluster>__DR4` runs)
4. `python -m starnest run phase6/config.phase6.yaml`   (needs `data/parsec_grid.parquet`; one pass, all clusters; a failed cluster does not stop the others)
5. `python phase6_kit/phase6_compare.py phase6/out`    (writes `phase6_runs.csv`, `phase6_pairs.csv`, `phase6_verdicts.csv`; prints the gate)

## Design decisions (fixed before any Phase 6 number was seen)
* Only the release differs between the two runs of a cluster: same sky circle, same half-width, same logAge, same [M/H].
* Isochrone passbands: `photsys: gaiaEDR3` for BOTH releases (CMD had no DR4 passbands when the gate was registered). The app itself now uses `gaiaDR4` for DR4 files, so a `phase6/config.phase6.yaml` written before December 2026 has no `photsys` line and would run DR4 with the DR4 passbands: regenerate it with `--stage config`. A run with `photsys: auto` is a separate, exploratory comparison.
* Extinction: `ext_law: fixed` (constant ratios) and `dust_distance_corr: false` (total SFD column) for BOTH releases, as registered. The app itself now uses colour-dependent ratios and the average of the star-by-star IRSA values (`ebv_mode: irsa_table`); the kit keeps the single query at the cluster centre (`ebv_mode: center`). Not everything can be pinned from the config: the likelihood fit of `d_iso` has changed since registration (faint limit, white dwarfs and M_G > 8 left out, the unscaled SFD column is a ceiling and no longer a preferred value), and so have the masses. A re-run therefore does not reproduce the registered `d_iso`, sigma or slope numbers exactly; the published verdicts stay as they are.
* DR4 uses its default preset (RUWE < 1.4, Nper > 19, unreliable astrometry dropped) and the per-star `tentative_parallax_bias`. DR3 uses the DR3 preset and the global zero-point `dr3_plx_zp_mas` = -0.017 mas (a single global value; the full Lindegren et al. 2021 correction needs columns the VizieR export lacks). **For distant clusters this matters:** 0.017 mas is 8 % of the parallax of Haffner 14. The comparison prints d_plx for DR3 both with and without it.
* Half-width: the frozen CMD-independent rule (3 robust sigma of the pass-1 member parallaxes, or 3x the median parallax error if larger; farthest edge from the literature distance; rounded up to 10 pc). Literature distance is the window centre only, never fitted.
* [M/H] = 0.0 is an ASSUMPTION for every cluster except Haffner 14 (0.22). The clip report flags it; confirm each value.

## Gate and criteria (pre-registered; do not edit after looking)
| check | limit |
|---|---|
| **GATE**: d_plx DR3 (zero-point corrected) vs DR4 (bias corrected), pull | 1.0 |
| sigma_1D, Gamma DR3 vs DR4, pull (Gamma pegged at an IMF bound is reported invalid, not pass) | 1.0 |
| d_iso vs d_plx inside each release, pull | 2.0 |
| informational only: member overlap (>= 0.5), K, G_lim differences, d_plx pull with a systematic floor | never decides the gate |

Errors are bootstrap (sampling) errors of the members. They exclude systematics, so the gate is strict: a failure means the difference is larger than sampling noise, which can be a real DR3-to-DR4 systematic. Report failures; do not loosen the limit.

## Exploratory [M/H] re-run (not a re-score)
The gate run assumed [M/H] = 0.0 for five clusters. `phase6_kit\RUN_MH_RERUN.bat` re-runs only the [M/H]-dependent steps (gmm, cmd, imf, binaries, isofit) with the Notion CLUSTER INFO TABLE values (see `MH_NOTION` in `phase6_mh_rerun.py`; Melotte 111 uses the Fe/H cell and UBC 52 a value derived from Z, both labelled) into `phase6/out_mh`, then writes `phase6_mh_rerun.csv` and `phase6_mh_rerun_pairs.csv` (gate run vs [M/H] run, `members_unchanged` check). It never touches `phase6/out` and never evaluates a limit: the pre-registered verdicts stay as run.

## Caveats you should know
* Member overlap matches on `source_id`. Gaia can renumber a source between releases, so low overlap is partly a cross-match limit.
* The GSP-Phot A_G check on UPK 545 failed in Phase 3 (pull -3.3); it is unresolved and does not enter this gate.
* Nothing here is science until the data are fresh same-cone exports.
