@echo off
set STARNEST_MAX_UPLOAD_MB=500
REM Phase 6 RE-RUN (after the 2026-12-22 Ruprecht147 window correction 240 -> 60 pc). Run from the StarNest root:  phase6_kit\RERUN_PHASE6.bat
REM Skips clip/pass1/halfwidth (their outputs are reused). Archives the first run (never deletes it), regenerates the config, re-runs all 12 runs, compares.
setlocal
if not exist phase6\out\summary.csv goto :nofirst
if exist phase6\archive_run1 goto :already
mkdir phase6\archive_run1
move phase6\out phase6\archive_run1\out >nul || goto :fail
for %%F in (phase6_runs.csv phase6_pairs.csv phase6_verdicts.csv phase6_imf_gate.csv phase6_zpt_check.csv) do if exist %%F copy %%F phase6\archive_run1\ >nul
:already
python phase6_kit\phase6_prepare.py --stage config || goto :fail
python -m starnest run phase6\config.phase6.yaml
REM "partial" runs return non-zero: a result, not a crash.
if not exist phase6\out\summary.csv goto :fail
python phase6_kit\phase6_compare.py phase6\out || goto :fail
python phase6_kit\phase6_imf_gate.py phase6\out || goto :fail
python phase6_kit\phase6_zpt_check.py phase6\out phase6\data_common || goto :fail
echo.
echo Done. Send back: phase6\out\summary.csv, phase6\out\run_manifest.json, phase6\out\Ruprecht147__DR3\result.json, phase6\out\Ruprecht147__DR4\result.json, phase6_runs.csv, phase6_pairs.csv, phase6_verdicts.csv, phase6_imf_gate.csv, phase6_zpt_check.csv and the terminal output.
goto :eof
:nofirst
echo phase6\out\summary.csv not found: nothing to archive and nothing to re-run. Run RUN_PHASE6.bat first.
exit /b 1
:fail
echo.
echo STEP FAILED - fix it before continuing. Nothing after this point was run.
exit /b 1
