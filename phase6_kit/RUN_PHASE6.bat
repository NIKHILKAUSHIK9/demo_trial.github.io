@echo off
set STARNEST_MAX_UPLOAD_MB=500
REM Phase 6 runner. Run from the StarNest root:  phase6_kit\RUN_PHASE6.bat
REM Stops at the first failing step so a half-finished run is never compared.
setlocal
python phase6_kit\phase6_prepare.py --stage clip || goto :fail
echo.
echo READ phase6\clip_report.csv now (status, note columns). Press any key to continue, Ctrl+C to stop.
pause >nul
if exist phase6\config.pass1.yaml del phase6\config.pass1.yaml
python phase6_kit\phase6_prepare.py --stage pass1 || goto :fail
if exist phase6\config.pass1.yaml (
  python -m starnest run phase6\config.pass1.yaml || goto :fail
  python phase6_kit\phase6_prepare.py --stage halfwidth || goto :fail
)
python phase6_kit\phase6_prepare.py --stage config || goto :fail
python -m starnest run phase6\config.phase6.yaml
REM a cluster whose step fails (for example IMF) is a "partial" run and makes the command return non-zero; that is a result, not a crash.
if not exist phase6\out\summary.csv goto :fail
python phase6_kit\phase6_compare.py phase6\out || goto :fail
python phase6_kit\phase6_imf_gate.py phase6\out || goto :fail
python phase6_kit\phase6_zpt_check.py phase6\out phase6\data_common || goto :fail
echo.
echo Done. Send back: phase6\clip_report.csv, phase6\halfwidths.resolved.csv, phase6\out\summary.csv, phase6\out\run_manifest.json, phase6_runs.csv, phase6_pairs.csv, phase6_verdicts.csv, phase6_imf_gate.csv
goto :eof
:fail
echo.
echo STEP FAILED - fix it before continuing. Nothing after this point was run.
exit /b 1
