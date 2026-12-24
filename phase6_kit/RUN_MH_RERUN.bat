@echo off
set STARNEST_MAX_UPLOAD_MB=500
REM EXPLORATORY [M/H] re-run (Notion values). Needs phase6\config.phase6.yaml and phase6\out from the gate run; writes ONLY to phase6\out_mh and phase6_mh_rerun*.csv.
REM Run from the StarNest root:  phase6_kit\RUN_MH_RERUN.bat   (needs network for the isochrone server)
setlocal
python phase6_kit\phase6_mh_rerun.py --stage config || goto :fail
python -m starnest run phase6\config.mh_rerun.yaml
REM a cluster whose step fails is a "partial" run and returns non-zero; that is a result, not a crash.
if not exist phase6\out_mh\summary.csv goto :fail
python phase6_kit\phase6_mh_rerun.py --stage summary || goto :fail
echo.
echo Done. Send back: the printed tables, phase6_mh_rerun.csv, phase6_mh_rerun_pairs.csv, phase6\out_mh\summary.csv
goto :eof
:fail
echo.
echo STEP FAILED - nothing after this point was run.
exit /b 1
