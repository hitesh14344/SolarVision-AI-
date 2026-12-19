@echo off
REM SolarVision AI – Windows Launcher using QGIS / OSGeo4W or Conda Python
setlocal

set "SCRIPT_DIR=%~dp0"
set "PROJECT_ROOT=%SCRIPT_DIR%.."
set "PYTHONPATH=%PROJECT_ROOT%;%PYTHONPATH%"

if defined CONDA_PREFIX (
    echo [SolarVision AI] Launching via active Conda environment: %CONDA_PREFIX%
    python -m application.main
    goto :eof
)

REM Auto-detect standard QGIS LTR OSGeo4W installations
for %%D in (
    "C:\Program Files\QGIS 3.40"
    "C:\Program Files\QGIS 3.36"
    "C:\Program Files\QGIS 3.34"
    "C:\OSGeo4W"
) do (
    if exist "%%~D\bin\python-qgis-ltr.bat" (
        echo [SolarVision AI] Found QGIS LTR at %%~D
        call "%%~D\bin\python-qgis-ltr.bat" -m application.main
        goto :eof
    )
    if exist "%%~D\bin\python-qgis.bat" (
        echo [SolarVision AI] Found QGIS at %%~D
        call "%%~D\bin\python-qgis.bat" -m application.main
        goto :eof
    )
)

echo [SolarVision AI] QGIS launcher not found in default paths; falling back to system python...
python -m application.main
endlocal
