@echo off
rem SONATLAS: every Windows check in one go (devices, features, long songs, tests). Writes one zip here.
rem Nothing is uploaded or downloaded. Settings, projects and the installed program are not changed.
rem Options: --quick (about 10 min)  --full (about 3 hours, 6 GB free)  --no-tests  --no-play  --device cpu|cuda  --note TEXT
rem Keep this file ASCII-only (see scripts\messages\README.txt).
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "VENV_PY=.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    type "scripts\messages\no_venv_for_separation.txt"
    pause
    exit /b 1
)
"%VENV_PY%" scripts\windows_all.py %*
pause
exit /b 0
