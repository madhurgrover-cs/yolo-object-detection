@echo off
cd /d "%~dp0"
title YOLO Object Detection

if exist ".venv\ready.txt" goto start

set "PY="
py -3 --version >nul 2>&1 && set "PY=py -3"
if not defined PY python --version >nul 2>&1 && set "PY=python"
if not defined PY (
  echo Python was not found. Install it from https://www.python.org/downloads/ and run this again.
  pause
  exit /b 1
)

echo First run: installing. This can take several minutes...
%PY% -m venv .venv || goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
echo ok> ".venv\ready.txt"

:start
echo Starting. The app opens in your browser. Keep this window open while you use it.
".venv\Scripts\python.exe" app.py --open
pause
exit /b

:failed
echo Setup failed. Check your internet connection and run this again.
pause
exit /b 1
