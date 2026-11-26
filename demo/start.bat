@echo off
rem Windows: double-click this file (needs Python 3.10+ from python.org).
cd /d "%~dp0"
if not exist .venv (
  echo First run: installing ^(a few minutes, needs internet^)...
  py -3 -m venv .venv || python -m venv .venv
  .venv\Scripts\python -m pip install --quiet --upgrade pip
  .venv\Scripts\python -m pip install --quiet -r requirements.txt
)
start "" http://localhost:8765
.venv\Scripts\python app.py
pause
