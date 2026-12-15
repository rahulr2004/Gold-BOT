@echo off
title Gold Forex Trading Bot
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  python -m venv --system-site-packages .venv
  .venv\Scripts\python.exe -m pip install -r requirements.txt
)
if not exist "models\meta_model.joblib" (
  echo No trained model found - running research first ^(takes several minutes^)...
  .venv\Scripts\python.exe scripts\run_research.py
)
start "" http://127.0.0.1:8000
.venv\Scripts\python.exe run.py
pause
