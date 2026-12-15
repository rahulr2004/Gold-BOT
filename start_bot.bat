@echo off
rem Starts the Gold Forex Trading Bot in the background (no window). Safe to run twice - only one copy ever runs.
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" "scripts\supervisor.py"
echo Gold Forex Trading Bot is starting in the background (about 30 seconds).
echo Open http://localhost:8000   - stop it with stop_bot.bat
timeout /t 5 >nul
