@echo off
rem Gold Forex Trading Bot - automatic start (launched minimized from the Windows Startup folder).
rem Keeps the bot running: if it stops or crashes it is restarted after 30 seconds.
rem Log file: data\bot.log    To stop the bot: close this window.
title Gold Forex Trading Bot (auto-start)
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
if not exist data mkdir data

rem give Windows, Wi-Fi and Tailscale time to come up after login
timeout /t 20 /nobreak >nul

:loop
rem keep the log small: roll over at 5 MB
if exist data\bot.log for %%A in (data\bot.log) do if %%~zA GTR 5000000 move /y data\bot.log data\bot.old.log >nul
echo [%date% %time%] starting bot >> data\bot.log
.venv\Scripts\python.exe run.py >> data\bot.log 2>&1
if %errorlevel%==3 (
  echo [%date% %time%] already running - checking again in 5 minutes >> data\bot.log
  timeout /t 300 /nobreak >nul
  goto loop
)
echo [%date% %time%] bot stopped (code %errorlevel%) - restarting in 30 seconds >> data\bot.log
timeout /t 30 /nobreak >nul
goto loop
