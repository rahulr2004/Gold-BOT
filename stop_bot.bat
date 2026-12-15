@echo off
rem Stops the Gold Forex Trading Bot (the hidden supervisor and the bot it runs).
cd /d "%~dp0"
if exist data\supervisor.pid (
  for /f %%P in (data\supervisor.pid) do taskkill /PID %%P /T /F >nul 2>&1
  del data\supervisor.pid >nul 2>&1
)
if exist data\bot.pid (
  for /f %%P in (data\bot.pid) do taskkill /PID %%P /T /F >nul 2>&1
  del data\bot.pid >nul 2>&1
)
echo [%date% %time%] bot stopped with stop_bot.bat >> data\bot.log
echo Gold Forex Trading Bot stopped. Start it again with start_bot.bat (or restart the PC).
timeout /t 5 >nul
