@echo off
REM Scan quotidien Script Unders NHL (MAJ priors + cote min ce soir + Telegram)
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
python nhl_script_unders_alert.py >> logs\script_unders_%date:~-4,4%%date:~-7,2%%date:~-10,2%.log 2>&1
