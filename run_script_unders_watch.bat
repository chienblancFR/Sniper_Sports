@echo off
REM Surveillance Script Unders : toutes les 5 min, seulement si les deux gardiens sont Confirmed
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
python nhl_script_unders_alert.py --watch >> logs\script_unders_watch_%date:~-4,4%%date:~-7,2%%date:~-10,2%.log 2>&1
