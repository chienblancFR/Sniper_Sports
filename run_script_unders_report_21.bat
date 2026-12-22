@echo off
REM Rapport Script Unders NHL a 21h : meme tableau + ecarts vs 18h
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
python nhl_script_unders_alert.py --report --slot 21 >> logs\script_unders_report21_%date:~-4,4%%date:~-7,2%%date:~-10,2%.log 2>&1
