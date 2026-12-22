@echo off
REM Rapport journalier Script Unders NHL a 18h (scan + Telegram)
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
python nhl_script_unders_alert.py --report --slot 18 >> logs\script_unders_report_%date:~-4,4%%date:~-7,2%%date:~-10,2%.log 2>&1
