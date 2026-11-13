@echo off
chcp 65001 > nul
cd /d "%~dp0"
title DeskPosture Guardian - Sistem Tepsisi
where pythonw >nul 2>nul
if %errorlevel%==0 (
    start "" pythonw main.py --tray
) else (
    python main.py --tray
)
