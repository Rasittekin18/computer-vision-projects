@echo off
chcp 65001 > nul
cd /d "%~dp0"
title DeskPosture Guardian - Ergonomi Paneli
echo ======================================================
echo 🪑 DeskPosture Guardian: Streamlit Ergonomi Paneli
echo ======================================================
echo Tarayıcınız açılıyor, lütfen bekleyin...
echo.
python main.py --dashboard
pause
