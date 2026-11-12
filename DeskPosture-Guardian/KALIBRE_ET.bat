@echo off
chcp 65001 > nul
cd /d "%~dp0"
title DeskPosture Guardian - Hızlı Kalibrasyon
echo ======================================================
echo 🎯 DeskPosture Guardian: 3 Saniyelik Kişisel Kalibrasyon
echo ======================================================
echo.
python calibrate.py
echo.
echo Kalibrasyon bitti! Şimdi canlı takibi yeniden başlatabilirsiniz.
pause
