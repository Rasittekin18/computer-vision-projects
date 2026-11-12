@echo off
chcp 65001 > nul
cd /d "%~dp0"
title DeskPosture Guardian - Canlı Takip Modu
echo ======================================================
echo 🪑 DeskPosture & Focus Guardian: Canlı Kamera Takibi
echo ======================================================
echo Kamera açılıyor, lütfen bekleyin...
echo Çıkmak için kamera penceresindeyken 'Q' tuşuna basın.
echo.
python main.py --live
pause
