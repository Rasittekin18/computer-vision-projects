@echo off
chcp 65001 > nul
cd /d "%~dp0"
title DeskPosture Guardian - Sistem Tepsisi
echo ======================================================
echo 🪑 DeskPosture Guardian: Arka Plan Servisi Başlatılıyor
echo ======================================================
echo Görev çubuğunda saatin yanındaki simgeye sağ tıklayarak
echo veya ekrandaki yüzen durum rozetinden takip edebilirsiniz.
echo.
python main.py --tray
