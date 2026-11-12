"""
DeskPosture & Focus Guardian - Main Entry Point
Masaüstü Canlı Duruş ve Ergonomi Asistanı

Kullanım:
  python main.py              # Windows Sistem Tepsisinde (Tray) Arka Planda Başlatır
  python main.py --live       # Canlı Kamera Penceresi (HUD) ile Başlatır
  python main.py --dashboard  # Streamlit Ergonomi Analiz Panelini Açar
  python main.py --train      # Modelleri Yeniden Eğitir
  python main.py --download   # Veri Setini İndirir/Yeniler
"""

import sys
import os
import argparse
import subprocess

# Kaynak klasörünü sys.path'e ekle
SRC_DIR = os.path.join(os.path.dirname(__file__), "src")
sys.path.insert(0, SRC_DIR)

def main():
    parser = argparse.ArgumentParser(description="DeskPosture & Focus Guardian")
    parser.add_argument("--tray", action="store_true", help="Sistem tepsisi ve yüzen rozet ile arka planda çalıştır (Varsayılan)")
    parser.add_argument("--widget", action="store_true", help="Masaüstü yüzen durum rozeti ile başlat")
    parser.add_argument("--live", action="store_true", help="Canlı kamera HUD önizleme penceresini aç")
    parser.add_argument("--dashboard", action="store_true", help="Streamlit ergonomi panelini aç")
    parser.add_argument("--train", action="store_true", help="Modelleri eğit")
    parser.add_argument("--calibrate", action="store_true", help="3 saniyelik kişisel duruş kalibrasyonu yap")
    parser.add_argument("--download", action="store_true", help="Veri setini indir")
    args = parser.parse_args()

    # Varsayılan mod: Tray + Yüzen Rozet
    if not (args.live or args.dashboard or args.train or args.download or args.calibrate or args.widget):
        args.tray = True

    if args.widget or args.tray:
        print("[*] Sistem tepsisi ve masaüstü yüzen rozet başlatılıyor...")
        from tray_app import DeskPostureTrayApp
        app = DeskPostureTrayApp()
        app.start()
        return

    if args.calibrate:
        print("[*] Kişisel kalibrasyon aracı başlatılıyor...")
        calib_path = os.path.join(os.path.dirname(__file__), "calibrate.py")
        import calibrate
        calibrate.run_calibration()
        return

    if args.download:
        print("[*] Veri seti indirme modülü çalıştırılıyor...")
        from download_dataset import main as run_download
        run_download()
        return

    if args.train:
        print("[*] Model eğitim modülü çalıştırılıyor...")
        from train import main as run_train
        run_train()
        return

    if args.dashboard:
        print("[*] Streamlit Ergonomi Paneli başlatılıyor...")
        dash_path = os.path.join(os.path.dirname(__file__), "dashboard.py")
        subprocess.run([sys.executable, "-m", "streamlit", "run", dash_path])
        return

    if args.live:
        print("[*] Canlı kamera önizlemesi başlatılıyor...")
        from detector import PostureDetector
        detector = PostureDetector()
        detector.run_live_preview()
        return

    if args.tray:
        print("[*] Sistem tepsisi arka plan servisi başlatılıyor...")
        from tray_app import DeskPostureTrayApp
        app = DeskPostureTrayApp()
        app.start()

if __name__ == "__main__":
    main()

