"""
DeskPosture & Focus Guardian - Main Entry Point
Masaüstü Canlı Duruş ve Ergonomi Asistanı

Kullanım:
  python main.py              # Windows Sistem Tepsisinde (Tray) Arka Planda Başlatır
  python main.py --live       # Canlı Kamera Penceresi (HUD) ile Başlatır
  python main.py --dashboard  # Streamlit Ergonomi Analiz Panelini Açar
  python main.py --calibrate  # 3 Saniyelik Kişisel Kalibrasyon Yapar
  python main.py --train      # Modelleri Yeniden Eğitir
  python main.py --download   # Veri Setini İndirir/Yeniler
"""

import argparse
import ctypes
import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")
sys.path.insert(0, SRC_DIR)


def _ensure_stdio_for_pythonw():
    if sys.stdout is None or sys.stderr is None:
        log_dir = os.path.join(BASE_DIR, "data")
        os.makedirs(log_dir, exist_ok=True)
        log_file = open(os.path.join(log_dir, "app.log"), "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log_file
        if sys.stderr is None:
            sys.stderr = log_file


_ensure_stdio_for_pythonw()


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

    if not (args.live or args.dashboard or args.train or args.download or args.calibrate or args.widget):
        args.tray = True

    if args.widget or args.tray:
        from tray_app import DeskPostureTrayApp, acquire_single_instance_mutex

        mutex = acquire_single_instance_mutex()
        if mutex is None:
            print("[!] DeskPosture Guardian zaten arka planda çalışıyor!")
            try:
                ctypes.windll.user32.MessageBoxW(
                    0,
                    "DeskPosture Guardian zaten sistem tepsisinde çalışıyor.\nSağ alttaki simgeden kontrol edebilirsiniz.",
                    "DeskPosture Guardian",
                    0x40,
                )
            except Exception:
                pass
            return

        print("[*] Sistem tepsisi ve masaüstü yüzen rozet başlatılıyor...")
        app = DeskPostureTrayApp()
        app.start()
        return

    if args.calibrate:
        print("[*] Kişisel kalibrasyon aracı başlatılıyor...")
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
        dash_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.py")
        subprocess.run([sys.executable, "-m", "streamlit", "run", dash_path])
        return

    if args.live:
        from calibrate import is_tray_running
        if is_tray_running():
            print("[!] Arka plan servisi zaten kamerayı kullanıyor. Sağ alttaki tepsi simgesinden 'Canlı Önizlemeyi Aç (HUD)' seçebilirsiniz.")
            return
        print("[*] Canlı kamera önizlemesi başlatılıyor...")
        from detector import PostureDetector
        detector = PostureDetector()
        detector.run_live_preview()
        return


if __name__ == "__main__":
    main()
