"""
DeskPosture Guardian - Windows System Tray & Floating Widget Background Service
1. Windows Sistem Tepsisinde (saatin yanında) sessizce çalışır.
2. Ekranda her zaman en üstte duran, sürüklenebilir mini durum rozetini (Floating Widget) sunar.
3. Duruş bozulduğunda rozet anında KIRMIZI'ya döner ve sesli/masaüstü uyarısı verir.
"""

import os
import sys
import time
import threading
import subprocess
import cv2
from PIL import Image, ImageDraw
import pystray
from pystray import MenuItem as item

# Yerel modül yolunu ekle
sys.path.insert(0, os.path.dirname(__file__))
from detector import PostureDetector, load_config
from alert_manager import AlertManager
from floating_widget import FloatingPostureWidget

def create_tray_icon_image(color="green"):
    """Sistem tepsisi için ergonomik sandalye / insan figürlü dinamik simge üretir."""
    img = Image.new("RGBA", (64, 64), color=(0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    fill_color = (0, 200, 80, 255) if color == "green" else (220, 50, 50, 255)
    if color == "gray":
        fill_color = (150, 150, 150, 255)
    elif color == "orange":
        fill_color = (240, 150, 20, 255)

    # Baş dairesi
    draw.ellipse((22, 6, 42, 26), fill=fill_color)
    # Dik gövde / omurga
    draw.rounded_rectangle((24, 28, 40, 54), radius=4, fill=fill_color)
    # Taban / sandalye desteği
    draw.rectangle((14, 52, 50, 58), fill=(80, 80, 80, 255))
    return img

class DeskPostureTrayApp:
    def __init__(self):
        self.config = load_config()
        self.detector = PostureDetector(config=self.config)
        self.alert_mgr = AlertManager(config=self.config)

        self.is_running = True
        self.is_paused = False
        self.icon = None
        self.worker_thread = None

        self.current_posture = "no_person"
        self.bad_ratio = 0.0

        # Yüzen Durum Rozeti (Floating Widget)
        self.widget = FloatingPostureWidget(
            on_calibrate_callback=self._calibrate,
            on_pause_callback=self._on_widget_pause,
            on_live_callback=self._open_live_preview
        )

    def start(self):
        """Uygulama arka plan iş parçacığını, sistem tepsisini ve yüzen rozeti başlatır."""
        # Kamera izleme thread'ini başlat
        self.worker_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.worker_thread.start()

        # Sistem tepsisi menüsü
        menu = pystray.Menu(
            item("DeskPosture Guardian", lambda: None, enabled=False),
            pystray.Menu.SEPARATOR,
            item(lambda text: "⏸️ Duraklat" if not self.is_paused else "▶️ Devam Et", self._toggle_pause),
            item("🪟 Yüzen Rozeti Göster / Gizle", self._toggle_widget_visibility),
            item("📷 Canlı Önizlemeyi Aç (HUD)", self._open_live_preview),
            item("🎯 Duruşu Kalibre Et (C)", self._calibrate),
            item("📊 Ergonomi Paneli (Dashboard)", self._open_dashboard),
            item("🔔 Test Uyarısı Çal", self._test_notification),
            pystray.Menu.SEPARATOR,
            item("❌ Çıkış", self._exit_app)
        )

        self.icon = pystray.Icon(
            "DeskPosture_Guardian",
            create_tray_icon_image("green"),
            "DeskPosture Guardian: Aktif",
            menu
        )

        # Tepsi simgesini arka planda (detached) çalıştır
        self.icon.run_detached()
        print("[+] DeskPosture Guardian sistem tepsisinde ve yüzen rozetle aktif!")

        # Yüzen rozet Tkinter mainloop'unu ana thread'de çalıştır
        try:
            self.widget.run()
        except KeyboardInterrupt:
            self._exit_app()

    def _monitor_loop(self):
        cam_idx = self.config.get("camera", {}).get("device_index", 0)
        interval = self.config.get("camera", {}).get("check_interval_seconds", 0.5)
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(cam_idx)

        while self.is_running:
            if self.is_paused:
                self.widget.update_status("paused")
                time.sleep(1.0)
                continue

            if not cap.isOpened():
                cap.open(cam_idx)
                time.sleep(2.0)
                continue

            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(1.0)
                continue

            try:
                pred_class, conf, anomaly, data = self.detector.predict_frame(frame)
                alert_on, dominant_issue, stats = self.detector.update_decision(pred_class, conf, anomaly)

                self.current_posture = pred_class
                self.bad_ratio = stats.get("bad_ratio", 0.0)

                # 1. Yüzen Mini Rozeti Anında Güncelle
                self.widget.update_status(pred_class)

                # 2. Tepsi Simgesi Rengini ve Başlığını Güncelle
                if self.icon:
                    if pred_class == "no_person":
                        status_str = "DeskPosture: Masada Kimse Yok"
                        self.icon.icon = create_tray_icon_image("gray")
                    elif pred_class == "good_posture":
                        status_str = f"DeskPosture: Dik ve Dengeli (%{stats['bad_ratio']*100:.0f} bozukluk)"
                        self.icon.icon = create_tray_icon_image("green")
                        # Kullanıcı dik durduğunda alarm beklemesini sıfırla
                        self.alert_mgr.reset_cooldown()
                    elif pred_class == "leaning":
                        status_str = f"DeskPosture: Yana Eğik (%{stats['bad_ratio']*100:.0f} bozukluk)"
                        self.icon.icon = create_tray_icon_image("orange")
                    else:
                        status_str = f"DeskPosture: KAMBUR! (%{stats['bad_ratio']*100:.0f} bozukluk)"
                        self.icon.icon = create_tray_icon_image("red")
                    self.icon.title = status_str

                # 3. Sesli ve Masaüstü Uyarısı (Debounce sonrası)
                if alert_on:
                    self.alert_mgr.trigger_alert(dominant_issue=dominant_issue)

            except Exception as e:
                print(f"[HATA] Çıkarım döngüsü hatası: {e}")

            time.sleep(interval)

        cap.release()

    def _toggle_pause(self):
        self.is_paused = not self.is_paused
        if self.is_paused:
            if self.icon:
                self.icon.icon = create_tray_icon_image("gray")
                self.icon.title = "DeskPosture: Duraklatıldı"
            self.widget.update_status("paused")
        else:
            if self.icon:
                self.icon.icon = create_tray_icon_image("green")
                self.icon.title = "DeskPosture: Aktif"
            self.widget.is_paused = False

    def _on_widget_pause(self, is_paused):
        self.is_paused = is_paused

    def _toggle_widget_visibility(self):
        try:
            if self.widget.root.winfo_viewable():
                self.widget.root.withdraw()
            else:
                self.widget.root.deiconify()
        except Exception:
            pass

    def _open_live_preview(self):
        threading.Thread(target=self.detector.run_live_preview, daemon=True).start()

    def _calibrate(self):
        calib_py = os.path.join(os.path.dirname(__file__), "..", "calibrate.py")
        subprocess.Popen([sys.executable, calib_py])

    def _open_dashboard(self):
        dash_path = os.path.join(os.path.dirname(__file__), "..", "dashboard.py")
        subprocess.Popen([sys.executable, "-m", "streamlit", "run", dash_path])

    def _test_notification(self):
        self.alert_mgr.trigger_alert(dominant_issue="slouching", force=True)

    def _exit_app(self):
        self.is_running = False
        try:
            if self.icon:
                self.icon.stop()
        except Exception:
            pass
        try:
            self.widget.root.destroy()
        except Exception:
            pass
        sys.exit(0)

if __name__ == "__main__":
    app = DeskPostureTrayApp()
    app.start()
